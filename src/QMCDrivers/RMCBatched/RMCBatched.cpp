//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//////////////////////////////////////////////////////////////////////////////////////

#include "RMCBatched.h"
#include "Concurrency/ParallelExecutor.hpp"
#include "CPU/math.hpp"
#include "Estimators/EstimatorInputDelegates.h"
#include "Estimators/RMCLocalEnergyBatched.h"
#include "Particle/PSdispatcher.h"
#include "ParticleBase/RandomSeqGenerator.h"
#include "QMCHamiltonians/Hdispatcher.h"
#include "QMCWaveFunctions/TWFdispatcher.h"
#include "QMCWaveFunctions/TWFGrads.hpp"
#include "Utilities/RunTimeManager.h"
#include "QMCDrivers/WalkerLogManager.h"

namespace qmcplusplus
{
namespace
{
using WP                      = WalkerProperties::Indexes;
constexpr auto positions_only = CoordsType::POS;
} // namespace

RMCBatched::RMCBatched(const ProjectData& project,
                       QMCDriverInput&& common,
                       UPtr<EstimatorManagerNew>&& estimators,
                       RMCDriverInput input,
                       WalkerConfigurations& configurations,
                       MCPopulation&& population,
                       const RefVector<RandomBase<FullPrecRealType>>& rngs,
                       Communicate& comm)
    : QMCDriverNew(project,
                   std::move(common),
                   std::move(estimators),
                   configurations,
                   std::move(population),
                   rngs,
                   "RMCBatched::",
                   comm,
                   "RMCBatched"),
      rmc_input_(input),
      max_displacement_sq_(input.max_displacement_sq > 0
                               ? input.max_displacement_sq
                               : std::pow(population_.get_golden_electrons().getLattice().LR_rc, 2)),
      effective_tau_(qmcdriver_input_.get_tau()),
      cutoff_(std::min(50.0, 2.5 / effective_tau_))
{
  setUpdateMode(true);
}

void RMCBatched::process(xmlNodePtr)
{
  ScopedTimer startup(timers_.startup_timer);
  const auto counts =
      adjustGlobalWalkerCount(myComm, walker_configs_ref_.getActiveWalkers(), qmcdriver_input_.get_total_walkers(),
                              qmcdriver_input_.get_walkers_per_rank(), 1.,
                              determineNumCrowds(qmcdriver_input_.get_num_crowds(), rngs_.size()));
  steps_per_block_ = determineStepsPerBlock(counts.global_walkers, qmcdriver_input_.get_requested_samples(),
                                            qmcdriver_input_.get_requested_steps(), qmcdriver_input_.get_max_blocks());
  initPopulationAndCrowds(counts);
  crowd_paths_.clear();
  crowd_paths_.resize(crowds_.size());
  app_summary() << "  Beads per reptile: " << rmc_input_.beads << ", beta: " << effective_tau_ * rmc_input_.beads
                << '\n';
}

RMCBatched::FullPrecRealType RMCBatched::linkAction(FullPrecRealType lhs, FullPrecRealType rhs) const
{
  const auto distance = reference_energy_ - std::min(lhs, rhs);
  const auto filter   = std::clamp((1.5 * cutoff_ - distance) / (0.5 * cutoff_), 0., 1.);
  return 0.5 * effective_tau_ * filter * (lhs + rhs);
}

void RMCBatched::updateLinkFilter()
{
  for (const auto& crowd : crowd_paths_)
    for (const auto& sample : crowd.samples)
    {
      const auto delta = sample.energy - reference_energy_;
      reference_energy_ += delta / ++samples_;
      energy_m2_ += delta * (sample.energy - reference_energy_);
      accepted_sq_ += sample.accepted_sq;
      proposed_sq_ += sample.proposed_sq;
    }
  if (rmc_input_.use_effective_tau && proposed_sq_ > 0)
    effective_tau_ = qmcdriver_input_.get_tau() * accepted_sq_ / proposed_sq_;
}

void RMCBatched::advanceCrowd(int crowd_id, StepMode mode, bool measure)
{
  auto& crowd = *crowds_[crowd_id];
  if (crowd.size() == 0)
    return;

  auto& state         = crowd_paths_[crowd_id];
  auto& rng           = rngs_[crowd_id].get();
  const auto& walkers = crowd.get_walkers();
  const RefVectorWithLeader<ParticleSet> elecs(crowd.get_walker_elecs()[0], crowd.get_walker_elecs());
  const RefVectorWithLeader<TrialWaveFunction> twfs(crowd.get_walker_twfs()[0], crowd.get_walker_twfs());
  const RefVectorWithLeader<QMCHamiltonian> hams(crowd.get_walker_hamiltonians()[0], crowd.get_walker_hamiltonians());
  ResourceCollectionTeamLock<ParticleSet> pset_lock(crowd.getSharedResource().pset_res, elecs);
  ResourceCollectionTeamLock<TrialWaveFunction> twf_lock(crowd.getSharedResource().twf_res, twfs);
  ResourceCollectionTeamLock<QMCHamiltonian> ham_lock(crowd.getSharedResource().ham_res, hams);

  const PSdispatcher ps(!serializing_crowd_walkers_);
  const TWFdispatcher wf(!serializing_crowd_walkers_);
  const Hdispatcher ham(!serializing_crowd_walkers_);
  const int nw = crowd.size();
  const std::vector<bool> reload(nw, true);
  const auto loadConfigurations = [&] {
    ps.flex_loadWalker(elecs, walkers, reload, true);
    ps.flex_donePbyP(elecs);
    wf.flex_evaluateLog(twfs, elecs);
  };

  for (int iw = 0; iw < nw; ++iw)
    state.paths[iw].head().load(walkers[iw]);
  loadConfigurations();
  if (qmcdriver_input_.get_debug_checks() & DriverDebugChecks::CHECKGL_AFTER_LOAD)
    checkLogAndGL(crowd, "RMC after head load", serializing_crowd_walkers_);

  std::vector<bool> valid(nw), accepted(nw), moved(nw, false);
  std::vector<TWFdispatcher::PsiValue> ratios(nw);
  std::vector<RealType> log_gf(nw), log_gb(nw);
  std::vector<FullPrecRealType> proposed_sq(nw, 0), accepted_sq(nw, 0);
  MCCoords<positions_only> deltas(nw), drift(nw), reverse(nw);
  auto& leader = elecs.getLeader();
  MCCoords<positions_only> sweep_deltas(nw * leader.getTotalNum());
  makeGaussRandomWithEngine(sweep_deltas, rng);
  TWFGrads<positions_only> old_grad(nw), new_grad(nw);
  {
    ScopedTimer move_timer(timers_.movepbyp_timer);
    for (int group = 0; group < leader.groups(); ++group)
    {
      const TauParams<RealType, positions_only> tau(qmcdriver_input_.get_tau(), 1. / leader.get_mass_by_group()[group],
                                                    1.);
      wf.flex_prepareGroup(twfs, elecs, group);
      for (int particle = leader.first(group); particle < leader.last(group); ++particle)
      {
        sweep_deltas.getSubset(particle * nw, nw, deltas);
        scaleBySqrtTau(tau, deltas);
        wf.flex_evalGrad(twfs, elecs, particle, old_grad);
        drift_modifier_->getDrifts(tau, old_grad, drift);
        drift += deltas;
        ps.flex_makeMove(elecs, particle, drift, valid);
        wf.flex_calcRatioGrad(twfs, elecs, particle, ratios, new_grad);
        drift_modifier_->getDrifts(tau, new_grad, reverse);
        reverse += drift;
        computeLogGreensFunction(deltas, tau, log_gf);
        computeLogGreensFunction(reverse, tau, log_gb);

        for (int iw = 0; iw < nw; ++iw)
        {
          const auto r2 = dot(deltas.positions[iw], deltas.positions[iw]);
          proposed_sq[iw] += r2;
          auto ratio_sq = std::norm(ratios[iw]);
#ifndef QMC_COMPLEX
          if (ratios[iw] <= 0)
            ratio_sq = 0;
#endif
          accepted[iw] = valid[iw] && r2 <= max_displacement_sq_ && ratio_sq > 0 &&
              rng() < ratio_sq * std::exp(log_gb[iw] - log_gf[iw]);
          if (accepted[iw])
          {
            moved[iw] = true;
            accepted_sq[iw] += r2;
          }
        }
        wf.flex_accept_rejectMove(twfs, elecs, particle, accepted, true);
        ps.flex_accept_rejectMove<positions_only>(elecs, particle, accepted);
      }
    }
    wf.flex_completeUpdates(twfs);
    ps.flex_donePbyP(elecs);
    wf.flex_evaluateGL(twfs, elecs, false);
    ps.flex_saveWalker(elecs, walkers);
  }
  if (qmcdriver_input_.get_debug_checks() & DriverDebugChecks::CHECKGL_AFTER_MOVES)
    checkLogAndGL(crowd, "RMC after proposal", serializing_crowd_walkers_);

  const auto energies = ham.flex_evaluate(hams, twfs, elecs);
  for (int iw = 0; iw < nw; ++iw)
  {
    auto& path = state.paths[iw];
    if (!qmcplusplus::isfinite(energies[iw]))
      throw std::runtime_error("RMCBatched: nonfinite proposal energy.");
    bool advance = moved[iw];
    if (advance && mode != StepMode::GROW)
    {
      const auto delta =
          linkAction(energies[iw], path.head().energy()) - linkAction(path.tail().energy(), path.nextToTail().energy());
      const bool force =
          rmc_input_.max_age > 0 && (path.head().age >= rmc_input_.max_age || path.tail().age >= rmc_input_.max_age);
      advance = force || rng() < std::exp(std::min(FullPrecRealType(0), -delta));
    }

    if (advance)
    {
      MCPWalker& proposal = walkers[iw];
      proposal.resetProperty(twfs[iw].getLogPsi(), twfs[iw].getPhase(), energies[iw], accepted_sq[iw], proposed_sq[iw],
                             0);
      hams[iw].auxHevaluate(twfs[iw], elecs[iw], proposal, true, false);
      hams[iw].saveProperty(proposal.getPropertyBase());
      path.advance(proposal);
      crowd.incAccept();
    }
    else if (mode != StepMode::GROW)
    {
      path.bounce();
      crowd.incReject();
    }

    state.samples[iw] = {0.5 * (path.head().energy() + path.tail().energy()), advance ? accepted_sq[iw] : 0.,
                         proposed_sq[iw]};
  }

  if (measure || (mode == StepMode::PRODUCTION && allow_walker_logs))
  {
    for (int iw = 0; iw < nw; ++iw)
      state.paths[iw].center().load(walkers[iw]);
    if (estimator_manager_->getNumEstimators() || allow_walker_logs)
    {
      loadConfigurations();
      if (estimator_manager_->areThereListeners())
        ham.flex_evaluate(hams, twfs, elecs);
      ps.flex_saveWalker(elecs, walkers);
    }
    if (measure)
    {
      std::vector<ReptileSample> samples;
      samples.reserve(nw);
      for (const auto& path : state.paths)
        samples.push_back({path.head().properties.data(), path.tail().properties.data(),
                           path.center().properties.data(), path.oldestBead()});
      crowd.get_estimator_manager_crowd().accumulate(walkers, crowd.get_walker_elecs(), crowd.get_walker_twfs(),
                                                     crowd.get_walker_hamiltonians(), rng, &samples);
    }
    crowd.collectStepWalkerLog(current_step_);
  }
}

void RMCBatched::stageCenters()
{
  for (int ic = 0; ic < crowds_.size(); ++ic)
    for (int iw = 0; iw < crowds_[ic]->size(); ++iw)
      crowd_paths_[ic].paths[iw].center().load(crowds_[ic]->get_walkers()[iw]);
}

void RMCBatched::run()
{
  current_step_     = 0;
  effective_tau_    = qmcdriver_input_.get_tau();
  cutoff_           = std::min(50., 2.5 / effective_tau_);
  reference_energy_ = energy_m2_ = accepted_sq_ = proposed_sq_ = 0;
  samples_                                                     = 0;
  estimator_manager_->startDriverRun(get_root_name());
  WalkerLogManager logs(walker_logs_input, allow_walker_logs, get_root_name(), myComm);
  UPtrVector<ContextForSteps> contexts;
  for (int ic = 0; ic < crowds_.size(); ++ic)
  {
    contexts.push_back(std::make_unique<ContextForSteps>(rngs_[ic]));
    crowds_[ic]->setWalkerLogCollector(logs.makeCollector());
  }
  logs.startRun(Crowd::getWalkerLogCollectorRefs(crowds_));

  ParallelExecutor<> execute;
  execute(crowds_.size(), initialLogEvaluation, crowds_, convertUPtrToRefVector(contexts), serializing_crowd_walkers_,
          false);
  // The walker matrix's logical width does not include observables appended by the Hamiltonian.
  const auto property_count = population_.get_golden_electrons().PropertyList.size();
  for (int ic = 0; ic < crowds_.size(); ++ic)
  {
    auto& state = crowd_paths_[ic];
    for (const MCPWalker& walker : crowds_[ic]->get_walkers())
    {
      state.paths.emplace_back(rmc_input_.beads, walker, property_count);
      state.samples.push_back({walker.Properties(WP::LOCALENERGY), 0., 0.});
    }
  }

  const auto step = [&](StepMode mode, bool measure) {
    ScopedTimer step_timer(timers_.run_steps_timer);
    execute(crowds_.size(), [&](int crowd_id) { advanceCrowd(crowd_id, mode, measure); });
    if (mode != StepMode::GROW)
      updateLinkFilter();
  };
  for (int i = 0; i < rmc_input_.vmc_presteps; ++i)
    step(StepMode::GROW, false);
  // Use the equilibrated endpoints, not the incoming VMC population, to seed the RMC reference energy.
  accepted_sq_ = proposed_sq_ = 0;
  for (auto& crowd : crowd_paths_)
    for (auto& sample : crowd.samples)
      sample.accepted_sq = sample.proposed_sq = 0;
  updateLinkFilter();
  const int warmup_steps = qmcdriver_input_.get_warmup_steps();
  for (int i = 0; i < warmup_steps; ++i)
    step(StepMode::WARMUP, false);
  if (warmup_steps > 0)
    cutoff_ = std::min(std::max(energy_m2_ / samples_, FullPrecRealType(1)) * rmc_input_.filter_scale,
                       2.5 / qmcdriver_input_.get_tau());

  myComm.barrier();
  LoopTimer<> timer;
  LoopRunTimeControl<> runtime(run_time_manager, project_data_, "RMCBatched driver", "block", myComm);
  const int blocks = qmcdriver_input_.get_max_blocks();
  int block        = 0;
  for (; block < blocks && !runtime.checkStop(timer, block); ++block)
  {
    {
      ScopeGuard<LoopTimer<>> block_timer(timer);
      estimator_manager_->startBlock(steps_per_block_);
      for (auto& crowd : crowds_)
        crowd->startBlock(steps_per_block_);
      for (size_t i = 0; i < steps_per_block_; ++i, ++current_step_)
        step(StepMode::PRODUCTION, i % qmcdriver_input_.get_estimator_measurement_period() == 0);
      endBlock();
      logs.writeBuffers();
      stageCenters();
      recordBlock(block);
    }
    app_log() << runtime.generateProgressMessage(timer, block, blocks);
  }
  logs.stopRun();
  estimator_manager_->stopDriverRun();
  stageCenters();
  finalize(block);
}
} // namespace qmcplusplus
