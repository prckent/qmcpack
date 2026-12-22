//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_RMCBATCHED_H
#define QMCPLUSPLUS_RMCBATCHED_H

#include "QMCDrivers/QMCDriverNew.h"
#include "RMCDriverInput.h"
#include "RMCPath.h"

namespace qmcplusplus
{
class RMCBatched : public QMCDriverNew
{
public:
  RMCBatched(const ProjectData& project,
             QMCDriverInput&& common,
             UPtr<EstimatorManagerNew>&& estimators,
             RMCDriverInput input,
             WalkerConfigurations& configurations,
             MCPopulation&& population,
             const RefVector<RandomBase<FullPrecRealType>>& rngs,
             Communicate& comm);

  QMCRunType getRunType() override { return QMCRunType::RMC_BATCH; }
  void process(xmlNodePtr) override;
  void run() override;

private:
  struct StepSample
  {
    FullPrecRealType energy;
    FullPrecRealType accepted_sq;
    FullPrecRealType proposed_sq;
  };

  struct CrowdPaths
  {
    std::vector<RMCPath> paths;
    std::vector<StepSample> samples;
  };

  enum class StepMode
  {
    GROW,
    WARMUP,
    PRODUCTION
  };

  void advanceCrowd(int crowd_id, StepMode mode, bool measure);
  void stageCenters();
  void updateLinkFilter();
  FullPrecRealType linkAction(FullPrecRealType lhs, FullPrecRealType rhs) const;

  const RMCDriverInput rmc_input_;
  const FullPrecRealType max_displacement_sq_;
  std::vector<CrowdPaths> crowd_paths_;
  FullPrecRealType reference_energy_ = 0;
  FullPrecRealType effective_tau_;
  FullPrecRealType cutoff_;
  FullPrecRealType energy_m2_   = 0;
  FullPrecRealType accepted_sq_ = 0;
  FullPrecRealType proposed_sq_ = 0;
  size_t samples_               = 0;
};
} // namespace qmcplusplus

#endif
