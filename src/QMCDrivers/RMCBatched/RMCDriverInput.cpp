//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//////////////////////////////////////////////////////////////////////////////////////

#include "RMCDriverInput.h"
#include "Estimators/EstimatorInputDelegates.h"
#include "QMCDrivers/QMCDriverInput.h"
#include "CPU/math.hpp"
#include <limits>

namespace qmcplusplus
{
namespace
{
struct RMCInputSection : InputSection
{
  RMCInputSection()
  {
    section_name = "rmc";
    parameters = {"beads", "beta", "vmcpresteps", "maxage", "maxdisplsq", "filterscale", "usebaretau", "nonlocalmoves"};
    integers   = {"beads", "vmcpresteps", "maxage"};
    reals      = {"beta", "maxdisplsq", "filterscale"};
    multi_strings  = {"usebaretau", "nonlocalmoves"};
    default_values = {{"maxage", 10}, {"filterscale", Real(10)}};
  }
};
} // namespace

RMCDriverInput::RMCDriverInput(const QMCDriverInput& common, const std::vector<xmlNodePtr>& parameters)
{
  RMCInputSection input;
  input.readParameters(parameters);
  using Real     = InputSection::Real;
  const Real tau = common.get_tau();
  if (!qmcplusplus::isfinite(tau) || tau <= 0)
    throw UniformCommunicateError("RMCBatched: timestep must be finite and positive.");
  if (common.get_update_mode() != "pbyp")
    throw UniformCommunicateError("RMCBatched: move must be pbyp.");
  if (common.get_sub_steps() != 1)
    throw UniformCommunicateError("RMCBatched: a reptation proposal requires substeps=1.");
  if (common.get_warmup_steps() < 0 || common.get_requested_steps() < 0 || common.get_num_crowds() < 0 ||
      common.get_total_walkers() < 0 || common.get_walkers_per_rank() < 0)
    throw UniformCommunicateError("RMCBatched: step, walker, and crowd counts must not be negative.");
  if (!input.has("beads") && !input.has("beta"))
    throw UniformCommunicateError("RMCBatched: specify beads or beta.");
  if (input.has("beta") && (!qmcplusplus::isfinite(input.get<Real>("beta")) || input.get<Real>("beta") <= 0))
    throw UniformCommunicateError("RMCBatched: beta must be finite and positive.");

  Real bead_count = input.has("beads") ? Real(input.get<int>("beads")) : input.get<Real>("beta") / tau;
  if (!input.has("beads") && qmcplusplus::isfinite(bead_count))
  {
    // The common timestep is stored in base precision. Avoid losing a bead to roundoff at an integer beta/tau.
    const Real nearest = std::round(bead_count);
    if (std::abs(bead_count - nearest) <= std::numeric_limits<QMCDriverInput::RealType>::epsilon() * nearest)
      bead_count = nearest;
  }
  if (!qmcplusplus::isfinite(bead_count) || bead_count < 2 || bead_count > std::numeric_limits<int>::max() - 2)
    throw UniformCommunicateError(
        "RMCBatched: beads (or beta/timestep) must resolve to a supported count of at least two.");
  beads        = static_cast<int>(bead_count);
  vmc_presteps = input.has("vmcpresteps") ? input.get<int>("vmcpresteps") : beads + 2;
  max_age      = input.get<int>("maxage");
  if (vmc_presteps < 0 || max_age < 0)
    throw UniformCommunicateError("RMCBatched: vmcpresteps and maxage must not be negative.");

  max_displacement_sq = input.has("maxdisplsq") ? input.get<Real>("maxdisplsq") : -1;
  if (input.has("maxdisplsq") && (!qmcplusplus::isfinite(max_displacement_sq) || max_displacement_sq <= 0))
    throw UniformCommunicateError("RMCBatched: maxdisplsq must be finite and positive.");
  filter_scale = input.get<Real>("filterscale");
  if (!qmcplusplus::isfinite(filter_scale) || filter_scale <= 0)
    throw UniformCommunicateError("RMCBatched: filterscale must be finite and positive.");
  use_effective_tau = true;
  if (input.has("usebaretau"))
  {
    const auto value = input.get<std::vector<std::string>>("usebaretau");
    if (value.size() != 1 || (value.front() != "yes" && value.front() != "no"))
      throw UniformCommunicateError("RMCBatched: usebaretau must be yes or no.");
    use_effective_tau = value.front() == "no";
  }
  if (input.has("nonlocalmoves") &&
      input.get<std::vector<std::string>>("nonlocalmoves") != std::vector<std::string>{"no"})
    throw UniformCommunicateError("RMCBatched: nonlocalmoves must be no (T-moves are not supported).");
}
} // namespace qmcplusplus
