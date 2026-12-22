//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_RMCDRIVERINPUT_H
#define QMCPLUSPLUS_RMCDRIVERINPUT_H

#include "Estimators/InputSection.h"

namespace qmcplusplus
{
class QMCDriverInput;

struct RMCDriverInput
{
  RMCDriverInput(const QMCDriverInput& common, const std::vector<xmlNodePtr>& parameters);

  int beads;
  int vmc_presteps;
  int max_age;
  InputSection::Real max_displacement_sq;
  InputSection::Real filter_scale;
  bool use_effective_tau;
};
} // namespace qmcplusplus

#endif
