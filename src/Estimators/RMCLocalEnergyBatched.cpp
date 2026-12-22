//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//////////////////////////////////////////////////////////////////////////////////////

#include "RMCLocalEnergyBatched.h"
#include "QMCHamiltonians/QMCHamiltonian.h"

namespace qmcplusplus
{
RMCLocalEnergyBatched::RMCLocalEnergyBatched(RMCLocalEnergyInput&& input, const QMCHamiltonian& ham)
    : input_(std::move(input)), ham_(ham)
{
  scalars.resize(rmc_terms + 2 * ham_.sizeOfObservables());
  scalars_saved.resize(scalars.size());
}

void RMCLocalEnergyBatched::accumulate(const ReptileSample& sample)
{
  using WP           = WalkerProperties::Indexes;
  const auto* head   = sample.head;
  const auto* tail   = sample.tail;
  const auto* center = sample.center;
  const RealType eh = head[WP::LOCALENERGY], et = tail[WP::LOCALENERGY], ec = center[WP::LOCALENERGY];
  scalars[0](0.5 * (eh + et));
  scalars[1](0.5 * (eh * eh + et * et));
  scalars[2](ec);
  scalars[3](ec * ec);
  scalars[4](eh * et);
  scalars[5](0.5 * (head[WP::LOCALPOTENTIAL] + tail[WP::LOCALPOTENTIAL]));
  scalars[6](center[WP::LOCALPOTENTIAL]);
  scalars[7](sample.oldest_bead);
  for (int i = 0; i < ham_.sizeOfObservables(); ++i)
  {
    const int property = ham_.startIndex() + i;
    scalars[rmc_terms + i](0.5 * (head[property] + tail[property]));
    scalars[rmc_terms + ham_.sizeOfObservables() + i](center[property]);
  }
}

void RMCLocalEnergyBatched::accumulate(const RefVector<MCPWalker>&)
{
  throw std::runtime_error("RMCLocalEnergyBatched requires reptile samples.");
}

void RMCLocalEnergyBatched::accumulate(const MCWalkerConfiguration&, WalkerIterator, WalkerIterator, RealType)
{
  throw std::runtime_error("RMCLocalEnergyBatched requires batched reptile samples.");
}

void RMCLocalEnergyBatched::add2Record(RecordListType& record)
{
  FirstIndex = record.size();
  for (const char* name : {"LocalEnergy", "LocalEnergy_sq", "LocalEnergy_p", "LocalEnergy_sq_p", "LocalEnergy_sq_cross",
                           "LocalPotential", "LocalPotential_pure", "OldestBead"})
    record.add(name);
  for (const char* suffix : {"_m", "_p"})
    for (int i = 0; i < ham_.sizeOfObservables(); ++i)
      record.add(ham_.getObservableName(i) + suffix);
  LastIndex = record.size();
  clear();
}
} // namespace qmcplusplus
