//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_RMCLOCALENERGYBATCHED_H
#define QMCPLUSPLUS_RMCLOCALENERGYBATCHED_H

#include "ScalarEstimatorBase.h"
#include "ScalarEstimatorInputs.h"

namespace qmcplusplus
{
class QMCHamiltonian;

struct ReptileSample
{
  const QMCTraits::FullPrecRealType* head;
  const QMCTraits::FullPrecRealType* tail;
  const QMCTraits::FullPrecRealType* center;
  int oldest_bead;
};

class RMCLocalEnergyBatched : public ScalarEstimatorBase
{
public:
  RMCLocalEnergyBatched(RMCLocalEnergyInput&& input, const QMCHamiltonian& ham);

  void accumulate(const ReptileSample& sample);
  void accumulate(const RefVector<MCPWalker>&) override;
  void accumulate(const MCWalkerConfiguration&, WalkerIterator, WalkerIterator, RealType) override;
  void add2Record(RecordListType& record) override;
  void registerObservables(std::vector<ObservableHelper>&, hdf_archive&) override {}
  RMCLocalEnergyBatched* clone() override { return new RMCLocalEnergyBatched(*this); }
  std::string getName() const override { return "RMCLocalEnergyBatched"; }
  const std::string& getSubTypeStr() const override { return input_.get_type(); }
  bool isMainEstimator() const override { return true; }

private:
  static constexpr int rmc_terms = 8;
  const RMCLocalEnergyInput input_;
  const QMCHamiltonian& ham_;
};
} // namespace qmcplusplus

#endif
