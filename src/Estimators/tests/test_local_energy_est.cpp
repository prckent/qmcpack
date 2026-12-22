//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2017 Jeongnim Kim and QMCPACK developers.
//
// File developed by: Mark Dewing, mdewin@anl.gov, Argonne National Laboratory
//
// File created by: Mark Dewing, mdewing@anl.gov, Argonne National Laboratory
//////////////////////////////////////////////////////////////////////////////////////
#include <catch2/catch_test_macros.hpp>
#include "Utilities/for_testing/Catch2Approx.h"

#include "Message/Communicate.h"
#include "OhmmsData/Libxml2Doc.h"
#include "Particle/MCWalkerConfiguration.h"
#include "QMCHamiltonians/QMCHamiltonian.h"
#include "Estimators/LocalEnergyEstimator.h"
#include "Estimators/LocalEnergyOnlyEstimator.h"
#include "Estimators/RMCLocalEnergyBatched.h"
#include "QMCDrivers/WalkerProperties.h"
#include "io/hdf/hdf_archive.h"

#include <stdio.h>
#include <array>
#include <sstream>

namespace qmcplusplus
{
using WP = WalkerProperties::Indexes;

TEST_CASE("LocalEnergyOnly", "[estimators]")
{
  LocalEnergyOnlyEstimator le_est;

  const SimulationCell simulation_cell;
  MCWalkerConfiguration W(simulation_cell);
  W.setName("electrons");
  W.create({1});
  W.createWalkers(1);

  (*W.begin())->Properties(WP::LOCALENERGY) = 1.1;

  le_est.accumulate(W, W.begin(), W.end(), 1.0);

  CHECK(le_est.getName() == "LocalEnergyOnlyEstimator");
  CHECK(le_est.scalars[0].mean() == Approx(1.1));
}

TEST_CASE("LocalEnergy", "[estimators]")
{
  QMCHamiltonian H;
  LocalEnergyEstimator le_est(H, false);

  CHECK(le_est.getName() == "LocalEnergyEstimator");

  std::unique_ptr<LocalEnergyEstimator> le_est2{le_est.clone()};
  REQUIRE(le_est2 != nullptr);
  REQUIRE(le_est2.get() != &le_est);

  const SimulationCell simulation_cell;
  MCWalkerConfiguration W(simulation_cell);
  W.setName("electrons");
  W.create({1});
  W.createWalkers(1);

  (*W.begin())->Properties(WP::LOCALENERGY)    = 1.1;
  (*W.begin())->Properties(WP::LOCALPOTENTIAL) = 1.2;

  le_est.accumulate(W, W.begin(), W.end(), 1.0);

  // from enum in LocalEnergyEstimator
  // 0 - ENERGY_INDEX
  // 1 - ENERGY2_INDEX
  // 2 - POTENTIAL_INDEX
  CHECK(le_est.scalars[0].mean() == Approx(1.1));
  REQUIRE(le_est.scalars[1].mean() == le_est.scalars[0].mean2());
  CHECK(le_est.scalars[2].mean() == Approx(1.2));
}

TEST_CASE("LocalEnergy with hdf5", "[estimators]")
{
  QMCHamiltonian H;
  LocalEnergyEstimator le_est(H, true);

  const SimulationCell simulation_cell;
  MCWalkerConfiguration W(simulation_cell);
  W.setName("electrons");
  W.create({1});
  W.createWalkers(1);

  (*W.begin())->Properties(WP::LOCALENERGY)    = 1.1;
  (*W.begin())->Properties(WP::LOCALPOTENTIAL) = 1.2;

  std::vector<ObservableHelper> h5desc;

  std::filesystem::path filename("tmp_obs.h5");
  hdf_archive h_file;
  h_file.create(filename);
  le_est.registerObservables(h5desc, h_file);
  h_file.close();
  REQUIRE(std::filesystem::exists(filename));
  // Check contents?
  REQUIRE(std::filesystem::remove(filename));

  LocalEnergyEstimator::RecordListType record;
  le_est.add2Record(record);
  // Not sure how to test this - for now make sure it doesn't crash
}

TEST_CASE("RMC batched endpoint and center weights", "[estimators]")
{
  QMCHamiltonian ham;
  RMCLocalEnergyBatched estimator(RMCLocalEnergyInput{}, ham);
  ScalarEstimatorBase::RecordListType record;
  estimator.add2Record(record);

  std::array<QMCTraits::FullPrecRealType, WP::NUMPROPERTIES> head{}, tail{}, center{};
  head[WP::LOCALENERGY]   = 1;
  tail[WP::LOCALENERGY]   = 3;
  center[WP::LOCALENERGY] = 8;
  head[WP::LOCALPOTENTIAL]   = -2;
  tail[WP::LOCALPOTENTIAL]   = -6;
  center[WP::LOCALPOTENTIAL] = -9;

  estimator.accumulate({head.data(), tail.data(), center.data(), 3});
  estimator.addAccumulated(record.begin());
  const auto value = [&](const char* name) {
    const auto column = std::find(record.Names.begin(), record.Names.end(), name);
    REQUIRE(column != record.Names.end());
    return record[column - record.Names.begin()];
  };
  CHECK(value("LocalEnergy") == 2);
  CHECK(value("LocalEnergy_sq") == 5);
  CHECK(value("LocalEnergy_p") == 8);
  CHECK(value("LocalPotential") == -4);
  CHECK(value("LocalPotential_pure") == -9);
}

} // namespace qmcplusplus
