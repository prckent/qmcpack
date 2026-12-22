//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//////////////////////////////////////////////////////////////////////////////////////

#include <catch2/catch_test_macros.hpp>
#include "Estimators/EstimatorInputDelegates.h"
#include "OhmmsData/Libxml2Doc.h"
#include "QMCDrivers/QMCDriverFactory.h"
#include "QMCDrivers/QMCDriverInput.h"
#include "QMCDrivers/RMCBatched/RMCDriverInput.h"
#include "QMCDrivers/RMCBatched/RMCPath.h"
#include "Utilities/ProjectData.h"

namespace qmcplusplus
{
TEST_CASE("RMC batched input", "[drivers]")
{
  const auto parse = [](const char* xml) {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString(xml));
    QMCDriverInput common;
    std::vector<xmlNodePtr> parameters;
    common.readXML(doc.getRoot(), &parameters);
    return RMCDriverInput(common, parameters);
  };

  const auto input = parse(R"(<qmc method="rmc" move="pbyp" checkpoint="-1">
    <parameter name="timestep">0.125</parameter>
    <parameter name="beta">2</parameter>
    <parameter name="beads">6</parameter>
    <parameter name="warmupsteps">10</parameter>
    <parameter name="nonlocalmoves">no</parameter>
    <estimator name="RMC" hdf5="no"/>
  </qmc>)");
  CHECK(input.beads == 6);
  CHECK(input.vmc_presteps == 8);
  CHECK(parse(R"(<qmc><timestep>0.125</timestep><beta>1</beta></qmc>)").beads == 8);
  CHECK(parse(R"(<qmc><timestep>0.008</timestep><beta>3.2</beta></qmc>)").beads == 400);
  CHECK(parse(R"(<qmc><timestep>0.008</timestep><beta>3.19</beta></qmc>)").beads == 398);
  CHECK_THROWS_AS(parse(R"(<qmc><beads>1</beads></qmc>)"), UniformCommunicateError);
  CHECK_THROWS_AS(parse(R"(<qmc><beads>20x</beads></qmc>)"), UniformCommunicateError);
  CHECK_THROWS_AS(parse(R"(<qmc><beads>20</beads><beads>30</beads></qmc>)"), UniformCommunicateError);
  CHECK_THROWS_AS(parse(R"(<qmc><beads>20</beads><timestep>0</timestep></qmc>)"), UniformCommunicateError);
  CHECK_THROWS_AS(parse(R"(<qmc><beads>20</beads><nonlocalmoves>yes</nonlocalmoves></qmc>)"), UniformCommunicateError);
  CHECK_THROWS_AS(parse(R"(<qmc><beads>20</beads><vmcprestep>3</vmcprestep></qmc>)"), UniformCommunicateError);
}

TEST_CASE("RMC batched driver selection", "[drivers]")
{
  const ProjectData batch(ProjectData::DriverVersion::BATCH);
  Libxml2Document doc;
  REQUIRE(doc.parseFromString(R"(<qmc method="rmc" move="pbyp"/>)"));
  CHECK(QMCDriverFactory(batch).readSection(doc.getRoot()).new_run_type == QMCRunType::RMC_BATCH);
  Libxml2Document allp;
  REQUIRE(allp.parseFromString(R"(<qmc method="rmc" move="allp"/>)"));
  CHECK_THROWS_AS(QMCDriverFactory(batch).readSection(allp.getRoot()), UniformCommunicateError);
}

TEST_CASE("RMC path rotation and bounce", "[drivers]")
{
  using WP = WalkerProperties::Indexes;
  RMCPath::Walker walker(1);
  walker.Properties(WP::LOCALENERGY) = 0;
  RMCPath path(4, walker, WP::NUMPROPERTIES + 1);
  for (int i = 1; i <= 5; ++i)
  {
    walker.Properties(WP::LOCALENERGY) = i;
    path.advance(walker);
  }
  CHECK(path.head().energy() == 5);
  CHECK(path.center().energy() == 4);
  CHECK(path.nextToTail().energy() == 3);
  CHECK(path.tail().energy() == 2);

  path.bounce();
  CHECK(path.head().energy() == 2);
  CHECK(path.center().energy() == 3);
  CHECK(path.tail().energy() == 5);
  CHECK(path.tail().age == 1);
  walker.Properties(WP::LOCALENERGY) = 6;
  walker.getPropertyBase()[WP::NUMPROPERTIES] = -12;
  path.advance(walker);
  CHECK(path.head().energy() == 6);
  CHECK(path.head().properties.at(WP::NUMPROPERTIES) == -12);
  CHECK(path.center().energy() == 2);
  CHECK(path.tail().energy() == 4);
  CHECK(path.oldestBead() == 0);
}
} // namespace qmcplusplus
