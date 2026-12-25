#include <algorithm>
#include <functional>
#include <set>

#include "HCheckConfig.h"
#include "Highs.h"
#include "catch.hpp"
#include "lp_data/HighsLp.h"
#include "mip/HighsCliqueTable.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "parallel/HighsTaskExecutor.h"
#include "presolve/HighsSymmetry.h"
#include "util/HighsRandom.h"
#include "util/HighsTimer.h"

const bool dev_run = false;

static HighsLp buildAssignmentModel() {
  // 3 tasks assigned to 4 identical machines.
  // Variables x[i][j] = 1 if task i uses machine j.
  // Constraints:
  //   x[i][1] + x[i][2] + x[i][3] + x[i][4] >= 1  (coverage, i=1,2,3)
  //   x[1][j] + x[2][j] + x[3][j] <= 1            (packing , j=1,2,3,4)
  //
  // Different costs per task break task-symmetry, keeping only machine
  // symmetry. The 4 machines are interchangeable => full orbitope with 3 rows
  // and 4 columns.
  HighsLp lp;
  lp.num_col_ = 12;
  lp.num_row_ = 7;
  lp.col_cost_ = {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
  lp.col_lower_.assign(12, 0.0);
  lp.col_upper_.assign(12, 1.0);
  lp.integrality_.assign(12, HighsVarType::kInteger);
  lp.row_lower_ = {1, 1, 1, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf};
  lp.row_upper_.assign(7, 1.0);
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24};
  lp.a_matrix_.index_ = {0, 3, 0, 4, 0, 5, 0, 6, 1, 3, 1, 4,
                         1, 5, 1, 6, 2, 3, 2, 4, 2, 5, 2, 6};
  lp.a_matrix_.value_.assign(24, 1.0);
  return lp;
}

TEST_CASE("symmetry-time-limit", "[highs_test_symmetry]") {
  // The first refinement of a large model takes minutes
  const HighsLp lp = buildAssignmentModel();
  HighsTimer timer;
  timer.start();
  for (const double time_limit : {0.0, kHighsInf}) {
    HighsSymmetryDetection detection;
    detection.loadModelAsGraph(lp, 1e-8);
    REQUIRE(detection.initializeDetection(&timer, time_limit) ==
            (time_limit > 0));
  }
}

TEST_CASE("symmetry-work-limit", "[highs_test_symmetry]") {
  // The refinement of a model that is symmetric stops at the limit, and does
  // not when its work stays below it
  const HighsLp lp = buildAssignmentModel();
  HighsSymmetryDetection unlimited;
  unlimited.loadModelAsGraph(lp, 1e-8);
  REQUIRE(unlimited.initializeDetection());
  for (const int64_t limit : {unlimited.work / 2, unlimited.work + 1}) {
    HighsSymmetryDetection detection;
    detection.workLimit = static_cast<double>(limit);
    detection.loadModelAsGraph(lp, 1e-8);
    REQUIRE(detection.initializeDetection() == (limit > unlimited.work));
    REQUIRE((detection.work < unlimited.work) == (limit < unlimited.work));
  }
}

TEST_CASE("symmetry-orbitope-detection", "[highs_test_symmetry]") {
  HighsLp lp = buildAssignmentModel();

  HighsTaskExecutor::initialize(1);

  HighsSymmetryDetection detection;
  detection.loadModelAsGraph(lp, 1e-8);

  bool initialized = detection.initializeDetection();
  REQUIRE(initialized);

  // run symmetry detection
  HighsSymmetries symmetries;
  detection.run(symmetries);

  if (dev_run) {
    printf("numGenerators = %d\n", static_cast<int>(symmetries.numGenerators));
    printf("numPerms = %d\n", static_cast<int>(symmetries.numPerms));
    printf("orbitopes = %d\n", static_cast<int>(symmetries.orbitopes.size()));
  }

  // Should find generators (4 machines need 3 generators)
  REQUIRE(symmetries.numGenerators > 0);

  // Should find exactly one full orbitope (3 rows x 4 columns)
  REQUIRE(symmetries.orbitopes.size() == 1);
  REQUIRE(symmetries.orbitopes[0].numRows == 3);
  REQUIRE(symmetries.orbitopes[0].rowLength == 4);

  // Exercise determineOrbitopeType / detectSetPackingRows.
  // Register assignment cliques: for each task i, x[i][1..4] form a clique.
  HighsCliqueTable cliquetable(12);
  HighsCliqueTable::CliqueVar clique0[] = {{0, 1}, {1, 1}, {2, 1}, {3, 1}};
  HighsCliqueTable::CliqueVar clique1[] = {{4, 1}, {5, 1}, {6, 1}, {7, 1}};
  HighsCliqueTable::CliqueVar clique2[] = {{8, 1}, {9, 1}, {10, 1}, {11, 1}};
  cliquetable.doAddClique(clique0, 4, true);
  cliquetable.doAddClique(clique1, 4, true);
  cliquetable.doAddClique(clique2, 4, true);

  symmetries.orbitopes[0].determineOrbitopeType(cliquetable);

  // All 3 rows should be detected as set packing
  REQUIRE(symmetries.orbitopes[0].numSetPackingRows == 3);

  HighsTaskExecutor::shutdown();
}

TEST_CASE("symmetry-get-branching-column", "[highs_test_symmetry]") {
  // Exercise getBranchingColumn: if we ask to branch on a column that is not
  // the leftmost unfixed in its orbitope row, it should return the leftmost.
  HighsLp lp = buildAssignmentModel();

  HighsTaskExecutor::initialize(1);

  HighsSymmetryDetection detection;
  detection.loadModelAsGraph(lp, 1e-8);
  REQUIRE(detection.initializeDetection());

  HighsSymmetries symmetries;
  detection.run(symmetries);
  REQUIRE(symmetries.orbitopes.size() == 1);

  HighsCliqueTable cliquetable(12);
  HighsCliqueTable::CliqueVar clique0[] = {{0, 1}, {1, 1}, {2, 1}, {3, 1}};
  HighsCliqueTable::CliqueVar clique1[] = {{4, 1}, {5, 1}, {6, 1}, {7, 1}};
  HighsCliqueTable::CliqueVar clique2[] = {{8, 1}, {9, 1}, {10, 1}, {11, 1}};
  cliquetable.doAddClique(clique0, 4, true);
  cliquetable.doAddClique(clique1, 4, true);
  cliquetable.doAddClique(clique2, 4, true);
  symmetries.orbitopes[0].determineOrbitopeType(cliquetable);

  const auto& orb = symmetries.orbitopes[0];
  std::vector<double> colLower(12, 0.0);
  std::vector<double> colUpper(12, 1.0);

  // With all columns unfixed, branching on orb(0,1) should redirect to orb(0,0)
  HighsInt redirected = orb.getBranchingColumn(colLower, colUpper, orb(0, 1));
  REQUIRE(redirected == orb(0, 0));

  // If orb(0,0) is already fixed, branching on orb(0,1) should stay at orb(0,1)
  colLower[orb(0, 0)] = 1.0;
  HighsInt notRedirected =
      orb.getBranchingColumn(colLower, colUpper, orb(0, 1));
  REQUIRE(notRedirected == orb(0, 1));

  HighsTaskExecutor::shutdown();
}

TEST_CASE("symmetry-orbital-fixing", "[highs_test_symmetry]") {
  // Unit test for orbitalFixing (which dispatches to
  // orbitalFixingForPackingOrbitope when all rows are set-packing).
  HighsLp lp = buildAssignmentModel();

  // Use Highs to get MIP solver infrastructure
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();

  HighsTaskExecutor::initialize(1);

  // Detect symmetry
  HighsSymmetryDetection detection;
  detection.loadModelAsGraph(lp, 1e-8);
  REQUIRE(detection.initializeDetection());

  HighsSymmetries symmetries;
  detection.run(symmetries);
  REQUIRE(symmetries.orbitopes.size() == 1);

  // Set up orbitope as packing
  HighsCliqueTable::CliqueVar clique0[] = {{0, 1}, {1, 1}, {2, 1}, {3, 1}};
  HighsCliqueTable::CliqueVar clique1[] = {{4, 1}, {5, 1}, {6, 1}, {7, 1}};
  HighsCliqueTable::CliqueVar clique2[] = {{8, 1}, {9, 1}, {10, 1}, {11, 1}};
  mipsolver.mipdata_->cliquetable.doAddClique(clique0, 4, true);
  mipsolver.mipdata_->cliquetable.doAddClique(clique1, 4, true);
  mipsolver.mipdata_->cliquetable.doAddClique(clique2, 4, true);
  symmetries.orbitopes[0].determineOrbitopeType(
      mipsolver.mipdata_->cliquetable);
  REQUIRE(symmetries.orbitopes[0].numSetPackingRows == 3);

  const auto& orb = symmetries.orbitopes[0];

  // Branch on columns in two different rows of the orbitope.
  // Row 0 at column position 0, row 1 at column position 1.
  // This creates a scenario where orbital fixing can deduce cross-row fixings.
  HighsDomain& domain = mipsolver.mipdata_->getDomain();
  domain.changeBound(HighsBoundType::kLower, orb(0, 0), 1.0,
                     HighsDomain::Reason::branching());
  domain.changeBound(HighsBoundType::kLower, orb(1, 1), 1.0,
                     HighsDomain::Reason::branching());

  // Call the public orbitalFixing method
  HighsInt numFixed = orb.orbitalFixing(domain);

  if (dev_run) {
    printf("numFixed = %d\n", static_cast<int>(numFixed));
  }

  // Orbital fixing should deduce additional fixings from the orbitope structure
  REQUIRE(numFixed > 0);

  HighsTaskExecutor::shutdown();
}

TEST_CASE("symmetry-orbital-fixing-full-orbitope", "[highs_test_symmetry]") {
  // Unit test for orbitalFixingForFullOrbitope.
  // Without registering cliques, all rows are kRowNotPacking and the
  // full orbitope path is taken.
  HighsLp lp = buildAssignmentModel();

  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();

  HighsTaskExecutor::initialize(1);

  // Detect symmetry
  HighsSymmetryDetection detection;
  detection.loadModelAsGraph(lp, 1e-8);
  REQUIRE(detection.initializeDetection());

  HighsSymmetries symmetries;
  detection.run(symmetries);
  REQUIRE(symmetries.orbitopes.size() == 1);

  // Call determineOrbitopeType with an empty clique table so columnToRow
  // is populated but no rows are detected as set-packing.
  HighsCliqueTable cliquetable(12);
  symmetries.orbitopes[0].determineOrbitopeType(cliquetable);
  REQUIRE(symmetries.orbitopes[0].numSetPackingRows == 0);

  const auto& orb = symmetries.orbitopes[0];

  // Branch by fixing entries to zero — this leaves free entries for the
  // full orbitope algorithm to resolve via lexicographic reasoning.
  HighsDomain& domain = mipsolver.mipdata_->getDomain();
  domain.changeBound(HighsBoundType::kUpper, orb(0, 0), 0.0,
                     HighsDomain::Reason::branching());
  domain.changeBound(HighsBoundType::kUpper, orb(1, 0), 0.0,
                     HighsDomain::Reason::branching());

  // Call orbitalFixing — should dispatch to orbitalFixingForFullOrbitope
  HighsInt numFixed = orb.orbitalFixing(domain);

  if (dev_run) {
    printf("numFixed (full orbitope) = %d\n", static_cast<int>(numFixed));
  }

  // Full orbitope fixing should deduce fixings from the lexicographic structure
  REQUIRE(numFixed > 0);

  HighsTaskExecutor::shutdown();
}

TEST_CASE("symmetry-propagate-orbitopes", "[highs_test_symmetry]") {
  // Unit test for HighsSymmetries::propagateOrbitopes which looks up
  // branched columns in columnToOrbitope and dispatches to orbitalFixing.
  HighsLp lp = buildAssignmentModel();

  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();

  HighsTaskExecutor::initialize(1);

  HighsSymmetryDetection detection;
  detection.loadModelAsGraph(lp, 1e-8);
  REQUIRE(detection.initializeDetection());

  HighsSymmetries symmetries;
  detection.run(symmetries);
  REQUIRE(symmetries.orbitopes.size() == 1);

  // Set up as packing orbitope
  HighsCliqueTable::CliqueVar clique0[] = {{0, 1}, {1, 1}, {2, 1}, {3, 1}};
  HighsCliqueTable::CliqueVar clique1[] = {{4, 1}, {5, 1}, {6, 1}, {7, 1}};
  HighsCliqueTable::CliqueVar clique2[] = {{8, 1}, {9, 1}, {10, 1}, {11, 1}};
  mipsolver.mipdata_->cliquetable.doAddClique(clique0, 4, true);
  mipsolver.mipdata_->cliquetable.doAddClique(clique1, 4, true);
  mipsolver.mipdata_->cliquetable.doAddClique(clique2, 4, true);
  symmetries.orbitopes[0].determineOrbitopeType(
      mipsolver.mipdata_->cliquetable);
  REQUIRE(symmetries.orbitopes[0].numSetPackingRows == 3);

  const auto& orb = symmetries.orbitopes[0];

  // Branch on two rows
  HighsDomain& domain = mipsolver.mipdata_->getDomain();
  domain.changeBound(HighsBoundType::kLower, orb(0, 0), 1.0,
                     HighsDomain::Reason::branching());
  domain.changeBound(HighsBoundType::kLower, orb(1, 1), 1.0,
                     HighsDomain::Reason::branching());

  // Call propagateOrbitopes on HighsSymmetries
  HighsInt numFixed = symmetries.propagateOrbitopes(domain);

  if (dev_run) {
    printf("numFixed (propagateOrbitopes) = %d\n", static_cast<int>(numFixed));
  }

  REQUIRE(numFixed > 0);

  HighsTaskExecutor::shutdown();
}

TEST_CASE("issue-3166", "[highs_test_symmetry]") {
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-3166.mps";

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(filename);

  const HighsLp& lp = highs.getLp();

  HighsTaskExecutor::initialize(1);

  HighsSymmetryDetection detection;
  detection.loadModelAsGraph(lp, 1e-8);

  bool initialized = detection.initializeDetection();
  REQUIRE(initialized);

  HighsSymmetries symmetries;
  detection.run(symmetries);

  REQUIRE(symmetries.numGenerators >= 0);

  HighsTaskExecutor::shutdown();
}

TEST_CASE("symmetry-orbitope-keeps-every-solution", "[highs_test_symmetry]") {
  // Interchangeable blocks of binary items. An item is in at most one block,
  // missing from at most one, or free, so that the orbitope has set packing
  // rows, negated ones and ordinary ones. Branch at random with orbitopal
  // fixing at every node: of every set of solutions that only differ in the
  // order of the blocks, at least one has to be reached.
  HighsTaskExecutor::initialize(1);
  HighsRandom random(1);
  for (HighsInt model = 0; model < 500; ++model) {
    const HighsInt numBlocks = 2 + random.integer(3);
    const HighsInt numItems = 2 + random.integer(2);
    const HighsInt numCol = numBlocks * numItems;
    enum : HighsInt { kMissingOnce, kInOnce, kFree };

    HighsLp lp;
    lp.num_col_ = numCol;
    lp.num_row_ = numItems;
    std::vector<HighsInt> kind;
    for (HighsInt i = 0; i < numItems; ++i) {
      kind.push_back(random.integer(3));
      lp.row_lower_.push_back(kind[i] == kMissingOnce ? numBlocks - 1.0 : 0.0);
      lp.row_upper_.push_back(kind[i] == kInOnce ? 1.0 : numBlocks);
    }
    lp.a_matrix_.start_.assign(1, 0);
    for (HighsInt col = 0; col < numCol; ++col) {
      lp.col_cost_.push_back(0.0);
      lp.col_lower_.push_back(0.0);
      lp.col_upper_.push_back(1.0);
      lp.integrality_.push_back(HighsVarType::kInteger);
      lp.a_matrix_.index_.push_back(col % numItems);
      lp.a_matrix_.value_.push_back(1.0);
      lp.a_matrix_.start_.push_back(col + 1);
    }
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;

    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    HighsCallback callback(&highs);
    HighsSolution solution;
    HighsMipSolver mipsolver(callback, highs.getOptions(), lp, solution);
    mipsolver.mipdata_ =
        std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
    HighsMipSolverData& mipdata = *mipsolver.mipdata_;
    mipdata.feastol = 1e-6;
    mipdata.epsilon = 1e-9;
    mipdata.setupDomainPropagation();
    mipdata.getDomain().computeRowActivities();
    for (HighsInt i = 0; i < numItems; ++i) {
      if (kind[i] == kFree) continue;
      std::vector<HighsCliqueTable::CliqueVar> clique;
      for (HighsInt block = 0; block < numBlocks; ++block)
        clique.emplace_back(block * numItems + i, kind[i] == kInOnce);
      mipdata.cliquetable.addClique(mipsolver, clique.data(), clique.size());
    }

    HighsOrbitopeMatrix orbitope;
    orbitope.rowLength = numBlocks;
    orbitope.numRows = numItems;
    for (HighsInt col = 0; col < numCol; ++col) orbitope.matrix.push_back(col);
    orbitope.determineOrbitopeType(mipdata.cliquetable);

    // a solution as the sorted item sets of its blocks
    using Family = std::vector<HighsInt>;
    std::set<Family> families;
    for (HighsInt x = 0; x < (HighsInt{1} << numCol); ++x) {
      Family blocks;
      for (HighsInt block = 0; block < numBlocks; ++block)
        blocks.push_back(x >> (block * numItems) &
                         ((HighsInt{1} << numItems) - 1));
      bool feasible = true;
      for (HighsInt i = 0; i < numItems; ++i) {
        const HighsInt count =
            std::count_if(blocks.begin(), blocks.end(),
                          [&](HighsInt items) { return items >> i & 1; });
        feasible =
            feasible && count >= lp.row_lower_[i] && count <= lp.row_upper_[i];
      }
      std::sort(blocks.begin(), blocks.end());
      if (feasible) families.insert(blocks);
    }

    std::set<Family> reached;
    std::function<void(HighsDomain)> search = [&](HighsDomain domain) {
      domain.propagate();
      if (domain.infeasible()) return;
      if (domain.getBranchDepth() > 0) orbitope.orbitalFixing(domain);
      if (domain.infeasible()) return;
      std::vector<HighsInt> unfixed;
      Family blocks(numBlocks);
      for (HighsInt col = 0; col < numCol; ++col) {
        if (!domain.isFixed(col)) unfixed.push_back(col);
        if (domain.col_lower_[col] == 1.0)
          blocks[col / numItems] |= HighsInt{1} << (col % numItems);
      }
      if (unfixed.empty()) {
        std::sort(blocks.begin(), blocks.end());
        reached.insert(blocks);
        return;
      }
      const HighsInt col = unfixed[random.integer(unfixed.size())];
      HighsDomain up = domain;
      up.changeBound(HighsBoundType::kLower, col, 1.0,
                     HighsDomain::Reason::branching());
      domain.changeBound(HighsBoundType::kUpper, col, 0.0,
                         HighsDomain::Reason::branching());
      search(up);
      search(domain);
    };
    search(mipdata.getDomain());
    CAPTURE(model, numBlocks, numItems, kind);
    REQUIRE(reached == families);
  }
  HighsTaskExecutor::shutdown();
}
