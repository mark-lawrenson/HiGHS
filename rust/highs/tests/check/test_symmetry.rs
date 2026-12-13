//! Port of `check/TestSymmetry.cpp`.
use highs::highs_api::highs::*;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_callback::*;
use highs::lp_data::highs_lp::*;
use highs::lp_data::highs_solution::*;
use highs::lp_data::highs_status::*;
use highs::lp_data::h_struct::*;
use highs::mip::highs_clique_table::*;
use highs::mip::highs_domain::*;
use highs::mip::highs_domain_change::*;
use highs::mip::highs_mip_solver::*;
use highs::mip::highs_mip_solver_data::*;
use highs::parallel::highs_task_executor::*;
use highs::presolve::highs_symmetry::*;
use highs::util::highs_int::*;

const dev_run: bool = false;

fn build_assignment_model() -> HighsLp {
    // 3 tasks assigned to 4 identical machines.
    // Variables x[i][j] = 1 if task i uses machine j.
    // Constraints:
    //   x[i][1] + x[i][2] + x[i][3] + x[i][4] >= 1  (coverage, i=1,2,3)
    //   x[1][j] + x[2][j] + x[3][j] <= 1            (packing , j=1,2,3,4)
    //
    // Different costs per task break task-symmetry, keeping only machine
    // symmetry. The 4 machines are interchangeable => full orbitope with 3 rows
    // and 4 columns.
    let mut lp = HighsLp::default();
    lp.num_col_ = 12;
    lp.num_row_ = 7;
    lp.col_cost_ = vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0];
    lp.col_lower_ = vec![0.0; 12];
    lp.col_upper_ = vec![1.0; 12];
    lp.integrality_ = vec![HighsVarType::kInteger; 12];
    lp.row_lower_ = vec![1.0, 1.0, 1.0, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![1.0; 7];
    lp.a_matrix_.start_ = vec![0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24];
    lp.a_matrix_.index_ = vec![0, 3, 0, 4, 0, 5, 0, 6, 1, 3, 1, 4, 1, 5, 1, 6, 2, 3, 2, 4, 2, 5, 2, 6];
    lp.a_matrix_.value_ = vec![1.0; 24];
    lp
}

fn assignment_cliques() -> [[CliqueVar; 4]; 3] {
    let c = |col: HighsInt| CliqueVar::new(col, 1);
    [
        [c(0), c(1), c(2), c(3)],
        [c(4), c(5), c(6), c(7)],
        [c(8), c(9), c(10), c(11)],
    ]
}

#[test]
fn parallel_detection_uses_the_loaded_graph() {
    use highs::parallel::highs_parallel::TaskGroup;

    let mut lp = build_assignment_model();
    let mut detection = HighsSymmetryDetection::default();
    detection.load_model_as_graph(&lp, 1e-8);
    assert!(detection.initialize_detection());
    // Reusing the source LP must not change the graph handed to the task.
    lp.integrality_.fill(HighsVarType::kContinuous);

    HighsTaskExecutor::initialize(2);
    let (send, receive) = std::sync::mpsc::channel();
    let group = TaskGroup::new();
    group.spawn(move || {
        let mut result = HighsSymmetries::default();
        detection.run(&mut result, None, kHighsInf);
        send.send(result).unwrap();
    });
    // Receive before sync so the submitting thread cannot run the task.
    let result = receive.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
    group.sync();
    drop(group);
    HighsTaskExecutor::shutdown(true);
    assert_eq!(result.orbitopes.len(), 1);
    assert_eq!(result.orbitopes[0].num_rows, 3);
    assert_eq!(result.orbitopes[0].row_length, 4);
}

#[test]
fn symmetry_orbitope_detection() {
    let lp = build_assignment_model();

    HighsTaskExecutor::initialize(1);

    let mut detection = HighsSymmetryDetection::default();
    detection.load_model_as_graph(&lp, 1e-8);

    let initialized = detection.initialize_detection();
    assert!(initialized);

    // run symmetry detection
    let mut symmetries = HighsSymmetries::default();
    detection.run(&mut symmetries, None, kHighsInf);

    if dev_run {
        println!("numGenerators = {}", symmetries.num_generators);
        println!("numPerms = {}", symmetries.num_perms);
        println!("orbitopes = {}", symmetries.orbitopes.len());
    }

    // Should find generators (4 machines need 3 generators)
    assert!(symmetries.num_generators > 0);

    // Should find exactly one full orbitope (3 rows x 4 columns)
    assert_eq!(symmetries.orbitopes.len(), 1);
    assert_eq!(symmetries.orbitopes[0].num_rows, 3);
    assert_eq!(symmetries.orbitopes[0].row_length, 4);

    // Exercise determineOrbitopeType / detectSetPackingRows.
    // Register assignment cliques: for each task i, x[i][1..4] form a clique.
    let mut cliquetable = HighsCliqueTable::new(12);
    for clique in assignment_cliques().iter() {
        cliquetable.do_add_clique(clique, true, kHighsIInf);
    }

    symmetries.orbitopes[0].determine_orbitope_type(&mut cliquetable);

    // All 3 rows should be detected as set packing
    assert_eq!(symmetries.orbitopes[0].num_set_packing_rows, 3);

    HighsTaskExecutor::shutdown(false);
}

#[test]
fn symmetry_get_branching_column() {
    // Exercise getBranchingColumn: if we ask to branch on a column that is not
    // the leftmost unfixed in its orbitope row, it should return the leftmost.
    let lp = build_assignment_model();

    HighsTaskExecutor::initialize(1);

    let mut detection = HighsSymmetryDetection::default();
    detection.load_model_as_graph(&lp, 1e-8);
    assert!(detection.initialize_detection());

    let mut symmetries = HighsSymmetries::default();
    detection.run(&mut symmetries, None, kHighsInf);
    assert_eq!(symmetries.orbitopes.len(), 1);

    let mut cliquetable = HighsCliqueTable::new(12);
    for clique in assignment_cliques().iter() {
        cliquetable.do_add_clique(clique, true, kHighsIInf);
    }
    symmetries.orbitopes[0].determine_orbitope_type(&mut cliquetable);

    let orb = &symmetries.orbitopes[0];
    let mut col_lower = vec![0.0; 12];
    let col_upper = vec![1.0; 12];

    // With all columns unfixed, branching on orb(0,1) should redirect to orb(0,0)
    let redirected = orb.get_branching_column(&col_lower, &col_upper, orb.entry(0, 1));
    assert_eq!(redirected, orb.entry(0, 0));

    // If orb(0,0) is already fixed, branching on orb(0,1) should stay at orb(0,1)
    col_lower[orb.entry(0, 0) as usize] = 1.0;
    let not_redirected = orb.get_branching_column(&col_lower, &col_upper, orb.entry(0, 1));
    assert_eq!(not_redirected, orb.entry(0, 1));

    HighsTaskExecutor::shutdown(false);
}

/// The set-up the orbital fixing tests share: a MIP solver for the
/// assignment model with its domain propagation, as in the C++.
fn mip_solver_for(highs: &mut Highs, lp: &HighsLp, solution: &HighsSolution) -> Box<HighsMipSolver> {
    highs.set_option_value("output_flag", false);
    highs.pass_model(lp.clone());

    let options = highs.get_options().clone();
    let mut callback = HighsCallback::new(highs);
    let mut mipsolver = Box::new(HighsMipSolver::new(&mut callback, &options, lp, solution, false, 0));
    let mipdata = HighsMipSolverData::new(&mut *mipsolver as *mut HighsMipSolver);
    mipsolver.set_mipdata(Some(mipdata));
    mipsolver.mipdata_mut().feastol = 1e-6;
    mipsolver.mipdata_mut().setup_domain_propagation();
    mipsolver
}

#[test]
fn symmetry_orbital_fixing() {
    // Unit test for orbitalFixing (which dispatches to
    // orbitalFixingForPackingOrbitope when all rows are set-packing).
    let lp = build_assignment_model();

    // Use Highs to get MIP solver infrastructure
    let mut highs = Highs::default();
    let solution = HighsSolution::default();
    let mut mipsolver = mip_solver_for(&mut highs, &lp, &solution);

    HighsTaskExecutor::initialize(1);

    // Detect symmetry
    let mut detection = HighsSymmetryDetection::default();
    detection.load_model_as_graph(&lp, 1e-8);
    assert!(detection.initialize_detection());

    let mut symmetries = HighsSymmetries::default();
    detection.run(&mut symmetries, None, kHighsInf);
    assert_eq!(symmetries.orbitopes.len(), 1);

    // Set up orbitope as packing
    let mipdata = mipsolver.mipdata_mut();
    for clique in assignment_cliques().iter() {
        mipdata.cliquetable.do_add_clique(clique, true, kHighsIInf);
    }
    symmetries.orbitopes[0].determine_orbitope_type(&mut mipdata.cliquetable);
    assert_eq!(symmetries.orbitopes[0].num_set_packing_rows, 3);

    let orb = &symmetries.orbitopes[0];

    // Branch on columns in two different rows of the orbitope.
    // Row 0 at column position 0, row 1 at column position 1.
    // This creates a scenario where orbital fixing can deduce cross-row fixings.
    let (domain, ctx) = mipdata.domain_for_propagation();
    domain.change_bound_col(ctx, HighsBoundType::kLower, orb.entry(0, 0), 1.0, Reason::branching());
    domain.change_bound_col(ctx, HighsBoundType::kLower, orb.entry(1, 1), 1.0, Reason::branching());

    // Call the public orbitalFixing method
    let num_fixed = orb.orbital_fixing(ctx, domain);

    if dev_run {
        println!("numFixed = {num_fixed}");
    }

    // Orbital fixing should deduce additional fixings from the orbitope structure
    assert!(num_fixed > 0);

    HighsTaskExecutor::shutdown(false);
}

#[test]
fn symmetry_orbital_fixing_full_orbitope() {
    // Unit test for orbitalFixingForFullOrbitope.
    // Without registering cliques, all rows are kRowNotPacking and the
    // full orbitope path is taken.
    let lp = build_assignment_model();

    let mut highs = Highs::default();
    let solution = HighsSolution::default();
    let mut mipsolver = mip_solver_for(&mut highs, &lp, &solution);

    HighsTaskExecutor::initialize(1);

    // Detect symmetry
    let mut detection = HighsSymmetryDetection::default();
    detection.load_model_as_graph(&lp, 1e-8);
    assert!(detection.initialize_detection());

    let mut symmetries = HighsSymmetries::default();
    detection.run(&mut symmetries, None, kHighsInf);
    assert_eq!(symmetries.orbitopes.len(), 1);

    // Call determineOrbitopeType with an empty clique table so columnToRow
    // is populated but no rows are detected as set-packing.
    let mut cliquetable = HighsCliqueTable::new(12);
    symmetries.orbitopes[0].determine_orbitope_type(&mut cliquetable);
    assert_eq!(symmetries.orbitopes[0].num_set_packing_rows, 0);

    let orb = &symmetries.orbitopes[0];

    // Branch by fixing entries to zero — this leaves free entries for the
    // full orbitope algorithm to resolve via lexicographic reasoning.
    let (domain, ctx) = mipsolver.mipdata_mut().domain_for_propagation();
    domain.change_bound_col(ctx, HighsBoundType::kUpper, orb.entry(0, 0), 0.0, Reason::branching());
    domain.change_bound_col(ctx, HighsBoundType::kUpper, orb.entry(1, 0), 0.0, Reason::branching());

    // Call orbitalFixing — should dispatch to orbitalFixingForFullOrbitope
    let num_fixed = orb.orbital_fixing(ctx, domain);

    if dev_run {
        println!("numFixed (full orbitope) = {num_fixed}");
    }

    // Full orbitope fixing should deduce fixings from the lexicographic structure
    assert!(num_fixed > 0);

    HighsTaskExecutor::shutdown(false);
}

#[test]
fn symmetry_propagate_orbitopes() {
    // Unit test for HighsSymmetries::propagateOrbitopes which looks up
    // branched columns in columnToOrbitope and dispatches to orbitalFixing.
    let lp = build_assignment_model();

    let mut highs = Highs::default();
    let solution = HighsSolution::default();
    let mut mipsolver = mip_solver_for(&mut highs, &lp, &solution);

    HighsTaskExecutor::initialize(1);

    let mut detection = HighsSymmetryDetection::default();
    detection.load_model_as_graph(&lp, 1e-8);
    assert!(detection.initialize_detection());

    let mut symmetries = HighsSymmetries::default();
    detection.run(&mut symmetries, None, kHighsInf);
    assert_eq!(symmetries.orbitopes.len(), 1);

    // Set up as packing orbitope
    let mipdata = mipsolver.mipdata_mut();
    for clique in assignment_cliques().iter() {
        mipdata.cliquetable.do_add_clique(clique, true, kHighsIInf);
    }
    symmetries.orbitopes[0].determine_orbitope_type(&mut mipdata.cliquetable);
    assert_eq!(symmetries.orbitopes[0].num_set_packing_rows, 3);

    let (c00, c11) = {
        let orb = &symmetries.orbitopes[0];
        (orb.entry(0, 0), orb.entry(1, 1))
    };

    // Branch on two rows
    let (domain, ctx) = mipdata.domain_for_propagation();
    domain.change_bound(ctx, HighsDomainChange::new(1.0, c00, HighsBoundType::kLower), Reason::branching());
    domain.change_bound(ctx, HighsDomainChange::new(1.0, c11, HighsBoundType::kLower), Reason::branching());

    // Call propagateOrbitopes on HighsSymmetries
    let num_fixed = symmetries.propagate_orbitopes(ctx, domain);

    if dev_run {
        println!("numFixed (propagateOrbitopes) = {num_fixed}");
    }

    assert!(num_fixed > 0);

    HighsTaskExecutor::shutdown(false);
}

#[test]
fn issue_3166() {
    let filename = crate::instance("issue-3166.mps");

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.read_model(&filename);

    let lp = highs.get_lp();

    HighsTaskExecutor::initialize(1);

    let mut detection = HighsSymmetryDetection::default();
    detection.load_model_as_graph(lp, 1e-8);

    let initialized = detection.initialize_detection();
    assert!(initialized);

    let mut symmetries = HighsSymmetries::default();
    detection.run(&mut symmetries, None, kHighsInf);

    assert!(symmetries.num_generators >= 0);

    HighsTaskExecutor::shutdown(false);
}
