//! Port of `highs/lp_data/HighsModelUtils.cpp`, `highs/lp_data/HighsModelUtils.h`.

use crate::io::highs_io::{HighsOutput, c_format_g, highs_double_to_string, highs_fprintf_string, highs_gap_to_string};
use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::{HighsBasis, HighsSolution, StatusString};
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_options::HighsOptions;
use crate::model::highs_model::HighsModel;

pub fn write_solution_file(
    file: &mut HighsOutput, options: &HighsOptions, model: &HighsModel, basis: &HighsBasis,
    solution: &HighsSolution, info: &HighsInfo, model_status: HighsModelStatus, style: HighsInt,
) {
    let lp = &model.lp_;
    let mut print = |s: &str| highs_fprintf_string(Some(file), &options.log_options, s);
    let number = |x| highs_double_to_string(x, kHighsSolutionValueToStringTolerance);
    let mip_gap = model.is_mip() && solution.value_valid && info.mip_gap < kHighsInf;
    let parts = [
        ("Columns", &lp.col_names_, &lp.col_lower_, &lp.col_upper_, &solution.col_value, &solution.col_dual, &basis.col_status),
        ("Rows", &lp.row_names_, &lp.row_lower_, &lp.row_upper_, &solution.row_value, &solution.row_dual, &basis.row_status),
    ];
    if style == kSolutionStyleOldRaw {
        if !solution.value_valid && !solution.dual_valid && !basis.valid { return; }
        print(&format!("{} {} : Number of columns and rows for primal or dual solution or basis\n", lp.num_col_, lp.num_row_));
        for (valid, name) in [(solution.value_valid, "Primal solution"), (solution.dual_valid, "Dual solution"), (basis.valid, "Basis")] {
            print(&format!("{} {name}\n", if valid { 'T' } else { 'F' }));
        }
        for (title, names, _, _, primal, dual, status) in parts {
            print(&format!("{title}\n"));
            for i in 0..names.len() {
                let mut line = String::new();
                if solution.value_valid { line += &format!("{} ", c_format_g(primal[i], 15)); }
                if solution.dual_valid { line += &format!("{} ", c_format_g(dual[i], 15)); }
                if basis.valid { line += &(status[i] as HighsInt).to_string(); }
                print(&(line + "\n"));
            }
        }
    } else if style == kSolutionStylePretty {
        for (title, names, lower, upper, primal, dual, status) in parts {
            let types = title == "Columns" && !lp.integrality_.is_empty();
            print(&format!("{title}\n"));
            print(&format!("    Index Status        Lower        Upper       Primal         Dual{}  Name\n",
                           if types { "  Type      " } else { "" }));
            for i in 0..names.len() {
                let bs = if basis.valid { status_to_string(status[i], lower[i], upper[i]) } else { String::new() };
                let x = if solution.value_valid { c_format_g(primal[i], 6) } else { String::new() };
                let y = if solution.dual_valid { c_format_g(dual[i], 6) } else { String::new() };
                let kind = if types {
                    match lp.integrality_[i] {
                        HighsVarType::kContinuous => "  Continuous",
                        HighsVarType::kInteger => "  Integer   ",
                        HighsVarType::kSemiContinuous => "  Semi-conts",
                        HighsVarType::kSemiInteger => "  Semi-int  ",
                        HighsVarType::kImplicitInteger => "  ImpliedInt",
                    }
                } else { "" };
                print(&format!("{i:9}   {bs:>4} {:>12} {:>12} {x:>12} {y:>12}{kind}  {}\n",
                               c_format_g(lower[i], 6), c_format_g(upper[i], 6), names[i]));
            }
        }
        print(&format!("\nModel status: {}\n\nObjective value: {}\n", util_model_status_to_string(model_status), number(info.objective_function_value)));
        if mip_gap {
            print(&format!("Objective bound: {}\nMIP rel gap: {}%\n", number(info.mip_dual_bound), highs_gap_to_string(info.mip_gap)));
        }
    } else if style == kSolutionStyleGlpsolRaw || style == kSolutionStyleGlpsolPretty {
        if model.is_qp() {
            crate::io::highs_io::highs_log_user(&options.log_options, HighsLogType::kError, "Cannot write QP solution in Glpsol format\n");
            return;
        }
        todo!("writeGlpsolSolution")
    } else {
        let sparse = style == kSolutionStyleSparse;
        let partial = style == kSolutionStylePartial;
        debug_assert!(style == kSolutionStyleRaw || sparse || partial);
        print(&format!("Model status\n{}\n", util_model_status_to_string(model_status)));
        for (primal, valid, status) in [(true, solution.value_valid, info.primal_solution_status),
                                       (false, solution.dual_valid, info.dual_solution_status)] {
            print(if primal { "\n# Primal solution values\n" } else { "\n# Dual solution values\n" });
            if !valid || status == kSolutionStatusNone {
                print("None\n");
                continue;
            }
            print(if status == kSolutionStatusFeasible { "Feasible\n" } else { "Infeasible\n" });
            if primal {
                let mut obj = lp.objective_c_double_value(&solution.col_value);
                obj += model.hessian_.objective_c_double_value(&solution.col_value);
                print(&format!("Objective {}\n", number(obj.to_f64())));
                if mip_gap {
                    print(&format!("Objective_bound {}\nMIP_rel_gap {}\n", number(info.mip_dual_bound), number(info.mip_gap)));
                }
            }
            for (title, names, _, _, x, y, _) in parts {
                let values = if primal { x } else { y };
                let compact = primal && (sparse || partial);
                if compact {
                    let count = values[..names.len()].iter().filter(|&&v| v != 0.0).count() as HighsInt;
                    print(&format!("# Columns {} {}\n", -count, if sparse { kHighsSparseString } else { kHighsPartialString }));
                } else {
                    print(&format!("# {title} {}\n", names.len()));
                }
                for (i, name) in names.iter().enumerate() {
                    if compact && values[i] == 0.0 { continue; }
                    let index = if compact { format!(" {i}") } else { String::new() };
                    print(&format!("{name} {}{index}\n", number(values[i])));
                }
                if compact { return; }
            }
        }
    }
}

pub fn util_basis_status_to_string(basis_status: HighsBasisStatus) -> StatusString {
    let (full, s2) = match basis_status {
        HighsBasisStatus::kLower => ("At lower/fixed bound", "LO"),
        HighsBasisStatus::kBasic => ("Basic", "BS"),
        HighsBasisStatus::kUpper => ("At upper bound", "UP"),
        HighsBasisStatus::kZero => ("Free at zero", "ZE"),
        HighsBasisStatus::kNonbasic => ("Nonbasic", "NB"),
    };
    StatusString { full_: full.to_string(), s2_: s2.to_string() }
}

/// `findModelObjectiveName(lp, hessian)`
pub fn find_model_objective_name(
    lp: &crate::lp_data::highs_lp::HighsLp,
    hessian: Option<&crate::model::highs_hessian::HighsHessian>,
) -> String {
    // Return any non-trivial current objective name
    if !lp.objective_name_.is_empty() {
        return lp.objective_name_.clone();
    }
    let mut objective_name;
    // Determine whether there is a nonzero cost vector
    let mut has_objective = false;
    for i_col in 0..lp.num_col_ as usize {
        if lp.col_cost_[i_col] != 0.0 {
            has_objective = true;
            break;
        }
    }
    if !has_objective {
        if let Some(hessian) = hessian {
            // Zero cost vector, so only chance of an objective comes from any Hessian
            has_objective = hessian.dim_ != 0;
        }
    }
    let mut pass: crate::util::highs_int::HighsInt = 0;
    loop {
        objective_name = if has_objective { "Obj".to_string() } else { "NoObj".to_string() };
        // If there are no row names, then the objective name is certainly OK
        if lp.row_names_.is_empty() {
            break;
        }
        if pass != 0 {
            objective_name += &pass.to_string();
        }
        // Ensure that the objective name doesn't clash with any row names
        let mut ok_objective_name = true;
        for i_row in 0..lp.num_row_ as usize {
            let mut trimmed_name = lp.row_names_[i_row].clone();
            crate::util::stringutil::trim(&mut trimmed_name, crate::util::stringutil::kDefaultNonChars);
            if objective_name == trimmed_name {
                ok_objective_name = false;
                break;
            }
        }
        if ok_objective_name {
            break;
        }
        pass += 1;
    }
    debug_assert!(!objective_name.is_empty());
    objective_name
}

/// `hasNamesWithSpaces(log_options, lp)`
pub fn has_names_with_spaces(
    log_options: &crate::io::highs_io::HighsLogOptions,
    lp: &crate::lp_data::highs_lp::HighsLp,
) -> bool {
    if has_names_with_spaces_in(log_options, true, &lp.col_names_) {
        return true;
    }
    has_names_with_spaces_in(log_options, false, &lp.row_names_)
}

/// `hasNamesWithSpaces(log_options, col, names)`
pub fn has_names_with_spaces_in(
    log_options: &crate::io::highs_io::HighsLogOptions,
    col: bool,
    names: &[String],
) -> bool {
    let num_names_with_spaces = names.iter().filter(|n| n.contains(' ')).count();
    if num_names_with_spaces != 0 {
        crate::io::highs_io::highs_log_dev(
            log_options,
            crate::lp_data::h_const::HighsLogType::kInfo,
            &format!(
                "There are {} {} names with spaces\n",
                num_names_with_spaces,
                if col { "column" } else { "row" }
            ),
        );
    }
    num_names_with_spaces > 0
}

pub fn util_model_status_to_string(model_status: crate::lp_data::h_const::HighsModelStatus) -> String {
    use crate::lp_data::h_const::HighsModelStatus;
    #[allow(unreachable_patterns)]
    let s = match model_status {
        HighsModelStatus::kNotset => "Not Set",
        HighsModelStatus::kLoadError => "Load error",
        HighsModelStatus::kModelError => "Model error",
        HighsModelStatus::kPresolveError => "Presolve error",
        HighsModelStatus::kSolveError => "Solve error",
        HighsModelStatus::kPostsolveError => "Postsolve error",
        HighsModelStatus::kModelEmpty => "Empty",
        HighsModelStatus::kMemoryLimit => "Memory limit reached",
        HighsModelStatus::kOptimal => "Optimal",
        HighsModelStatus::kInfeasible => "Infeasible",
        HighsModelStatus::kUnboundedOrInfeasible => "Primal infeasible or unbounded",
        HighsModelStatus::kUnbounded => "Unbounded",
        HighsModelStatus::kObjectiveBound => "Bound on objective reached",
        HighsModelStatus::kObjectiveTarget => "Target for objective reached",
        HighsModelStatus::kTimeLimit => "Time limit reached",
        HighsModelStatus::kIterationLimit => "Iteration limit reached",
        HighsModelStatus::kSolutionLimit => "Solution limit reached",
        HighsModelStatus::kInterrupt => "Interrupted by user",
        HighsModelStatus::kHighsInterrupt => "Interrupted by HiGHS",
        HighsModelStatus::kUnknown => "Unknown",
        _ => {
            debug_assert!(1 == 0);
            "Unrecognised HiGHS model status"
        }
    };
    s.to_string()
}

// normaliseNames and its helpers, ported by factor (for Highs::writeBasis)
use crate::util::highs_int::HighsInt;

const kLegalLpFileColRowNameFirstChar: &str =
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.!\"#$%&(),.;?@_\u{2018}\u{2019}{}~";
const kLegalLpFileColRowNameChar: &str = kLegalLpFileColRowNameFirstChar;

/// `replaceSpacesByUnderscores`
pub fn replace_spaces_by_underscores(name: &mut String) -> bool {
    let found_space = name.contains(' ');
    if found_space {
        *name = name.replace(' ', "_");
    }
    found_space
}

/// The C++ `find_first_not_of` on a `std::string` of bytes: the UTF-8 bytes
/// of the legal characters form the set
fn has_byte_not_in(s: &[u8], legal: &str) -> bool {
    s.iter().any(|b| !legal.as_bytes().contains(b))
}

/// `hasIllegalNameForLpFile`
pub fn has_illegal_name_for_lp_file(names: &[String]) -> bool {
    for name in names {
        let bytes = name.as_bytes();
        if has_byte_not_in(bytes, kLegalLpFileColRowNameChar) {
            return true;
        }
        // name.substr(0, 1): the first byte
        if has_byte_not_in(&bytes[..bytes.len().min(1)], kLegalLpFileColRowNameFirstChar) {
            return true;
        }
    }
    false
}

/// `maxNameLength(names)`
pub fn max_name_length(names: &[String]) -> HighsInt {
    let mut max_name_length: HighsInt = 0;
    for name in names {
        max_name_length = max_name_length.max(name.len() as HighsInt);
    }
    max_name_length
}

/// `normaliseNames(log_options, lp, type)`; the C++ default type is kMps
pub fn normalise_names(
    log_options: &crate::io::highs_io::HighsLogOptions,
    lp: &mut crate::lp_data::highs_lp::HighsLp,
    type_: crate::io::highs_io::HighsFileType,
) -> crate::lp_data::highs_status::HighsStatus {
    use crate::lp_data::highs_status::HighsStatus;
    let call_status = normalise_names_for(
        log_options,
        true,
        lp.num_col_,
        &mut lp.col_name_prefix_,
        &mut lp.col_name_suffix_,
        &mut lp.col_names_,
        &mut lp.col_hash_,
        type_,
    );
    debug_assert!(call_status != HighsStatus::kError);
    let return_status = call_status;
    let call_status = normalise_names_for(
        log_options,
        false,
        lp.num_row_,
        &mut lp.row_name_prefix_,
        &mut lp.row_name_suffix_,
        &mut lp.row_names_,
        &mut lp.row_hash_,
        type_,
    );
    debug_assert!(call_status != HighsStatus::kError);
    if call_status != HighsStatus::kOk {
        return call_status;
    }
    return_status
}

/// `normaliseNames(log_options, column, num_name_required, ...)`
#[allow(clippy::too_many_arguments)]
pub fn normalise_names_for(
    log_options: &crate::io::highs_io::HighsLogOptions,
    column: bool,
    num_name_required: HighsInt,
    name_prefix: &mut String,
    name_suffix: &mut HighsInt,
    names: &mut Vec<String>,
    name_hash: &mut crate::lp_data::h_struct::HighsNameHash,
    type_: crate::io::highs_io::HighsFileType,
) -> crate::lp_data::highs_status::HighsStatus {
    use crate::io::highs_io::{highs_log_user, HighsFileType};
    use crate::lp_data::h_const::*;
    use crate::lp_data::highs_status::HighsStatus;
    if num_name_required <= 0 {
        return HighsStatus::kOk;
    }
    let max_name_length = max_name_length(names);
    let mut invalid_names = max_name_length == 0;
    names.resize(num_name_required as usize, String::new());
    let mut num_blank: HighsInt = 0;
    let mut num_names_with_spaces: HighsInt = 0;
    let from_name_suffix = *name_suffix;
    if !invalid_names {
        invalid_names = type_ == HighsFileType::kLp && has_illegal_name_for_lp_file(names);
        if !invalid_names {
            for name in names.iter_mut() {
                if name.is_empty() {
                    // Name is blank, so create one
                    num_blank += 1;
                    *name_prefix =
                        if column { kHighsUniqueColNamePrefix } else { kHighsUniquerowNamePrefix }.to_string();
                    *name = format!("{}{}", name_prefix, *name_suffix);
                    *name_suffix += 1;
                } else if type_ == HighsFileType::kMps {
                    // For MPS files, replace spaces in names by an underscore
                    if replace_spaces_by_underscores(name) {
                        num_names_with_spaces += 1;
                    }
                }
            }
        }
    }
    // Possibly check for duplicates
    invalid_names = invalid_names || name_hash.has_duplicate(names);
    name_hash.name2index.clear();
    if !invalid_names {
        if num_blank != 0 || num_names_with_spaces != 0 {
            if num_blank != 0 {
                highs_log_user(
                    log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "Replaced {} blank {:<6} name{} by one{} with prefix \"{}\", beginning with suffix {}\n",
                        num_blank,
                        if column { "column" } else { "row" },
                        if num_blank == 1 { "" } else { "s" },
                        if num_blank == 1 { "" } else { "s" },
                        name_prefix,
                        from_name_suffix
                    ),
                );
            }
            if num_names_with_spaces != 0 {
                highs_log_user(
                    log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "Replaced spaces in {} {:<6} name{} by underscores\n",
                        num_names_with_spaces,
                        if column { "column" } else { "row" },
                        if num_names_with_spaces == 1 { "" } else { "s" }
                    ),
                );
            }
            return HighsStatus::kWarning;
        }
        return HighsStatus::kOk;
    }
    // Names are not valid, so create them using minimal prefix, and
    // suffix starting from zero
    *name_prefix = if column { kHighsMinimalColNamePrefix } else { kHighsMinimalrowNamePrefix }.to_string();
    *name_suffix = 0;
    debug_assert!(names.len() == num_name_required as usize);
    highs_log_user(
        log_options,
        HighsLogType::kWarning,
        &format!(
            "{} names are not present, or contain {}duplicates: using names with prefix \"{}\", beginning with suffix {}\n",
            if column { "Column" } else { "Row   " },
            if type_ == HighsFileType::kLp { "invalid characters or " } else { "" },
            name_prefix,
            *name_suffix
        ),
    );
    for name in names.iter_mut() {
        *name = format!("{}{}", name_prefix, *name_suffix);
        *name_suffix += 1;
    }
    HighsStatus::kWarning
}

/// `utilPresolveRuleTypeToString`. Signature added by presolve
/// (HPresolveAnalysis); api ports the body.
pub fn util_presolve_rule_type_to_string(rule_type: crate::util::highs_int::HighsInt) -> String {
    use crate::lp_data::h_const::*;
    if rule_type == kPresolveRuleEmptyRow {
        return "Empty row".to_string();
    } else if rule_type == kPresolveRuleSingletonRow {
        return "Singleton row".to_string();
    } else if rule_type == kPresolveRuleRedundantRow {
        return "Redundant row".to_string();
    } else if rule_type == kPresolveRuleEmptyCol {
        return "Empty column".to_string();
    } else if rule_type == kPresolveRuleFixedCol {
        return "Fixed column".to_string();
    } else if rule_type == kPresolveRuleDominatedCol {
        return "Dominated column".to_string();
    } else if rule_type == kPresolveRuleForcingRow {
        return "Forcing row".to_string();
    } else if rule_type == kPresolveRuleForcingCol {
        return "Forcing column".to_string();
    } else if rule_type == kPresolveRuleFreeColSubstitution {
        return "Free column substitution".to_string();
    } else if rule_type == kPresolveRuleDoubletonEquation {
        return "Doubleton equation".to_string();
    } else if rule_type == kPresolveRuleDependentEquations {
        return "Dependent equations".to_string();
    } else if rule_type == kPresolveRuleDependentFreeCols {
        return "Dependent free columns".to_string();
    } else if rule_type == kPresolveRuleAggregator {
        return "Aggregator".to_string();
    } else if rule_type == kPresolveRuleParallelRowsAndCols {
        return "Parallel rows and columns".to_string();
    } else if rule_type == kPresolveRuleSparsify {
        return "Sparsify".to_string();
    } else if rule_type == kPresolveRuleProbing {
        return "Probing".to_string();
    } else if rule_type == kPresolveRuleEnumeration {
        return "Enumeration".to_string();
    } else if rule_type == kPresolveRuleDualFixing {
        return "Dual fixing".to_string();
    } else if rule_type == kPresolveRuleZeroCostSingleton {
        return "Zero cost singleton".to_string();
    } else if rule_type == kPresolveRuleColStuffing {
        return "Column stuffing".to_string();
    } else if rule_type == kPresolveRuleDualFixProbing {
        return "Dual-fixing probing".to_string();
    } else if rule_type == kPresolveRuleInitialSweep {
        return "Initial sweep".to_string();
    } else if rule_type == kPresolveRuleFourierMotzkin {
        return "Fourier-Motzkin".to_string();
    } else if rule_type == kPresolveRuleWeaklyDominatedCol {
        return "Weakly dominated column".to_string();
    }
    debug_assert!(1 == 0);
    "????".to_string()
}

/// Signature added by simplex (solveLpSimplex); api ports the body.
pub fn highs_status_from_highs_model_status(
    model_status: crate::lp_data::h_const::HighsModelStatus,
) -> crate::lp_data::highs_status::HighsStatus {
    use crate::lp_data::h_const::HighsModelStatus::*;
    use crate::lp_data::highs_status::HighsStatus;
    #[allow(unreachable_patterns)]
    match model_status {
        kNotset | kLoadError | kModelError | kPresolveError | kSolveError | kPostsolveError | kMemoryLimit => {
            HighsStatus::kError
        }
        kModelEmpty | kOptimal | kInfeasible | kUnboundedOrInfeasible | kUnbounded | kObjectiveBound
        | kObjectiveTarget => HighsStatus::kOk,
        kTimeLimit | kIterationLimit | kSolutionLimit | kInterrupt | kHighsInterrupt | kUnknown => {
            HighsStatus::kWarning
        }
        _ => HighsStatus::kError,
    }
}

/// `statusToString(HighsBasisStatus, lower, upper)`.
pub fn status_to_string(status: HighsBasisStatus, lower: f64, upper: f64) -> String {
    use HighsBasisStatus::*;
    match status {
        kLower | kUpper if lower == upper => "FX",
        kLower => "LB",
        kBasic => "BS",
        kUpper => "UB",
        kZero => "FR",
        kNonbasic => "NB",
    }.into()
}

pub fn util_postsolve_status_to_string(postsolve_status: crate::lp_data::h_const::HighsPostsolveStatus) -> String {
    use crate::lp_data::h_const::HighsPostsolveStatus::*;
    match postsolve_status {
        kNotPresolved => "Not presolved",
        kNoPrimalSolutionError => "Primal solution error",
        kSolutionRecovered => "Solution recovered",
        kBasisError => "Basis error",
    }
    .to_string()
}
