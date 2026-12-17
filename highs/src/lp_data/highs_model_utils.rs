//! Port of `highs/lp_data/HighsModelUtils.cpp`, `highs/lp_data/HighsModelUtils.h`.

use crate::io::highs_io::{HighsOutput, c_format_g, highs_double_to_string, highs_fprintf_string, highs_gap_to_string};
use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::{HighsBasis, HighsSolution, StatusString};
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_options::HighsOptions;
use crate::model::highs_model::HighsModel;

#[cfg(test)]
mod glpsol_tests {
    use super::*;

    // Fork master: maximize 2x+y with x+y <= 3.5, 0.5 <= x <= 1 and y >= 0.
    fn output(mip: bool, style: HighsInt, location: HighsInt) -> String {
        use HighsBasisStatus::{kBasic, kUpper};
        let mut model = HighsModel::default();
        let lp = &mut model.lp_;
        lp.model_name_ = if mip { "glpmip" } else { "glp" }.into();
        lp.objective_name_ = "profit".into();
        lp.cost_row_location_ = 1;
        lp.sense_ = ObjSense::kMaximize;
        lp.num_row_ = 2;
        lp.num_col_ = 2;
        lp.row_names_ = vec!["capacity_limit".into(), "minimum".into()];
        lp.col_names_ = vec!["x".into(), "y".into()];
        lp.col_cost_ = vec![2., 1.];
        lp.col_lower_ = vec![0., 0.];
        lp.col_upper_ = vec![1., kHighsInf];
        lp.row_lower_ = vec![-kHighsInf, 0.5];
        lp.row_upper_ = vec![3.5, kHighsInf];
        lp.a_matrix_.num_col_ = 2;
        lp.a_matrix_.num_row_ = 2;
        lp.a_matrix_.start_ = vec![0, 2, 3];
        lp.a_matrix_.index_ = vec![0, 1, 0];
        lp.a_matrix_.value_ = vec![1.; 3];
        if mip { lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kContinuous]; }
        let mut basis = HighsBasis::default();
        let mut solution = HighsSolution::default();
        let mut info = HighsInfo::default();
        info.valid = true;
        info.objective_function_value = 4.5;
        info.primal_solution_status = kSolutionStatusFeasible;
        solution.value_valid = true;
        solution.col_value = vec![1., 2.5];
        solution.row_value = vec![3.5, 1.];
        if !mip {
            info.dual_solution_status = kSolutionStatusFeasible;
            solution.dual_valid = true;
            solution.col_dual = vec![1., 0.];
            solution.row_dual = vec![1., 0.];
            basis.valid = true;
            basis.col_status = vec![kUpper, kBasic];
            basis.row_status = vec![kUpper, kBasic];
        }
        let mut options = HighsOptions::default();
        options.glpsol_cost_row_location = location;
        let mut bytes = vec![];
        write_solution_file(&mut HighsOutput::File(&mut bytes), &options, &model, &basis, &solution, &info,
                            HighsModelStatus::kOptimal, style);
        String::from_utf8(bytes).unwrap()
    }

    #[test]
    fn glpsol_lp() {
        assert_eq!(output(false, kSolutionStyleGlpsolRaw, 0), concat!(
            "c Problem:    glp\nc Rows:       3\nc Columns:    2\nc Non-zeros:  5\nc Status:     OPTIMAL\n",
            "c Objective:  profit = 4.5 (MAXimum)\nc\ns bas 3 2 f f 4.5\n",
            "i 1 u 3.5 1\ni 2 b 4.5 0\ni 3 b 1 0\nj 1 u 1 1\nj 2 b 2.5 0\ne o f\n"));
        let pretty = output(false, kSolutionStyleGlpsolPretty, 0);
        assert!(pretty.contains("     1 capacity_limit\n                    NU           3.5                         3.5             1 \n"));
        assert!(pretty.contains("KKT.DE: max.abs.err = 0.00e+00 on column 0\n"));
        assert!(pretty.ends_with("        High quality\n\nEnd of output\n"));
        let none = output(false, kSolutionStyleGlpsolRaw, -1);
        assert!(none.contains("c Non-zeros:  3\n"));
        assert!(none.contains("s bas 2 2 f f 4.5\ni 1 u 3.5 1\ni 2 b 1 0\nj 1"));
    }

    #[test]
    fn glpsol_mip() {
        let raw = output(true, kSolutionStyleGlpsolRaw, -2);
        assert!(raw.ends_with("s mip 3 2 o 4.5\ni 1 3.5\ni 2 1\ni 3 4.5\nj 1 1\nj 2 2.5\ne o f\n"));
        let pretty = output(true, kSolutionStyleGlpsolPretty, 0);
        assert!(pretty.contains("Columns:    2 (1 integer, 1 binary)\nNon-zeros:  5\nStatus:     INTEGER OPTIMAL\n"));
        assert!(pretty.contains("     1 x            *              1             0             1 \n"));
        assert!(pretty.contains("Integer feasibility conditions:\n\nKKT.PE:"));
        assert!(!pretty.contains("KKT.DE"));
    }
}

#[test]
fn primal_column_precision() {
    let mut model = HighsModel::default();
    model.lp_.num_col_ = 3;
    model.lp_.col_names_ = vec!["x".into(), "z".into(), "y".into()];
    model.lp_.col_cost_ = vec![0.; 3];
    let mut solution = HighsSolution::default();
    solution.value_valid = true;
    solution.col_value = vec![8e-6 / 3.2e8, -0., -1.0000000000000002];
    let mut info = HighsInfo::default();
    info.primal_solution_status = kSolutionStatusFeasible;
    for (style, expected) in [
        (kSolutionStyleSparse, "# Columns -2 sparse\nx 2.4999999999999998e-14 0\ny -1.0000000000000002 2\n"),
        (kSolutionStylePartial, "# Columns -2 partial\nx 2.4999999999999998e-14 0\ny -1.0000000000000002 2\n"),
        (kSolutionStyleRaw, "# Columns 3\nx 2.4999999999999998e-14\nz 0\ny -1.0000000000000002\n# Rows 0\n"),
    ] {
        let mut bytes = vec![];
        write_solution_file(&mut HighsOutput::File(&mut bytes), &HighsOptions::default(), &model,
                            &HighsBasis::default(), &solution, &info, HighsModelStatus::kOptimal, style);
        let text = String::from_utf8(bytes).unwrap();
        assert!(text.contains(expected), "{text}");
    }
}

pub fn write_primal_solution(
    mut print: impl FnMut(&str), lp: &crate::lp_data::highs_lp::HighsLp, primal: &[f64], sparse: bool, partial: bool,
) {
    debug_assert!(!(sparse && partial));
    let values = &primal[..lp.num_col_ as usize];
    let compact = sparse || partial;
    if compact {
        let count = values.iter().filter(|&&v| v != 0.0).count() as HighsInt;
        print(&format!("# Columns {} {}\n", -count, if sparse { kHighsSparseString } else { kHighsPartialString }));
    } else {
        print(&format!("# Columns {}\n", lp.num_col_));
    }
    for (i, &value) in values.iter().enumerate() {
        if compact && value == 0.0 { continue; }
        let name = if lp.col_names_.is_empty() { "NoName" } else { &lp.col_names_[i] };
        // Large row coefficients can amplify even tiny changes in column values.
        if compact {
            print(&format!("{name} {} {i}\n", c_format_g(value, 17)));
        } else if value == 0.0 {
            print(&format!("{name} 0\n"));
        } else {
            print(&format!("{name} {}\n", c_format_g(value, 17)));
        }
    }
}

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
        write_glpsol_solution(file, options, lp, basis, solution, model_status, info, style == kSolutionStyleGlpsolRaw);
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
                write_primal_solution(&mut print, lp, &solution.col_value, sparse, partial);
                if sparse || partial { return; }
            }
            for (title, names, _, _, x, y, _) in parts.into_iter().skip(usize::from(primal)) {
                let values = if primal { x } else { y };
                print(&format!("# {title} {}\n", names.len()));
                for (i, name) in names.iter().enumerate() {
                    print(&format!("{name} {}\n", number(values[i])));
                }
            }
        }
    }
}

fn glpsol_name(id: HighsInt, name: &str) -> String {
    if name.len() <= 12 {
        format!("{id:6} {name}{:width$} ", "", width = 12 - name.len())
    } else {
        format!("{id:6} {name}\n{:20}", "")
    }
}

fn write_glpsol_solution(
    file: &mut HighsOutput, options: &HighsOptions, lp: &crate::lp_data::highs_lp::HighsLp, basis: &HighsBasis,
    solution: &HighsSolution, model_status: HighsModelStatus, info: &HighsInfo, raw: bool,
) {
    use crate::io::highs_io::highs_log_user;
    use crate::lp_data::highs_solution::{HighsPrimalDualErrors, get_lp_kkt_failures};
    use HighsBasisStatus::*;
    use HighsModelStatus::*;
    let mut print = |s: &str| highs_fprintf_string(Some(file), &options.log_options, s);
    let number = |x| highs_double_to_string(x, kHighsSolutionValueToStringTolerance);
    let cost_nz = lp.col_cost_.iter().filter(|&&x| x != 0.).count() as HighsInt;
    let artificial = lp.objective_name_ == "R0000000";
    if artificial {
        highs_log_user(&options.log_options, HighsLogType::kWarning,
            "The cost row name of \"R0000000\" is assumed to be artificial and will not be reported in the Glpsol solution file\n");
    }
    let cost_row = match options.glpsol_cost_row_location {
        n if n <= kGlpsolCostRowLocationLast || n > lp.num_row_ => lp.num_row_ + 1,
        kGlpsolCostRowLocationNone => 0,
        kGlpsolCostRowLocationNoneIfEmpty if artificial && cost_nz == 0 => 0,
        kGlpsolCostRowLocationNoneIfEmpty if lp.cost_row_location_ >= 0 => lp.cost_row_location_ + 1,
        kGlpsolCostRowLocationNoneIfEmpty => {
            highs_log_user(&options.log_options, HighsLogType::kWarning,
                "The cost row for the Glpsol solution file is reported last since there is no indication of where it should be\n");
            lp.num_row_ + 1
        }
        n => n,
    };
    let rows = lp.num_row_ + HighsInt::from(cost_row > 0);
    let nz = lp.num_nz() + if cost_row > 0 { cost_nz } else { 0 };
    let mut integers = 0;
    let mut binaries = 0;
    if lp.integrality_.len() == lp.num_col_ as usize {
        for (i, &kind) in lp.integrality_.iter().enumerate() {
            if kind != HighsVarType::kContinuous {
                integers += 1;
                if lp.col_lower_[i] == 0. && lp.col_upper_[i] == 1. { binaries += 1; }
            }
        }
    }
    let mip = integers > 0;
    let prefix = if raw { "c " } else { "" };
    let counts = if !raw && mip { format!(" ({integers} integer, {binaries} binary)") } else { String::new() };
    let (status, code) = match model_status {
        kOptimal if mip => ("INTEGER OPTIMAL", 'o'),
        kOptimal => ("OPTIMAL", '?'),
        kInfeasible if mip => ("INTEGER EMPTY", 'n'),
        kInfeasible => ("INFEASIBLE (FINAL)", '?'),
        kUnbounded => ("UNBOUNDED", 'u'),
        _ if info.primal_solution_status == kSolutionStatusFeasible =>
            (if mip { "INTEGER NON-OPTIMAL" } else { "FEASIBLE" }, 'f'),
        _ => ("UNDEFINED", 'u'),
    };
    print(&format!("{prefix}Problem:    {}\n", lp.model_name_));
    print(&format!("{prefix}Rows:       {rows}\n"));
    print(&format!("{prefix}Columns:    {}{counts}\n", lp.num_col_));
    print(&format!("{prefix}Non-zeros:  {nz}\n"));
    print(&format!("{prefix}Status:     {status}\n"));
    if !info.valid { return; }
    let objective = if cost_nz > 0 { info.objective_function_value } else { 0. };
    let label = if cost_nz > 0 && !lp.objective_name_.is_empty() { format!("{} = ", lp.objective_name_) } else { String::new() };
    let sense = if lp.sense_ == ObjSense::kMinimize { "MINimum" } else { "MAXimum" };
    print(&format!("{prefix}Objective:  {label}{} ({sense})\n", c_format_g(objective, 10)));
    if raw {
        print("c\n");
        let flag = |s| match s {
            kSolutionStatusNone => 'u', kSolutionStatusInfeasible => 'i', kSolutionStatusFeasible => 'f', _ => '?',
        };
        let kind = if mip { "mip" } else { "bas" };
        let flags = if mip { code.to_string() } else { format!("{} {}", flag(info.primal_solution_status), flag(info.dual_solution_status)) };
        print(&format!("s {kind} {rows} {} {flags} {}\n", lp.num_col_, number(objective)));
    } else {
        print("\n");
    }
    if !solution.value_valid { return; }
    for (tag, title, count, names, lower, upper, primal, dual, statuses) in [
        ('i', "  Row name   ", rows, &lp.row_names_, &lp.row_lower_, &lp.row_upper_, &solution.row_value, &solution.row_dual, &basis.row_status),
        ('j', "Column name  ", lp.num_col_, &lp.col_names_, &lp.col_lower_, &lp.col_upper_, &solution.col_value, &solution.col_dual, &basis.col_status),
    ] {
        if !raw {
            let st = if basis.valid { "St" } else { "  " };
            let line = if basis.valid { "--" } else { "  " };
            let marginal = if solution.dual_valid { "    Marginal" } else { "" };
            let dash = if solution.dual_valid { " -------------" } else { "" };
            print(&format!("   No. {title}{st}   Activity     Lower bound   Upper bound{marginal}\n"));
            print(&format!("------ ------------ {line} ------------- ------------- -------------{dash}\n"));
        }
        for id in 1..=count {
            if tag == 'i' && id == cost_row {
                let value = info.objective_function_value;
                if raw {
                    let x = highs_double_to_string(value, kGlpsolSolutionValueToStringTolerance);
                    print(&format!("i {id} {}{x}{}\n", if mip { "" } else { "b " }, if mip { "" } else { " 0" }));
                } else {
                    print(&format!("{}{} {:>13} {:28}\n", glpsol_name(id, &lp.objective_name_),
                        if mip { "  " } else { "B " }, c_format_g(value, 6), ""));
                }
                continue;
            }
            let i = (id - 1 - HighsInt::from(tag == 'i' && cost_row > 0 && id > cost_row)) as usize;
            let (lo, hi, x) = (lower[i], upper[i], primal[i]);
            if raw && mip {
                print(&format!("{tag} {id} {}\n", number(x)));
                continue;
            }
            let (st, short) = if basis.valid {
                match statuses[i] {
                    kBasic => ("B ", "b"),
                    kLower | kUpper if lo == hi => ("NS", "s"),
                    kLower => ("NL", "l"), kUpper => ("NU", "u"), kZero => ("NF", "f"), kNonbasic => ("??", "?"),
                }
            } else if tag == 'j' && mip && lp.integrality_[i] != HighsVarType::kContinuous {
                ("* ", "")
            } else { ("  ", "") };
            if raw {
                let y = if solution.dual_valid { number(dual[i]) } else { String::new() };
                print(&format!("{tag} {id} {short} {} {y}\n", number(x)));
            } else {
                let activity = c_format_g(if x.abs() <= 1e-9 { 0. } else { x }, 6);
                let lb = if lo > -kHighsInf { c_format_g(lo, 6) } else { String::new() };
                let ub = if lo == hi { "=".into() } else if hi < kHighsInf { c_format_g(hi, 6) } else { String::new() };
                let mut line = format!("{}{st} {activity:>13} {lb:>13} {ub:>13} ", glpsol_name(id, &names[i]));
                if solution.dual_valid && basis.valid && statuses[i] != kBasic {
                    if dual[i].abs() <= 1e-9 { line += "        < eps"; }
                    else { line += &format!("{:>13} ", c_format_g(dual[i], 6)); }
                }
                print(&(line + "\n"));
            }
        }
        if !raw { print("\n"); }
    }
    if raw {
        print("e o f\n");
        return;
    }
    let mut errors = HighsPrimalDualErrors::default();
    get_lp_kkt_failures(options, lp, solution, basis, &mut HighsInfo::default(), Some(&mut errors), true);
    print(if mip { "Integer feasibility conditions:\n\n" } else { "Karush-Kuhn-Tucker optimality conditions:\n\n" });
    for (key, error, failure) in [
        ("PE", errors.glpsol_max_primal_residual, "PRIMAL SOLUTION IS WRONG"),
        ("PB", errors.glpsol_max_primal_infeasibility, "PRIMAL SOLUTION IS INFEASIBLE"),
        ("DE", errors.glpsol_max_dual_residual, "DUAL SOLUTION IS WRONG"),
        ("DB", errors.glpsol_max_dual_infeasibility, "DUAL SOLUTION IS INFEASIBLE"),
    ] {
        if key == "DE" && !solution.dual_valid { break; }
        for (label, value, index) in [
            (format!("KKT.{key}: max.abs.err"), error.absolute_value, error.absolute_index),
            ("        max.rel.err".into(), error.relative_value, error.relative_index),
        ] {
            let id = if value == 0. || (key == "PE" && error.absolute_value == 0.) { 0 } else { index + 1 };
            let (kind, id) = match key {
                "PE" => ("row", id), "DE" => ("column", id),
                _ if id > lp.num_col_ => ("row", id - lp.num_col_),
                _ if id > 0 => ("column", id), _ => ("row", 0),
            };
            print(&format!("{label} = {} on {kind} {id}\n", crate::ipm::ipx::control::sci2(value)));
        }
        let quality = if error.relative_value <= 1e-9 { "High quality" }
            else if error.relative_value <= 1e-6 { "Medium quality" }
            else if error.relative_value <= 1e-3 { "Low quality" } else { failure };
        print(&format!("        {quality}\n\n"));
    }
    print("End of output\n");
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
    if rule_type == kPresolveRuleEmptyRow as crate::util::highs_int::HighsInt {
        return "Empty row".to_string();
    } else if rule_type == kPresolveRuleSingletonRow as crate::util::highs_int::HighsInt {
        return "Singleton row".to_string();
    } else if rule_type == kPresolveRuleRedundantRow as crate::util::highs_int::HighsInt {
        return "Redundant row".to_string();
    } else if rule_type == kPresolveRuleEmptyCol as crate::util::highs_int::HighsInt {
        return "Empty column".to_string();
    } else if rule_type == kPresolveRuleFixedCol as crate::util::highs_int::HighsInt {
        return "Fixed column".to_string();
    } else if rule_type == kPresolveRuleDominatedCol as crate::util::highs_int::HighsInt {
        return "Dominated column".to_string();
    } else if rule_type == kPresolveRuleForcingRow as crate::util::highs_int::HighsInt {
        return "Forcing row".to_string();
    } else if rule_type == kPresolveRuleForcingCol as crate::util::highs_int::HighsInt {
        return "Forcing column".to_string();
    } else if rule_type == kPresolveRuleFreeColSubstitution as crate::util::highs_int::HighsInt {
        return "Free column substitution".to_string();
    } else if rule_type == kPresolveRuleDoubletonEquation as crate::util::highs_int::HighsInt {
        return "Doubleton equation".to_string();
    } else if rule_type == kPresolveRuleDependentEquations as crate::util::highs_int::HighsInt {
        return "Dependent equations".to_string();
    } else if rule_type == kPresolveRuleDependentFreeCols as crate::util::highs_int::HighsInt {
        return "Dependent free columns".to_string();
    } else if rule_type == kPresolveRuleAggregator as crate::util::highs_int::HighsInt {
        return "Aggregator".to_string();
    } else if rule_type == kPresolveRuleParallelRowsAndCols as crate::util::highs_int::HighsInt {
        return "Parallel rows and columns".to_string();
    } else if rule_type == kPresolveRuleSparsify as crate::util::highs_int::HighsInt {
        return "Sparsify".to_string();
    } else if rule_type == kPresolveRuleProbing as crate::util::highs_int::HighsInt {
        return "Probing".to_string();
    } else if rule_type == kPresolveRuleEnumeration as crate::util::highs_int::HighsInt {
        return "Enumeration".to_string();
    } else if rule_type == kPresolveRuleDualFixing as crate::util::highs_int::HighsInt {
        return "Dual fixing".to_string();
    } else if rule_type == kPresolveRuleZeroCostSingleton as crate::util::highs_int::HighsInt {
        return "Zero cost singleton".to_string();
    } else if rule_type == kPresolveRuleColStuffing as crate::util::highs_int::HighsInt {
        return "Column stuffing".to_string();
    } else if rule_type == kPresolveRuleDualFixProbing as crate::util::highs_int::HighsInt {
        return "Dual-fixing probing".to_string();
    } else if rule_type == kPresolveRuleInitialSweep as crate::util::highs_int::HighsInt {
        return "Initial sweep".to_string();
    } else if rule_type == kPresolveRuleFourierMotzkin as crate::util::highs_int::HighsInt {
        return "Fourier-Motzkin".to_string();
    } else if rule_type == kPresolveRuleWeaklyDominatedCol as crate::util::highs_int::HighsInt {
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
