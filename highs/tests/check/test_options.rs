//! Port of `check/TestOptions.cpp`.

use highs::highs_api::highs::Highs;
use highs::io::load_options::*;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_options::*;
use highs::lp_data::highs_status::HighsStatus;
use highs::simplex::simplex_const::*;
use highs::util::highs_int::HighsInt;

use crate::check_file;

const dev_run: bool = false;

#[test]
fn definitions_md() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", dev_run);
    // Use this name so that it can be copied to docs and provides code coverage
    let definitions_file = "definitions.md";
    assert!(h.write_options(definitions_file, false) == HighsStatus::kOk);
    let _ = std::fs::remove_file(definitions_file);
}

#[test]
fn external_options() {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", dev_run);
    let num_options = highs.get_num_options();
    let mut option = String::new();
    let mut type_ = HighsOptionType::kBool;
    let (mut current_bool_value, mut default_bool_value) = (false, false);
    let (mut min_int_value, mut max_int_value, mut current_int_value, mut default_int_value): (HighsInt, HighsInt, HighsInt, HighsInt) = (0, 0, 0, 0);
    let (mut min_double_value, mut max_double_value, mut current_double_value, mut default_double_value) = (0.0, 0.0, 0.0, 0.0);
    let (mut current_string_value, mut default_string_value) = (String::new(), String::new());
    for index in 0..num_options {
        assert!(highs.get_option_name(index, &mut option) == HighsStatus::kOk);
        assert!(highs.get_option_type(&option, &mut type_) == HighsStatus::kOk);
        if type_ == HighsOptionType::kBool {
            assert!(highs.get_bool_option_values(&option, Some(&mut current_bool_value), Some(&mut default_bool_value)) == HighsStatus::kOk);
        } else if type_ == HighsOptionType::kInt {
            assert!(
                highs.get_int_option_values(
                    &option,
                    Some(&mut current_int_value),
                    Some(&mut min_int_value),
                    Some(&mut max_int_value),
                    Some(&mut default_int_value)
                ) == HighsStatus::kOk
            );
        } else if type_ == HighsOptionType::kDouble {
            assert!(
                highs.get_double_option_values(
                    &option,
                    Some(&mut current_double_value),
                    Some(&mut min_double_value),
                    Some(&mut max_double_value),
                    Some(&mut default_double_value)
                ) == HighsStatus::kOk
            );
            assert!(highs.get_double_option_values(&option, Some(&mut current_double_value), None, None, None) == HighsStatus::kOk);
        } else {
            assert!(highs.get_string_option_values(&option, Some(&mut current_string_value), Some(&mut default_string_value)) == HighsStatus::kOk);
        }
    }
    let mut num_string_option: HighsInt = 0;
    for index in 0..num_options {
        highs.get_option_name(index, &mut option);
        highs.get_option_type(&option, &mut type_);
        highs.get_string_option_values(&option, Some(&mut current_string_value), None);
        if type_ != HighsOptionType::kString {
            continue;
        }
        num_string_option += 1;
    }
}

#[test]
fn internal_options() {
    let test_name = "internal-options";
    let model_file = format!("{test_name}.mps");
    let mut options = HighsOptions::new();
    if !dev_run {
        options.output_flag = false;
    }
    // The C++ copies log_options before setting output_flag, but its copy holds a
    // pointer to output_flag, so it sees the change; here the copy is taken after
    options.set_log_options();
    let report_log_options = options.log_options.clone();
    let mut return_status = check_options(&report_log_options, &options);
    assert!(return_status == OptionStatus::kOk);

    let filename = check_file("sample_options_file");

    let success = load_options_from_file(&report_log_options, &mut options, &filename) == HighsLoadOptionsStatus::kOk;
    assert!(success);
    assert!(options.presolve == kHighsOnString);
    assert!(options.small_matrix_value == 0.001);
    assert!(options.mps_parser_type_free);

    return_status = check_options(&report_log_options, &options);
    assert!(return_status == OptionStatus::kOk);

    // Check setting boolean options
    let setting_string = String::from("fixed");
    return_status = set_local_option_value(&report_log_options, "mps_parser_type_free", &mut options, &setting_string);
    assert!(return_status == OptionStatus::kIllegalValue);

    let lo = options.log_options.clone();
    return_status = set_local_option_value(&lo, "mps_parser_type_free", &mut options, "fixed");
    assert!(return_status == OptionStatus::kIllegalValue);

    return_status = set_local_option_value(&lo, "mps_parser_type_free", &mut options, "False");
    assert!(return_status == OptionStatus::kOk);

    return_status = set_local_option_value(&lo, "mps_parser_type_free", &mut options, "F");
    assert!(return_status == OptionStatus::kOk);

    let mps_parser_type_free = false;
    return_status = set_local_option_value(&report_log_options, "mps_parser_type_free", &mut options, mps_parser_type_free);
    assert!(return_status == OptionStatus::kOk);

    return_status = set_local_option_value(&report_log_options, "mps_parser_type", &mut options, true);
    assert!(return_status == OptionStatus::kUnknownOption);

    // Check setting HighsInt options
    return_status = set_local_option_value(&lo, "allowed_matrix_scale_factor", &mut options, -1 as HighsInt);
    assert!(return_status == OptionStatus::kIllegalValue);

    return_status = set_local_option_value(&lo, "allowed_matrix_scale_factor", &mut options, kMaxAllowedMatrixPow2Scale + 5);
    assert!(return_status == OptionStatus::kIllegalValue);

    let allowed_matrix_scale_factor_string = String::from("1e-7");
    return_status = set_local_option_value(&report_log_options, "allowed_matrix_scale_factor", &mut options, &allowed_matrix_scale_factor_string);
    assert!(return_status == OptionStatus::kIllegalValue);

    return_status = set_local_option_value(&report_log_options, "allowed_matrix_scale_factor", &mut options, "3.14159");
    assert!(return_status == OptionStatus::kIllegalValue);

    let allowed_matrix_scale_factor_double = 1e-7;
    return_status = set_local_option_value(&report_log_options, "allowed_matrix_scale_factor", &mut options, allowed_matrix_scale_factor_double);
    assert!(return_status == OptionStatus::kIllegalValue);

    let allowed_matrix_scale_factor: HighsInt = 12;
    return_status = set_local_option_value(&report_log_options, "allowed_matrix_scale_factor", &mut options, allowed_matrix_scale_factor);
    assert!(return_status == OptionStatus::kOk);

    // Check setting double options
    return_status = set_local_option_value(&report_log_options, "large_matrix_value", &mut options, -1 as HighsInt);
    assert!(return_status == OptionStatus::kIllegalValue);

    return_status = set_local_option_value(&report_log_options, "large_matrix_value", &mut options, "1");
    assert!(return_status == OptionStatus::kOk);

    return_status = set_local_option_value(&report_log_options, "small_matrix_value", &mut options, -1 as HighsInt);
    assert!(return_status == OptionStatus::kIllegalValue);

    return_status = set_local_option_value(&report_log_options, "small_matrix_value", &mut options, "1e-6");
    assert!(return_status == OptionStatus::kOk);

    let small_matrix_value = 1e-7;
    return_status = set_local_option_value(&report_log_options, "small_matrix_value", &mut options, small_matrix_value);
    assert!(return_status == OptionStatus::kOk);

    // Check setting string options
    return_status = set_local_option_value(&report_log_options, kPresolveString, &mut options, "ml.mps");
    assert!(return_status == OptionStatus::kIllegalValue);

    return_status = set_local_option_value(&report_log_options, kPresolveString, &mut options, &model_file);
    assert!(return_status == OptionStatus::kIllegalValue);

    return_status = set_local_option_value(&report_log_options, kPresolveString, &mut options, "off");
    assert!(return_status == OptionStatus::kOk);

    let presolve = String::from("choose");
    return_status = set_local_option_value(&report_log_options, kPresolveString, &mut options, &presolve);
    assert!(return_status == OptionStatus::kOk);

    return_status = set_local_option_value(&report_log_options, kModelFileString, &mut options, &model_file);
    assert!(return_status == OptionStatus::kUnknownOption);

    let mut get_mps_parser_type_free = true;
    return_status = get_local_option_values_bool(&report_log_options, "mps_parser_type_free", &options, Some(&mut get_mps_parser_type_free), None);
    assert!(return_status == OptionStatus::kOk);
    assert!(!get_mps_parser_type_free);

    let mut get_allowed_matrix_scale_factor: HighsInt = 0;
    return_status = get_local_option_values_int(
        &report_log_options,
        "allowed_matrix_scale_factor",
        &options,
        Some(&mut get_allowed_matrix_scale_factor),
        None,
        None,
        None,
    );
    assert!(return_status == OptionStatus::kOk);
    assert!(get_allowed_matrix_scale_factor == allowed_matrix_scale_factor);

    let mut get_small_matrix_value = 0.0;
    return_status =
        get_local_option_values_double(&report_log_options, "small_matrix_value", &options, Some(&mut get_small_matrix_value), None, None, None);
    assert!(return_status == OptionStatus::kOk);
    assert!(get_small_matrix_value == small_matrix_value);

    return_status = check_options(&report_log_options, &options);
    assert!(return_status == OptionStatus::kOk);
    let _ = std::fs::remove_file(&model_file);
}

#[test]
fn highs_options() {
    let test_name = "highs-options";
    let options_file = format!("{test_name}.set");
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", dev_run);

    let mut return_status = highs.write_options(&options_file, false);
    assert!(return_status == HighsStatus::kOk);
    // As in C++, user options are written and advanced ones are not.
    let written = std::fs::read_to_string(&options_file).unwrap();
    assert!(written.lines().any(|line| line == "presolve = choose"));
    assert!(written.lines().any(|line| line == "mip_rel_gap = 0.0001"));
    assert!(!written.contains("log_dev_level"));

    // Check mixed-string value
    //
    // For bool, values from a precise set can be expected
    return_status = highs.set_option_value("mps_parser_type_free", "10true");
    assert!(return_status == HighsStatus::kError);

    // For int, the number of digits scanned in the (trimmed) string to get an
    // integer must match the number of characters in the (trimmed) string
    let set_int_option_value: HighsInt = 10;
    let mut get_int_option_value: HighsInt = 0;
    return_status = highs.set_option_value("simplex_iteration_limit", " 10");
    assert!(return_status == HighsStatus::kOk);
    highs.get_option_value("simplex_iteration_limit", &mut get_int_option_value);
    assert!(get_int_option_value == set_int_option_value);

    return_status = highs.set_option_value("simplex_iteration_limit", "10 ");
    assert!(return_status == HighsStatus::kOk);
    highs.get_option_value("simplex_iteration_limit", &mut get_int_option_value);
    assert!(get_int_option_value == set_int_option_value);

    for bad in ["1 0", "10.", "10hi", "10.2hi"] {
        return_status = highs.set_option_value("simplex_iteration_limit", bad);
        assert!(return_status == HighsStatus::kError, "{bad}");
    }

    // For double, make sure that the string contains a numerical character,
    // otherwise anything goes!
    for good in [
        "1E2", "1.1E2", "1E+2", "1.1E+2", "1E-2", "1.1E-2", "-1E2", "-1.1E2", "-1E+2", "-1.1E+2", "-1E-2", "-1.1E-2", "e12", "1e2",
        "12e", "1.1e2",
    ] {
        return_status = highs.set_option_value("objective_bound", good);
        assert!(return_status == HighsStatus::kOk, "{good}");
    }
    // Illegal
    for bad in ["10hi", "1d2", "1.1d2", "1D2", "1.1D2"] {
        return_status = highs.set_option_value("objective_bound", bad);
        assert!(return_status == HighsStatus::kError, "{bad}");
    }

    // And the original motivation in #1250!
    return_status = highs.set_option_value("time_limit", "hi");
    assert!(return_status == HighsStatus::kError);

    // Check setting boolean options
    let setting_string = String::from("fixed");
    return_status = highs.set_option_value("mps_parser_type_free", &setting_string);
    assert!(return_status == HighsStatus::kError);

    return_status = highs.set_option_value("mps_parser_type_free", "fixed");
    assert!(return_status == HighsStatus::kError);

    return_status = highs.set_option_value("mps_parser_type_free", "False");
    assert!(return_status == HighsStatus::kOk);

    return_status = highs.set_option_value("mps_parser_type_free", "F");
    assert!(return_status == HighsStatus::kOk);

    let mps_parser_type_free = false;
    return_status = highs.set_option_value("mps_parser_type_free", mps_parser_type_free);
    assert!(return_status == HighsStatus::kOk);

    return_status = highs.set_option_value("mps_parser_type", true);
    assert!(return_status == HighsStatus::kError);

    // Check setting HighsInt options
    return_status = highs.set_option_value("allowed_matrix_scale_factor", -1 as HighsInt);
    assert!(return_status == HighsStatus::kError);

    return_status = highs.set_option_value("allowed_matrix_scale_factor", kMaxAllowedMatrixPow2Scale + 5);
    assert!(return_status == HighsStatus::kError);

    let allowed_matrix_scale_factor_string = String::from("1e-7");
    return_status = highs.set_option_value("allowed_matrix_scale_factor", &allowed_matrix_scale_factor_string);
    assert!(return_status == HighsStatus::kError);

    return_status = highs.set_option_value("allowed_matrix_scale_factor", "3.14159");
    assert!(return_status == HighsStatus::kError);

    let allowed_matrix_scale_factor_double = 1e-7;
    return_status = highs.set_option_value("allowed_matrix_scale_factor", allowed_matrix_scale_factor_double);
    assert!(return_status == HighsStatus::kError);

    let allowed_matrix_scale_factor: HighsInt = 12;
    return_status = highs.set_option_value("allowed_matrix_scale_factor", allowed_matrix_scale_factor);
    assert!(return_status == HighsStatus::kOk);

    // Check setting double options
    return_status = highs.set_option_value("large_matrix_value", -1 as HighsInt);
    assert!(return_status == HighsStatus::kError);

    return_status = highs.set_option_value("large_matrix_value", "1");
    assert!(return_status == HighsStatus::kOk);

    return_status = highs.set_option_value("small_matrix_value", -1 as HighsInt);
    assert!(return_status == HighsStatus::kError);

    return_status = highs.set_option_value("small_matrix_value", "1e-6");
    assert!(return_status == HighsStatus::kOk);

    let small_matrix_value = 1e-7;
    return_status = highs.set_option_value("small_matrix_value", small_matrix_value);
    assert!(return_status == HighsStatus::kOk);

    // Check setting string options
    return_status = highs.set_option_value(kPresolveString, "ml.mps");
    assert!(return_status == HighsStatus::kError);

    let model_file = String::from("ml.mps");
    return_status = highs.set_option_value(kPresolveString, &model_file);
    assert!(return_status == HighsStatus::kError);

    return_status = highs.set_option_value(kPresolveString, "off");
    assert!(return_status == HighsStatus::kOk);

    let presolve = String::from("choose");
    return_status = highs.set_option_value(kPresolveString, &presolve);
    assert!(return_status == HighsStatus::kOk);

    return_status = highs.set_option_value(kModelFileString, &model_file);
    assert!(return_status == HighsStatus::kError);

    let mut highs_option_type = HighsOptionType::kString;

    let mut get_mps_parser_type_free = true;
    return_status = highs.get_option_value("mps_parser_type_free", &mut get_mps_parser_type_free);
    assert!(return_status == HighsStatus::kOk);
    assert!(!get_mps_parser_type_free);

    return_status = highs.get_option_type("mps_parser_type_free", &mut highs_option_type);
    assert!(return_status == HighsStatus::kOk);
    assert!(highs_option_type == HighsOptionType::kBool);

    let mut get_allowed_matrix_scale_factor: HighsInt = 0;
    return_status = highs.get_option_value("allowed_matrix_scale_factor", &mut get_allowed_matrix_scale_factor);
    assert!(return_status == HighsStatus::kOk);
    assert!(get_allowed_matrix_scale_factor == allowed_matrix_scale_factor);

    return_status = highs.get_option_type("allowed_matrix_scale_factor", &mut highs_option_type);
    assert!(return_status == HighsStatus::kOk);
    assert!(highs_option_type == HighsOptionType::kInt);

    let mut get_small_matrix_value = 0.0;
    return_status = highs.get_option_value("small_matrix_value", &mut get_small_matrix_value);
    assert!(return_status == HighsStatus::kOk);
    assert!(get_small_matrix_value == small_matrix_value);

    return_status = highs.get_option_type("small_matrix_value", &mut highs_option_type);
    assert!(return_status == HighsStatus::kOk);
    assert!(highs_option_type == HighsOptionType::kDouble);

    return_status = highs.get_option_type("log_file", &mut highs_option_type);
    assert!(return_status == HighsStatus::kOk);
    assert!(highs_option_type == HighsOptionType::kString);

    let options = highs.get_options().clone();
    assert!(options.small_matrix_value == small_matrix_value);
    assert!(options.allowed_matrix_scale_factor == allowed_matrix_scale_factor);
    assert!(options.mps_parser_type_free == mps_parser_type_free);
    let _ = std::fs::remove_file(&options_file);

    return_status = highs.set_option_value("time_limit", 1 as HighsInt);
    assert!(return_status == HighsStatus::kOk);
}

#[test]
fn inf_value_options() {
    let mut highs = Highs::new();
    highs.set_option_value("output_flag", dev_run);
    let options_file = check_file("instances/WithInf.set");
    assert!(highs.read_options(&options_file) == HighsStatus::kOk);
    let mut value = 0.0;
    highs.get_option_value("time_limit", &mut value);
    assert!(value == kHighsInf);
    highs.get_option_value("objective_bound", &mut value);
    assert!(value == -kHighsInf);
    highs.get_option_value("objective_target", &mut value);
    assert!(value == kHighsInf);
}

#[test]
fn default_options() {
    // Makes sure that the default values of options are legal!
    let mut h = Highs::new();
    h.set_option_value("output_flag", dev_run);
    let illegal_solver_value = "fred";
    let mut options = HighsOptions::new();
    options.solver = illegal_solver_value.to_string();
    assert!(h.pass_options(&options) == HighsStatus::kError);
    options = h.get_options().clone();
    assert!(options.solver != illegal_solver_value);
    options.solver = illegal_solver_value.to_string();
    assert!(h.pass_options(&options) == HighsStatus::kError);
    options.solver = kSimplexString.to_string();
    assert!(h.pass_options(&options) == HighsStatus::kOk);
}

#[test]
fn options_copy_move() {
    // the option records of a copied or moved HighsOptions object must refer to
    // its own members, not to those of the source
    let set_source = |source: &mut HighsOptions| {
        source.output_flag = dev_run;
        source.set_log_options();
        source.simplex_strategy = kSimplexStrategyDual;
    };
    fn check_records(options: &mut HighsOptions, source_strategy: Option<HighsInt>, source: Option<&HighsOptions>) {
        assert!(options.simplex_strategy == kSimplexStrategyDual);
        let lo = options.log_options.clone();
        assert!(set_local_option_value(&lo, "simplex_strategy", options, kSimplexStrategyPrimal as HighsInt) == OptionStatus::kOk);
        assert!(options.simplex_strategy == kSimplexStrategyPrimal);
        if let (Some(s), Some(source)) = (source_strategy, source) {
            assert!(source.simplex_strategy == s);
        }
    }
    {
        // copy constructor
        let mut source = HighsOptions::new();
        set_source(&mut source);
        let mut options = source.clone();
        let s = source.simplex_strategy;
        check_records(&mut options, Some(s), Some(&source));
    }
    {
        // move constructor: a Rust move leaves no source to check
        let mut source = HighsOptions::new();
        set_source(&mut source);
        let mut options = source;
        check_records(&mut options, None, None);
    }
    {
        // copy assignment
        let mut source = HighsOptions::new();
        set_source(&mut source);
        let mut options = HighsOptions::new();
        options.clone_from(&source);
        let s = source.simplex_strategy;
        check_records(&mut options, Some(s), Some(&source));
    }
    {
        // move assignment
        let mut source = HighsOptions::new();
        set_source(&mut source);
        let mut options = HighsOptions::new();
        options = source;
        check_records(&mut options, None, None);
    }
}

#[test]
fn incomplete_options_file_line() {
    let test_name = "incomplete-options-file-line";
    let incomplete_options_file = format!("{test_name}.set");
    std::fs::write(&incomplete_options_file, "presolve = off\n \n").unwrap();

    let mut h = Highs::new();
    h.set_option_value("output_flag", dev_run);

    assert!(h.read_options(&incomplete_options_file) == HighsStatus::kOk);

    let _ = std::fs::remove_file(&incomplete_options_file);
}

#[test]
fn string_option_case_insensitivity() {
    let mut highs = Highs::new();
    assert!(highs.set_option_value("output_flag", "FaLsE") == HighsStatus::kOk);
    assert!(highs.set_option_value("output_flag", " false") == HighsStatus::kOk);
    assert!(highs.set_option_value("output_flag", "True") == HighsStatus::kOk);
    assert!(highs.set_option_value("output_flag", "TRUE ") == HighsStatus::kOk);
    // Now ensure that output_flag setting corresponds to dev_run
    highs.set_option_value("output_flag", dev_run);
    assert!(highs.set_option_value(kParallelString, "On") == HighsStatus::kOk);
    assert!(highs.set_option_value(kParallelString, "OFF ") == HighsStatus::kOk);
    assert!(highs.set_option_value(kSolverString, " Choose") == HighsStatus::kOk);
    assert!(highs.set_option_value(kSolverString, "Simplex") == HighsStatus::kOk);
    assert!(highs.set_option_value(kSolverString, " IPM") == HighsStatus::kOk);
    assert!(highs.set_option_value(kSolverString, "PDLP ") == HighsStatus::kOk);
    assert!(highs.set_option_value(kHipoOrderingString, "Metis") == HighsStatus::kOk);
    assert!(highs.set_option_value(kHipoParallelString, "Tree") == HighsStatus::kOk);
    assert!(highs.set_option_value(kHipoSystemString, "NormalEQ") == HighsStatus::kOk);
    // Still doesn't mean that "anything goes"
    assert!(highs.set_option_value(kSolverString, "ASM") == HighsStatus::kError);
    assert!(highs.set_option_value(kMipLpSolverString, "ASM") == HighsStatus::kError);
    assert!(highs.set_option_value(kMipIpmSolverString, "ASM") == HighsStatus::kError);
}
