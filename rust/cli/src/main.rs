//! highs-rs: a command line for the Rust port, like the C++ `highs` app
//! (app/RunHighs.cpp and app/HighsRuntimeOptions.h).
//!
//!   highs-rs [options] [file]
//!
//! It takes the same options as the C++ app: --model_file, --options_file,
//! --read_solution_file, --read_basis_file, --write_model_file, --solution_file,
//! --write_basis_file, --presolve, --solver, --parallel, --threads, --run_crossover,
//! --time_limit, --random_seed, --ranging, --version. Each is set as the HiGHS option of
//! that name after the options file is read, as loadOptions does.

use highs::highs_api::highs::Highs;
use highs::lp_data::highs_status::HighsStatus;

// The command-line names, and the HiGHS option each sets (HighsOptions.h).
const VALUE_OPTIONS: [(&str, &str); 14] = [
    ("read_solution_file", "read_solution_file"),
    ("read_basis_file", "read_basis_file"),
    ("write_model_file", "write_model_file"),
    ("solution_file", "solution_file"),
    ("write_basis_file", "write_basis_file"),
    ("presolve", "presolve"),
    ("solver", "solver"),
    ("parallel", "parallel"),
    ("threads", "threads"),
    ("run_crossover", "run_crossover"),
    ("time_limit", "time_limit"),
    ("random_seed", "random_seed"),
    ("ranging", "ranging"),
    ("options_file", "options_file"),
];

fn usage(program: &str) -> String {
    let mut text = format!("usage:\n      {program} [options] [file]\n\noptions:\n");
    text += "  -h,--help                        Print help\n";
    text += "  -v,--version                     Print version\n";
    text += "  --model_file file                File of model to solve\n";
    for (name, _) in VALUE_OPTIONS {
        text += &format!("  --{name} text\n");
    }
    text
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let program = args.first().cloned().unwrap_or_else(|| "highs-rs".into());
    let mut model_file: Option<String> = None;
    let mut options_file: Option<String> = None;
    let mut settings: Vec<(&str, String)> = Vec::new();

    let mut i = 1;
    while i < args.len() {
        let arg = &args[i];
        i += 1;
        if arg == "-h" || arg == "--help" {
            println!("{}", usage(&program));
            std::process::exit(0);
        }
        if arg == "-v" || arg == "--version" {
            println!("HiGHS version {} (Rust port)", env!("CARGO_PKG_VERSION"));
            std::process::exit(0);
        }
        let Some(flag) = arg.strip_prefix("--") else {
            if model_file.is_some() {
                println!("The following argument was not expected: {arg}");
                println!("Multiple files not supported.");
                std::process::exit(HighsStatus::kError as i32);
            }
            model_file = Some(arg.clone());
            continue;
        };
        // Both `--name value` and `--name=value`, as CLI11 accepts.
        let (name, inline) = match flag.split_once('=') {
            Some((name, value)) => (name, Some(value.to_string())),
            None => (flag, None),
        };
        let value = match inline {
            Some(value) => value,
            None if i < args.len() => {
                i += 1;
                args[i - 1].clone()
            }
            None => {
                println!("--{name}: 1 required TEXT missing");
                std::process::exit(HighsStatus::kError as i32);
            }
        };
        if name == "model_file" {
            model_file = Some(value);
        } else if name == "options_file" {
            options_file = Some(value);
        } else if let Some((_, option)) = VALUE_OPTIONS.iter().find(|(cli, _)| *cli == name) {
            settings.push((option, value));
        } else {
            println!("The following argument was not expected: --{name}");
            std::process::exit(HighsStatus::kError as i32);
        }
    }

    let mut highs = Highs::new();
    if let Some(file) = &options_file {
        if highs.read_options(file) == HighsStatus::kError {
            std::process::exit(HighsStatus::kError as i32);
        }
    }
    for (option, value) in &settings {
        if highs.set_option_value(option, value.as_str()) != HighsStatus::kOk {
            std::process::exit(HighsStatus::kError as i32);
        }
    }
    let Some(model_file) = model_file else {
        println!("Please specify filename in .mps or .lp format");
        std::process::exit(HighsStatus::kError as i32);
    };

    let read_status = highs.read_model(&model_file);
    if read_status == HighsStatus::kError {
        println!("Error loading file");
        std::process::exit(read_status as i32);
    }
    let run_status = highs.run();
    std::process::exit(run_status as i32);
}
