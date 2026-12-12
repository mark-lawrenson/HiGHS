//! Port of `check/TestIO.cpp`.
use highs::highs_api::highs::Highs;
use highs::io::highs_io::*;
use highs::lp_data::h_const::{HighsLogType::*, kCallbackLogging};
use std::fs::{File, remove_file};
use std::io::Write;

#[test]
fn run_callback() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h.read_model(&crate::instance("avgas.mps"));
    h.run();
    Highs::reset_thread_scheduler(true);
}

#[test]
fn log_callback() {
    let mut printed = String::new();
    let log = HighsLogOptions {
        output_flag: true,
        log_to_console: false,
        log_dev_level: kHighsLogDevLevelInfo,
        user_log_callback: Some(|_, message, data| {
            // SAFETY: printed lives through each synchronous call below.
            unsafe { *data.cast::<String>() = message.to_owned() };
        }),
        user_log_callback_data: std::ptr::from_mut(&mut printed).cast(),
        ..Default::default()
    };
    highs_log_dev(&log, kInfo, "Hi HiGHS!");
    assert_eq!(printed, "Hi HiGHS!");
    printed.clear();
    highs_log_dev(&log, kVerbose, "Hi HiGHS!");
    assert!(printed.is_empty());
    let long = "H".repeat(kIoBufferSize as usize - 2);
    highs_log_dev(&log, kInfo, &long);
    assert!(printed.starts_with("HHHH"));
    assert!(printed.len() <= kIoBufferSize as usize);
    highs_log_user(&log, kInfo, "Hello HiGHS!\n");
    assert!(printed.len() > 9);
    assert_eq!(printed, "Hello HiGHS!\n");
    highs_log_user(&log, kWarning, &long);
    assert!(printed.contains("HHHH"));
    assert!(printed.len() <= kIoBufferSize as usize);
}

#[test]
fn console_file_callback_log() {
    let log = "console-file-callback-log.log";
    let user = "console-file-callback-loguser.log";
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h.read_model(&crate::instance("avgas.mps"));
    h.set_option_value("output_flag", true);
    for k in 0..8 {
        let callback = k & 1 != 0;
        let file = k & 2 != 0;
        h.set_option_value("log_to_console", false);
        if file {
            h.open_log_file(log);
        }
        if callback {
            let mut output = File::create(user).unwrap();
            h.set_callback(
                Box::new(move |_, message, _, _, _| output.write_all(message.as_bytes()).unwrap()),
                std::ptr::null_mut(),
            );
            h.start_callback(kCallbackLogging);
        }
        h.run();
        if file {
            h.close_log_file();
        }
        assert_eq!(File::open(log).is_ok(), file);
        if file {
            remove_file(log).unwrap();
            h.open_log_file("");
        }
        if callback {
            h.stop_callback(kCallbackLogging);
        }
        assert_eq!(File::open(user).is_ok(), callback);
        if callback {
            remove_file(user).unwrap();
        }
    }
    Highs::reset_thread_scheduler(true);
}
