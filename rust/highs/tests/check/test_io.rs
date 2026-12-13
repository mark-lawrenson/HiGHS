//! Port of `check/TestIO.cpp`.
use highs::highs_api::highs::Highs;
use highs::io::highs_io::*;
use highs::lp_data::h_const::{HighsLogType::*, kCallbackLogging};
use std::fs::{File, remove_file};
use std::io::Write;
use std::sync::{Arc, Mutex};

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
    let printed = Arc::new(Mutex::new(String::new()));
    let sink = printed.clone();
    let log = HighsLogOptions {
        output_flag: true,
        log_to_console: false,
        log_dev_level: kHighsLogDevLevelInfo,
        user_log_callback: Some(Arc::new(move |_, message| {
            *sink.lock().unwrap() = message.to_owned();
        })),
        ..Default::default()
    };
    highs_log_dev(&log, kInfo, "Hi HiGHS!");
    assert_eq!(*printed.lock().unwrap(), "Hi HiGHS!");
    printed.lock().unwrap().clear();
    highs_log_dev(&log, kVerbose, "Hi HiGHS!");
    assert!(printed.lock().unwrap().is_empty());
    let long = "H".repeat(kIoBufferSize as usize - 2);
    highs_log_dev(&log, kInfo, &long);
    assert!(printed.lock().unwrap().starts_with("HHHH"));
    assert!(printed.lock().unwrap().len() <= kIoBufferSize as usize);
    highs_log_user(&log, kInfo, "Hello HiGHS!\n");
    assert!(printed.lock().unwrap().len() > 9);
    assert_eq!(*printed.lock().unwrap(), "Hello HiGHS!\n");
    highs_log_user(&log, kWarning, &long);
    assert!(printed.lock().unwrap().contains("HHHH"));
    assert!(printed.lock().unwrap().len() <= kIoBufferSize as usize);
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
            h.set_callback(move |_, message, _, _| output.write_all(message.as_bytes()).unwrap());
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
