//! Port of `check/TestLpFileFormat.cpp`.
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::{HighsVarType::*, ObjSense::*, kCallbackLogging, kHighsInf as INF};
use highs::lp_data::highs_status::HighsStatus::{self, *};
use std::fmt::Write;
use std::sync::{Arc, Mutex};

fn read_lp(h: &mut Highs, content: impl AsRef<[u8]>, expected: HighsStatus) -> String {
    let file = format!(
        "{}.lp",
        std::thread::current()
            .name()
            .unwrap()
            .rsplit("::")
            .next()
            .unwrap()
            .replace('_', "-")
    );
    std::fs::write(&file, content).unwrap();
    let log = Arc::new(Mutex::new(String::new()));
    let out = log.clone();
    h.set_option_value("output_flag", true);
    h.set_option_value("log_to_console", false);
    h.set_callback(
        Box::new(move |_, msg, _, _, _| out.lock().unwrap().push_str(msg)),
        std::ptr::null_mut(),
    );
    h.start_callback(kCallbackLogging);
    let s = h.read_model(&file);
    h.stop_callback(kCallbackLogging);
    std::fs::remove_file(file).unwrap();
    let text = log.lock().unwrap().clone();
    assert_eq!(s, expected, "{text}");
    text
}
#[test]
fn lp_file_format_quad_no_space() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    assert_eq!(h.read_model(&crate::instance("qcqp.lp")), kError);
}
#[test]
fn lp_file_format_errors() {
    for &(name, input, msg) in ERRORS {
        let log = read_lp(&mut Highs::new(), input, kError);
        assert!(log.contains(msg), "{name}: {log} expected {msg}");
        assert!(log.contains("Parser error reading lp-file-format-errors.lp"));
    }
}
#[test]
fn lp_file_format_warnings() {
    for &(name, input, msg) in WARNINGS {
        let log = read_lp(&mut Highs::new(), input, kWarning);
        assert!(log.contains(msg), "{name}: {log} expected {msg}");
    }
}
#[test]
fn lp_file_format_warning_semantics() {
    let mut h = Highs::new();
    read_lp(
        &mut h,
        "min\n x\nst\n c: 2 x - 1 + y + x - 2 y >= 1\nend\n",
        kWarning,
    );
    let lp = h.get_lp();
    assert_eq!(lp.row_lower_, [1.]);
    assert_eq!(lp.a_matrix_.index_, [0, 0]);
    assert_eq!(lp.a_matrix_.value_, [3., -1.]);
    read_lp(&mut h, "min\n x\nst\n c: x + 0 >= 1\nend\n", kOk);
}
#[test]
fn lp_file_format_model() {
    let mut h = Highs::new();
    read_lp(
        &mut h,
        r"\ A model that uses most of the LP file format
MAXIMIZE
 profit: 2 x + 3.5 y - z + 1.5 x + 10 - 2.5 + .5e1 w
SUBJECT TO
 c1: x + y < 4
 c2: x - y > -1
 55: x + w = 2
 9.9: - - y + + z =< 5
 c5: 2 * x + 0 z => 1
 x + y + z == 3
 c7: >= -2
 c8: x
   + y
   <=
   1E1
bounds
 x <= 10
 y >= -5
 -1 <= z <= 1
 3 >= w >= 1
 v Free
 u = 4
 t >= -INF
 -infinity <= s
 7 >= r
 2 = q
 p <= +inf
 2 <= sc <= 10
 b1 <= 5
general
 r q
binary
 b1 b2
semi-continuous
 sc
integers
 sc
end
",
        kOk,
    );
    let lp = h.get_lp();
    assert_eq!(lp.num_col_, 14);
    assert_eq!(lp.num_row_, 8);
    assert_eq!(
        lp.col_names_,
        [
            "x", "y", "z", "w", "v", "u", "t", "s", "r", "q", "p", "sc", "b1", "b2"
        ]
    );
    assert_eq!(
        lp.row_names_,
        ["c1", "c2", "55", "9.9", "c5", "HiGHS_R5", "c7", "c8"]
    );
    assert_eq!(lp.objective_name_, "profit");
    assert_eq!(lp.sense_, kMaximize);
    assert_eq!(lp.offset_, 7.5);
    let mut cost = [0.; 14];
    cost[..4].copy_from_slice(&[3.5, 3.5, -1., 5.]);
    assert_eq!(lp.col_cost_, cost);
    assert_eq!(
        lp.col_lower_,
        [
            0., -5., -1., 1., -INF, 4., -INF, -INF, 0., 2., 0., 2., 0., 0.
        ]
    );
    assert_eq!(
        lp.col_upper_,
        [
            10., INF, 1., 3., INF, 4., INF, INF, 7., 2., INF, 10., 5., 1.
        ]
    );
    let mut types = [kContinuous; 14];
    for i in [8, 9, 12, 13] {
        types[i] = kInteger;
    }
    types[11] = kSemiInteger;
    assert_eq!(lp.integrality_, types);
    assert_eq!(lp.row_lower_, [-INF, -1., 2., -INF, 1., 3., -2., -INF]);
    assert_eq!(lp.row_upper_, [4., INF, 2., 5., INF, 3., INF, 10.]);
    let a = &lp.a_matrix_;
    assert!(a.is_colwise());
    let mut start = [14; 15];
    start[..4].copy_from_slice(&[0, 6, 11, 13]);
    assert_eq!(a.start_, start);
    assert_eq!(a.index_, [0, 1, 2, 4, 5, 7, 0, 1, 3, 5, 7, 3, 5, 2]);
    assert_eq!(
        a.value_,
        [1., 1., 1., 2., 1., 1., 1., -1., 1., 1., 1., 1., 1., 1.]
    );
    assert!(!h.get_model().is_qp());
}
#[test]
fn lp_file_format_objective_and_bounds() {
    let mut h = Highs::new();
    read_lp(
        &mut h,
        "min\n - x + 1\nst\n c: x = 1\nbounds\n inf >= x\n infinity >= y\n x >= -1\nend\n",
        kOk,
    );
    let lp = h.get_lp();
    assert!(lp.objective_name_.is_empty());
    assert_eq!(lp.col_cost_, [-1., 0.]);
    assert_eq!(lp.offset_, 1.);
    assert_eq!(lp.row_lower_, [1.]);
    assert_eq!(lp.row_upper_, [1.]);
    assert_eq!(lp.col_lower_, [-1., 0.]);
    assert_eq!(lp.col_upper_, [INF, INF]);
}
#[test]
fn lp_file_format_hessian() {
    let mut h = Highs::new();
    read_lp(
        &mut h,
        "min\n obj: x + [ 2 x ^ 2 + 4 x * y - y * x + 3 y ^ 2 ] / 2\n + [ z * z ] - [ w ^ 2 ] + [ w ^ 2 + 2 * w * x - 2 x * w ]\nend\n",
        kOk,
    );
    let q = &h.get_model().hessian_;
    assert_eq!(q.dim_, 4);
    assert_eq!(q.start_, [0, 2, 3, 4, 5]);
    assert_eq!(q.index_, [0, 1, 1, 2, 3]);
    assert_eq!(q.value_, [2., 1.5, 3., 2., 0.]);
    assert_eq!(h.get_lp().col_cost_, [1., 0., 0., 0.]);
    for expr in ["x ^ 2 - x * x ", ""] {
        read_lp(&mut h, format!("min\n obj: x + [ {expr}] / 2\nend\n"), kOk);
        assert!(!h.get_model().is_qp());
    }
}
#[test]
fn lp_file_format_keywords() {
    let mut h = Highs::new();
    for (sense, words) in [
        (kMinimize, ["minimize", "Minimise", "MINIMUM", "min"]),
        (kMaximize, ["maximize", "Maximise", "MAXIMUM", "max"]),
    ] {
        for w in words {
            read_lp(&mut h, format!("{w}\n obj: x\nend\n"), kOk);
            assert_eq!(h.get_lp().sense_, sense);
        }
    }
    for w in ["subject to", "Such That", "st", "S.T.", "st."] {
        read_lp(&mut h, format!("min\n obj: x\n{w}\n c: x >= 1\nend\n"), kOk);
        assert_eq!(h.get_lp().num_row_, 1);
    }
    for w in ["bounds", "BOUND"] {
        read_lp(&mut h, format!("min\n obj: x\n{w}\n x <= 1\nend\n"), kOk);
        assert_eq!(h.get_lp().col_upper_[0], 1.);
    }
    for w in [
        "general", "Generals", "GEN", "integer", "integers", "binary", "Binaries", "BIN",
    ] {
        read_lp(&mut h, format!("min\n obj: x\n{w}\n x\nend\n"), kOk);
        assert_eq!(h.get_lp().integrality_[0], kInteger);
        if w.to_lowercase().starts_with('b') {
            assert_eq!(h.get_lp().col_upper_[0], 1.);
        }
    }
    for w in [
        "semi-continuous",
        "Semi-Continuous",
        "semi",
        "SEMIS",
        "semi - continuous",
        "semi -continuous",
    ] {
        read_lp(
            &mut h,
            format!("min\n obj: x\nbounds\n 1 <= x <= 2\n{w}\n x\nend\n"),
            kOk,
        );
        assert_eq!(h.get_lp().integrality_[0], kSemiContinuous);
    }
    read_lp(&mut h, "min\n obj: x\nst\n end: x >= 1\nend\n", kOk);
    assert_eq!(h.get_lp().row_names_, ["end"]);
    read_lp(
        &mut h,
        "min\n obj: x\nst\n subject: x >= 1\n such: x >= 2\nend\n",
        kOk,
    );
    assert_eq!(h.get_lp().row_names_, ["subject", "such"]);
    read_lp(
        &mut h,
        "min\n obj: x\nst\nsubject + x >= 1\nsuch + x >= 2\nend\n",
        kOk,
    );
    assert_eq!(h.get_lp().col_names_, ["x", "subject", "such"]);
    read_lp(&mut h, "min\n obj: x + end + bounds\nend\n", kOk);
    assert_eq!(h.get_lp().col_names_, ["x", "end", "bounds"]);
    read_lp(
        &mut h,
        "bounds\n x <= 1\nst\n c1: x + y >= 1\nmin\n obj: x\nst\n c2: y >= 0\nbounds\n y <= 2\nend\n",
        kOk,
    );
    assert_eq!(h.get_lp().num_row_, 2);
    assert_eq!(h.get_lp().col_upper_, [1., 2.]);
}
#[test]
fn lp_file_format_lexer() {
    let mut h = Highs::new();
    read_lp(
        &mut h,
        "\\ comment\r\n\r\nmin \\ comment after a keyword\r\n\tobj:\t...100 + x.y_z(1){2}!\"#$%&;,?@`'|~ + café\r\nst\r\n c: 2e3 x1 + 2E-1 x2 + 1. x3 + 2e + x4 >= 1e+2\r\nend",
        kOk,
    );
    let lp = h.get_lp();
    assert_eq!(
        lp.col_names_,
        [
            "...100",
            "x.y_z(1){2}!\"#$%&;,?@`'|~",
            "café",
            "x1",
            "x2",
            "x3",
            "e",
            "x4"
        ]
    );
    assert_eq!(lp.a_matrix_.value_, [2000., 0.2, 1., 2., 1.]);
    assert_eq!(lp.row_lower_, [100.]);
    for s in ["", " \n\t\n", "\\ comment"] {
        read_lp(&mut h, s, kOk);
        assert_eq!(h.get_lp().num_col_, 0);
        assert_eq!(h.get_lp().num_row_, 0);
    }
}
#[test]
fn lp_file_format_row_names() {
    let mut h = Highs::new();
    read_lp(&mut h, "min\n obj: x\nst\n HiGHS_R7: x >= 1\nend\n", kOk);
    assert_eq!(h.get_lp().row_names_, ["HiGHS_R7"]);
    let log = read_lp(
        &mut h,
        "min\n obj: x\nst\n HiGHS_R7: x >= 1\n x >= 2\nend\n",
        kOk,
    );
    assert!(log.contains("WARNING: Cannot create row name beginning \"HiGHS_R\""));
    assert_eq!(h.get_lp().num_row_, 2);
    assert!(h.get_lp().row_names_.is_empty());
}
#[test]
fn lp_file_format_file_not_found() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    assert_eq!(h.read_model("does-not-exist.lp"), kError);
}
#[test]
fn lp_file_format_integrality() {
    let mut h = Highs::new();
    read_lp(
        &mut h,
        "min\n obj: a + b + c\nbounds\n 1 <= a <= 2\n 1 <= b <= 2\n 1 <= c <= 2\ngeneral\n a\nsemi\n a b c\ngeneral\n b c\nbinary\n b\nsemi\n c\nend\n",
        kOk,
    );
    assert_eq!(h.get_lp().integrality_, [kSemiInteger; 3]);
    assert_eq!(h.get_lp().col_upper_, [2.; 3]);
}
fn large_lp(rows: i32, bytes: usize) -> (String, i32) {
    let mut s = String::from("min\n obj: y\nst\n");
    let mut i = 0;
    while i < rows || s.len() <= bytes {
        writeln!(s, " c{i}: {} x{} + y >= {i}", i + 1, i % 1000).unwrap();
        i += 1;
    }
    (s, i)
}
fn check_large(h: &mut Highs, s: &str, n: i32) {
    read_lp(h, s, kOk);
    let lp = h.get_lp();
    assert_eq!(lp.num_row_, n);
    assert_eq!(lp.num_col_, 1001);
    assert_eq!(
        lp.a_matrix_.value_.iter().sum::<f64>(),
        n as f64 * (n + 1) as f64 / 2. + n as f64
    );
    assert_eq!(
        lp.row_lower_.iter().sum::<f64>(),
        n as f64 * (n - 1) as f64 / 2.
    );
    assert_eq!(lp.row_names_.last().unwrap(), &format!("c{}", n - 1));
}
#[test]
fn lp_file_format_large_file() {
    let mut h = Highs::new();
    let (s, n) = large_lp(100000, 0);
    check_large(&mut h, &format!("{s}end\n"), n);
    let log = read_lp(&mut h, format!("{s} c: x y >= 1\nend\n"), kError);
    assert!(log.contains("ERROR:   expected `+` or `-`, found `y`\n      --> lp-file-format-large-file.lp:100004:7\n       |\n100004 |  c: x y >= 1\n       |       ^ expected `+` or `-` before this\n"));
    let log = read_lp(&mut h, format!("{s} d: x0 + 1 >= 1\nend\n"), kWarning);
    assert!(log.contains("WARNING: a constant on the left-hand side of a constraint is ignored\n      --> lp-file-format-large-file.lp:100004:8\n       |\n100004 |  d: x0 + 1 >= 1\n       |        ^^^ this constant is ignored\n"));
    let name = "x".repeat(1500000);
    read_lp(&mut h, format!("min\n obj: {name}\nend\n"), kOk);
    assert_eq!(h.get_lp().col_names_, [name]);
}
#[test]
fn lp_file_format_just_over_1mib() {
    let size = 1 << 20;
    let (mut s, n) = large_lp(0, size);
    s += "end\n";
    assert!(s.len() > size);
    assert!(s.len() < size + 64);
    check_large(&mut Highs::new(), &s, n);
}
const HEADER: [u8; 10] = [31, 139, 8, 0, 0, 0, 0, 0, 0, 3];
#[test]
fn lp_file_format_corrupt_gzip() {
    let mut s = HEADER.to_vec();
    s.push(7);
    assert!(read_lp(&mut Highs::new(), s, kError).contains("invalid block type"));
}
#[test]
fn lp_file_format_long_token_of_utf8_continuation() {
    let mut s = vec![128; 40];
    s.push(10);
    assert!(read_lp(&mut Highs::new(), s, kError).contains("expected a section keyword"));
}
#[test]
fn lp_file_format_corrupt_gzip_after_parse_error() {
    let mut s = HEADER.to_vec();
    for i in 0..4 {
        let mut data = "x ".repeat(30000).into_bytes();
        if i == 0 {
            data[..4].copy_from_slice(b"bad ");
        }
        if i == 3 {
            data[59999] = 10;
        }
        s.push((i == 3) as u8);
        s.extend(60000u16.to_le_bytes());
        s.extend((!60000u16).to_le_bytes());
        s.extend(data);
    }
    s.extend([0; 8]);
    assert!(
        read_lp(&mut Highs::new(), s, kError).contains("expected a section keyword, found `bad`")
    );
}

const ERRORS: &[(&str, &str, &str)] = &[
    (
        "control-character",
        "min\n x\n\x01\nend\n",
        "ERROR:   unexpected control character 0x01\n --> lp-file-format-errors.lp:3:1\n  |\n3 |  \n  | ^ this character is not valid in an LP file\n",
    ),
    (
        "missing-end",
        "min\n x\nst\n c: x >= 1\n\n  \n",
        "ERROR:   expected `end`, found end of file\n --> lp-file-format-errors.lp:4:11\n  |\n4 |  c: x >= 1\n  |           ^ expected `end` after this\n  |\n  = help: an LP file must finish with the keyword `end`\n",
    ),
    (
        "no-section-keyword",
        "x + y\nmin\n x\nend\n",
        "ERROR:   expected a section keyword, found `x`\n --> lp-file-format-errors.lp:1:1\n  |\n1 | x + y\n  | ^ expected a keyword like `minimize` or `maximize`\n  |\n  = help: an LP file must start with a section keyword\n",
    ),
    (
        "subject-to-split",
        "subject\nto\n c: x >= 1\nend\n",
        "ERROR:   expected a section keyword, found `subject`\n --> lp-file-format-errors.lp:1:1\n  |\n1 | subject\n  | ^^^^^^^ expected a keyword like `minimize` or `maximize`\n  |\n  = help: an LP file must start with a section keyword\n",
    ),
    (
        "duplicate-objective",
        "min\n x\nmax\n x\nend\n",
        "ERROR:   the objective is defined more than once\n --> lp-file-format-errors.lp:3:1\n  |\n3 | max\n  | ^^^ second objective section\n  |\n  = help: the first objective section is on line 1\n",
    ),
    (
        "sos-section",
        "min\n x\nsos\n s1: S1:: x:1 y:2\nend\n",
        "ERROR:   SOS constraints are not supported by HiGHS\n --> lp-file-format-errors.lp:3:1\n  |\n3 | sos\n  | ^^^ SOS section\n",
    ),
    (
        "content-after-end",
        "min\n x\nend\nx\n",
        "ERROR:   expected end of file, found `x`\n --> lp-file-format-errors.lp:4:1\n  |\n4 | x\n  | ^ unexpected content after `end`\n",
    ),
    (
        "missing-sign",
        "min\n obj: x y\nend\n",
        "ERROR:   expected `+` or `-`, found `y`\n --> lp-file-format-errors.lp:2:9\n  |\n2 |  obj: x y\n  |         ^ expected `+` or `-` before this\n  |\n  = help: terms in an expression must be separated by `+` or `-`\n",
    ),
    (
        "missing-sign-keyword",
        "Minimize a subject to a >= 1\n",
        "ERROR:   expected `+` or `-`, found `subject`\n --> lp-file-format-errors.lp:1:12\n  |\n1 | Minimize a subject to a >= 1\n  |            ^^^^^^^ expected `+` or `-` before this\n  |\n  = help: section keywords like `subject` must be at the start of a line\n",
    ),
    (
        "missing-sign-keyword-semi",
        "min\n obj: x semi\nend\n",
        "ERROR:   expected `+` or `-`, found `semi`\n --> lp-file-format-errors.lp:2:9\n  |\n2 |  obj: x semi\n  |         ^^^^ expected `+` or `-` before this\n  |\n  = help: section keywords like `semi` must be at the start of a line\n",
    ),
    (
        "missing-sign-keyword-such",
        "min\n obj: x such that y\nend\n",
        "ERROR:   expected `+` or `-`, found `such`\n --> lp-file-format-errors.lp:2:9\n  |\n2 |  obj: x such that y\n  |         ^^^^ expected `+` or `-` before this\n  |\n  = help: section keywords like `such` must be at the start of a line\n",
    ),
    (
        "missing-sign-digit-name",
        "min\n obj: x + 0.2 5C0ST\nend\n",
        "ERROR:   expected `+` or `-`, found `5`\n --> lp-file-format-errors.lp:2:15\n  |\n2 |  obj: x + 0.2 5C0ST\n  |               ^ expected `+` or `-` before this\n  |\n  = help: `5C0ST` looks like a name, but names cannot start with a digit\n",
    ),
    (
        "missing-sign-constant",
        "min\n obj: 2 3 x\nend\n",
        "ERROR:   expected `+` or `-`, found `3`\n --> lp-file-format-errors.lp:2:9\n  |\n2 |  obj: 2 3 x\n  |         ^ expected `+` or `-` before this\n  |\n  = help: terms in an expression must be separated by `+` or `-`\n",
    ),
    (
        "coefficient-bracket",
        "min\n obj: x + 2 [ x * y ]\nend\n",
        "ERROR:   expected `+` or `-`, found `[`\n --> lp-file-format-errors.lp:2:13\n  |\n2 |  obj: x + 2 [ x * y ]\n  |             ^ expected `+` or `-` before this\n  |\n  = help: a coefficient cannot multiply `[ ]`; move it inside the brackets\n",
    ),
    (
        "expected-term",
        "min\n obj: >= 1\nend\n",
        "ERROR:   expected a term, found `>=`\n --> lp-file-format-errors.lp:2:7\n  |\n2 |  obj: >= 1\n  |       ^^ expected a number, a variable, or `[`\n",
    ),
    (
        "expected-term-after-sign",
        "min\n obj: x + :\nend\n",
        "ERROR:   expected a term, found `:`\n --> lp-file-format-errors.lp:2:11\n  |\n2 |  obj: x + :\n  |           ^ expected a number, a variable, or `[` after the sign\n",
    ),
    (
        "expected-term-keyword",
        "min\n obj: x +\nst\nend\n",
        "ERROR:   expected a term, found `st`\n --> lp-file-format-errors.lp:3:1\n  |\n3 | st\n  | ^^ expected a number, a variable, or `[` after the sign\n  |\n  = help: `st` is a section keyword because it is at the start of a line\n",
    ),
    (
        "expected-variable-after-times",
        "min\n obj: 2 * 3\nend\n",
        "ERROR:   expected a variable, found `3`\n --> lp-file-format-errors.lp:2:11\n  |\n2 |  obj: 2 * 3\n  |           ^ expected a variable after `*`\n",
    ),
    (
        "times-outside-brackets",
        "min\n obj: x * y\nend\n",
        "ERROR:   quadratic terms must be inside `[` and `]`\n --> lp-file-format-errors.lp:2:9\n  |\n2 |  obj: x * y\n  |         ^ unexpected `*` outside `[ ]`\n",
    ),
    (
        "power-outside-brackets",
        "min\n obj: 2 x ^ 2\nend\n",
        "ERROR:   quadratic terms must be inside `[` and `]`\n --> lp-file-format-errors.lp:2:11\n  |\n2 |  obj: 2 x ^ 2\n  |           ^ unexpected `^` outside `[ ]`\n",
    ),
    (
        "unclosed-bracket-eof",
        "min\n obj: [ x * y\n",
        "ERROR:   expected `]`, found end of file\n --> lp-file-format-errors.lp:2:14\n  |\n2 |  obj: [ x * y\n  |              ^ expected `]` before this\n  |\n  = help: the `[` on line 2 is never closed\n",
    ),
    (
        "unclosed-bracket-keyword",
        "min\n obj: [ x * y\nend\n",
        "ERROR:   expected `]`, found `end`\n --> lp-file-format-errors.lp:3:1\n  |\n3 | end\n  | ^^^ expected `]` before this\n  |\n  = help: the `[` on line 2 is never closed\n",
    ),
    (
        "quadratic-missing-sign",
        "min\n obj: [ x ^ 2 y ^ 2 ] / 2\nend\n",
        "ERROR:   expected `+`, `-`, or `]`, found `y`\n --> lp-file-format-errors.lp:2:15\n  |\n2 |  obj: [ x ^ 2 y ^ 2 ] / 2\n  |               ^ expected `+` or `-` before this\n  |\n  = help: terms in an expression must be separated by `+` or `-`\n",
    ),
    (
        "quadratic-bad-divisor",
        "min\n obj: [ x ^ 2 ] / 3\nend\n",
        "ERROR:   expected `2`, found `3`\n --> lp-file-format-errors.lp:2:19\n  |\n2 |  obj: [ x ^ 2 ] / 3\n  |                   ^ expected `2` after `/`\n  |\n  = help: the quadratic part of the objective can only be divided by 2\n",
    ),
    (
        "quadratic-missing-divisor",
        "min\n obj: [ x ^ 2 ] /\nend\n",
        "ERROR:   expected `2`, found `end`\n --> lp-file-format-errors.lp:3:1\n  |\n3 | end\n  | ^^^ expected `2` after `/`\n  |\n  = help: the quadratic part of the objective can only be divided by 2\n",
    ),
    (
        "quadratic-bad-power",
        "min\n obj: [ x ^ 3 ]\nend\n",
        "ERROR:   expected `2`, found `3`\n --> lp-file-format-errors.lp:2:13\n  |\n2 |  obj: [ x ^ 3 ]\n  |             ^ expected `2` after `^`\n  |\n  = help: only squared terms like `x ^ 2` are supported\n",
    ),
    (
        "quadratic-missing-power",
        "min\n obj: [ x ^ y ]\nend\n",
        "ERROR:   expected `2`, found `y`\n --> lp-file-format-errors.lp:2:13\n  |\n2 |  obj: [ x ^ y ]\n  |             ^ expected `2` after `^`\n  |\n  = help: only squared terms like `x ^ 2` are supported\n",
    ),
    (
        "quadratic-linear-term",
        "min\n obj: [ x ]\nend\n",
        "ERROR:   expected `^` or `*`, found `]`\n --> lp-file-format-errors.lp:2:11\n  |\n2 |  obj: [ x ]\n  |           ^ expected `^ 2` or `* <variable>`\n  |\n  = help: linear terms must be outside `[` and `]`\n",
    ),
    (
        "quadratic-expected-variable",
        "min\n obj: [ 2 * 3 ]\nend\n",
        "ERROR:   expected a variable, found `3`\n --> lp-file-format-errors.lp:2:13\n  |\n2 |  obj: [ 2 * 3 ]\n  |             ^ expected a variable in this term\n",
    ),
    (
        "quadratic-expected-variable-after-times",
        "min\n obj: [ x * 2 ]\nend\n",
        "ERROR:   expected a variable, found `2`\n --> lp-file-format-errors.lp:2:13\n  |\n2 |  obj: [ x * 2 ]\n  |             ^ expected a variable after `*`\n",
    ),
    (
        "quadratic-constraint",
        "min\n x\nst\n c: x + [ x * y ] >= 1\nend\n",
        "ERROR:   quadratic constraints are not supported by HiGHS\n --> lp-file-format-errors.lp:4:9\n  |\n4 |  c: x + [ x * y ] >= 1\n  |         ^ quadratic term in a constraint\n",
    ),
    (
        "sos-constraint",
        "min\n x\nst\n S1:: x:1 y:2\nend\n",
        "ERROR:   SOS constraints are not supported by HiGHS\n --> lp-file-format-errors.lp:4:2\n  |\n4 |  S1:: x:1 y:2\n  |  ^^ SOS constraint\n",
    ),
    (
        "sos-constraint-named",
        "min\n x\nst\n c: S1:: x:1 y:2\nend\n",
        "ERROR:   SOS constraints are not supported by HiGHS\n --> lp-file-format-errors.lp:4:5\n  |\n4 |  c: S1:: x:1 y:2\n  |     ^^ SOS constraint\n",
    ),
    (
        "indicator-constraint",
        "min\n x\nst\n c: z = 1 -> x >= 1\nend\n",
        "ERROR:   indicator constraints are not supported by HiGHS\n --> lp-file-format-errors.lp:4:11\n  |\n4 |  c: z = 1 -> x >= 1\n  |           ^^ indicator constraint\n",
    ),
    (
        "missing-comparison-keyword",
        "min\n x\nst\n c: x\nbounds\nend\n",
        "ERROR:   expected a comparison, found `bounds`\n --> lp-file-format-errors.lp:5:1\n  |\n5 | bounds\n  | ^^^^^^ expected `<=`, `>=`, or `=` before this\n  |\n  = help: `bounds` is a section keyword because it is at the start of a line\n",
    ),
    (
        "missing-comparison-eof",
        "min\n x\nst\n c: x\n",
        "ERROR:   expected a comparison, found end of file\n --> lp-file-format-errors.lp:4:6\n  |\n4 |  c: x\n  |      ^ expected `<=`, `>=`, or `=` before this\n",
    ),
    (
        "missing-right-hand-side",
        "min\n x\nst\n c: x >= y\nend\n",
        "ERROR:   expected a number, found `y`\n --> lp-file-format-errors.lp:4:10\n  |\n4 |  c: x >= y\n  |          ^ expected the right-hand side\n",
    ),
    (
        "right-hand-side-keyword",
        "min\n x\nst\n c: x >= end\n",
        "ERROR:   expected a number, found `end`\n --> lp-file-format-errors.lp:4:10\n  |\n4 |  c: x >= end\n  |          ^^^ expected the right-hand side\n  |\n  = help: section keywords like `end` must be at the start of a line\n",
    ),
    (
        "right-hand-side-variable",
        "min\n x\nst\n c: 3 x >= 2 y\nend\n",
        "ERROR:   expected a new line, found `y`\n --> lp-file-format-errors.lp:4:14\n  |\n4 |  c: 3 x >= 2 y\n  |              ^ unexpected variable on the right-hand side\n  |\n  = help: move the variables to the left-hand side\n",
    ),
    (
        "constraint-trailing-content",
        "min\n x\nst\n c: x + y >= 1 + 1\nend\n",
        "ERROR:   expected a new line, found `+`\n --> lp-file-format-errors.lp:4:16\n  |\n4 |  c: x + y >= 1 + 1\n  |                ^ expected the constraint to end before this\n  |\n  = help: a constraint ends with a comparison and a number; the next constraint must start on a new line\n",
    ),
    (
        "bound-missing-comparison",
        "min\n x\nbounds\n x 1\nend\n",
        "ERROR:   expected `free` or a comparison, found `1`\n --> lp-file-format-errors.lp:4:4\n  |\n4 |  x 1\n  |    ^ expected `free`, `<=`, `>=`, or `=`\n",
    ),
    (
        "bound-bad-start",
        "min\n x\nbounds\n <= x\nend\n",
        "ERROR:   expected a bound, found `<=`\n --> lp-file-format-errors.lp:4:2\n  |\n4 |  <= x\n  |  ^^ expected a variable or a number\n",
    ),
    (
        "bound-number-missing-comparison",
        "min\n x\nbounds\n 1 x\nend\n",
        "ERROR:   expected a comparison, found `x`\n --> lp-file-format-errors.lp:4:4\n  |\n4 |  1 x\n  |    ^ expected `<=`, `>=`, or `=`\n",
    ),
    (
        "bound-expected-variable",
        "min\n x\nbounds\n 1 <= 2\nend\n",
        "ERROR:   expected a variable, found `2`\n --> lp-file-format-errors.lp:4:7\n  |\n4 |  1 <= 2\n  |       ^ expected a variable\n",
    ),
    (
        "bound-missing-value",
        "min\n x\nbounds\n x <= y\nend\n",
        "ERROR:   expected a number, found `y`\n --> lp-file-format-errors.lp:4:7\n  |\n4 |  x <= y\n  |       ^ expected the value of the bound\n",
    ),
    (
        "bound-double-equal",
        "min\n x\nbounds\n 1 = x <= 2\nend\n",
        "ERROR:   a bound on both sides of a variable cannot use `=`\n --> lp-file-format-errors.lp:4:4\n  |\n4 |  1 = x <= 2\n  |    ^ expected `<=` or `>=`\n",
    ),
    (
        "bound-double-mismatch-less",
        "min\n x\nbounds\n 1 <= x >= 2\nend\n",
        "ERROR:   the comparisons in a bound on both sides of a variable must match\n --> lp-file-format-errors.lp:4:9\n  |\n4 |  1 <= x >= 2\n  |         ^^ expected `<=`\n",
    ),
    (
        "bound-double-mismatch-greater",
        "min\n x\nbounds\n 2 >= x <= 1\nend\n",
        "ERROR:   the comparisons in a bound on both sides of a variable must match\n --> lp-file-format-errors.lp:4:9\n  |\n4 |  2 >= x <= 1\n  |         ^^ expected `>=`\n",
    ),
    (
        "bound-trailing-content",
        "min\n x\nbounds\n x <= 1 y <= 2\nend\n",
        "ERROR:   expected a new line, found `y`\n --> lp-file-format-errors.lp:4:9\n  |\n4 |  x <= 1 y <= 2\n  |         ^ expected the bound to end before this\n  |\n  = help: each bound must be on its own line\n",
    ),
    (
        "general-not-variable",
        "min\n x\ngeneral\n x 1\nend\n",
        "ERROR:   expected a variable, found `1`\n --> lp-file-format-errors.lp:4:4\n  |\n4 |  x 1\n  |    ^ expected a variable\n",
    ),
    (
        "render-gutter",
        "\\ comment\n\\ comment\n\\ comment\n\\ comment\n\\ comment\n\\ comment\n\\ comment\n\\ comment\n\\ comment\nmin\n obj: x y\nend\n",
        "ERROR:   expected `+` or `-`, found `y`\n  --> lp-file-format-errors.lp:11:9\n   |\n11 |  obj: x y\n   |         ^ expected `+` or `-` before this\n   |\n   = help: terms in an expression must be separated by `+` or `-`\n",
    ),
    (
        "render-crlf",
        "min\r\n obj: x y\r\nend\r\n",
        "ERROR:   expected `+` or `-`, found `y`\n --> lp-file-format-errors.lp:2:9\n  |\n2 |  obj: x y\n  |         ^ expected `+` or `-` before this\n  |\n  = help: terms in an expression must be separated by `+` or `-`\n",
    ),
    (
        "render-tab",
        "min\n\tobj:\tx\ty\nend\n",
        "ERROR:   expected `+` or `-`, found `y`\n --> lp-file-format-errors.lp:2:9\n  |\n2 |  obj: x y\n  |         ^ expected `+` or `-` before this\n  |\n  = help: terms in an expression must be separated by `+` or `-`\n",
    ),
    (
        "render-long-line",
        "min\n obj: 1 x1 + 2 x2 + 3 x3 + 4 x4 + 5 x5 + 6 x6 + 7 x7 + 8 x8 + 9 x9 + 10 x10 + 11 x11 + 12 x12 + 13 x13 + 14 x14 y 1 z1 +  2 z2 +  3 z3 +  4 z4 +  5 z5 +  6 z6 +  7 z7 +  8 z8 +  9 z9 +  10 z10 +  11 z11 +  12 z12 +  13 z13 +  14 z14\nend\n",
        "ERROR:   expected `+` or `-`, found `y`\n --> lp-file-format-errors.lp:2:113\n  |\n2 | ...x10 + 11 x11 + 12 x12 + 13 x13 + 14 x14 y 1 z1 +  2 z2 +  3 z3 +  4 z4 +  5 z5 + ...\n  |                                            ^ expected `+` or `-` before this\n  |\n  = help: terms in an expression must be separated by `+` or `-`\n",
    ),
    (
        "render-long-token",
        "min\n obj: x aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nend\n",
        "ERROR:   expected `+` or `-`, found `aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa...`\n --> lp-file-format-errors.lp:2:9\n  |\n2 |  obj: x aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n  |         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ expected `+` or `-` before this\n  |\n  = help: terms in an expression must be separated by `+` or `-`\n",
    ),
    (
        "render-utf8",
        "min\n obj: café été\nend\n",
        "ERROR:   expected `+` or `-`, found `été`\n --> lp-file-format-errors.lp:2:12\n  |\n2 |  obj: café été\n  |            ^^^ expected `+` or `-` before this\n  |\n  = help: terms in an expression must be separated by `+` or `-`\n",
    ),
    (
        "render-utf8-truncate",
        "min\n obj: x aéééééééééééééééé\nend\n",
        "ERROR:   expected `+` or `-`, found `aéééééééééééééé...`\n --> lp-file-format-errors.lp:2:9\n  |\n2 |  obj: x aéééééééééééééééé\n  |         ^^^^^^^^^^^^^^^^^ expected `+` or `-` before this\n  |\n  = help: terms in an expression must be separated by `+` or `-`\n",
    ),
    (
        "render-utf8-window",
        "min\n obj: xéééééééééééééééééééééééééééééé yéééééééééééééééééééééééééééééé + z\nend\n",
        "ERROR:   expected `+` or `-`, found `yéééééééééééééé...`\n --> lp-file-format-errors.lp:2:39\n  |\n2 | ...ééééééééééééééééééé yéééééééééééééééééééééééééééééé + z\n  |                        ^^^^^^^^^^^^^^^^^^^^^ expected `+` or `-` before this\n  |\n  = help: terms in an expression must be separated by `+` or `-`\n",
    ),
    (
        "render-utf8-window-left",
        "min\n obj: aéééééééééééééééééééééééééééééé + zééééééééééééééééééééééééééééééx y\nend\n",
        "ERROR:   expected `+` or `-`, found `y`\n --> lp-file-format-errors.lp:2:74\n  |\n2 | ...éééééééééééééééééééx y\n  |                         ^ expected `+` or `-` before this\n  |\n  = help: terms in an expression must be separated by `+` or `-`\n",
    ),
    (
        "missing-end-no-newline",
        "min\n x",
        "ERROR:   expected `end`, found end of file\n --> lp-file-format-errors.lp:2:3\n  |\n2 |  x\n  |   ^ expected `end` after this\n  |\n  = help: an LP file must finish with the keyword `end`\n",
    ),
    // The tokens of "semi-continuous" must be on one line
    (
        "semi-dash-next-line",
        "min\n x\nsemi\n- continuous\nend\n",
        "ERROR:   expected a variable, found `-`\n --> lp-file-format-errors.lp:4:1\n  |\n4 | - continuous\n  | ^ expected a variable\n",
    ),
    (
        "semi-continuous-next-line",
        "min\n x\nsemi -\ncontinuous\nend\n",
        "ERROR:   expected a variable, found `-`\n --> lp-file-format-errors.lp:3:6\n  |\n3 | semi -\n  |      ^ expected a variable\n",
    ),
    (
        "render-utf8-window-right",
        "min\n obj: x yéééééééééééééééééééééééééééééééééééééééé + zéééééééééééééééééééééééééééééé\nend\n",
        "ERROR:   expected `+` or `-`, found `yéééééééééééééé...`\n --> lp-file-format-errors.lp:2:9\n  |\n2 |  obj: x yéééééééééééééééééééééééééééééééééééééééé...\n  |         ^^^^^^^^^^^^^^^^^^^^^ expected `+` or `-` before this\n  |\n  = help: terms in an expression must be separated by `+` or `-`\n",
    ),
    (
        "render-gutter-crlf-eof",
        "\\ comment\r\n\\ comment\r\n\\ comment\r\n\\ comment\r\n\\ comment\r\n\\ comment\r\n\\ comment\r\n\\ comment\r\n\\ comment\r\nmin\r\n obj: x\r\n",
        "ERROR:   expected `end`, found end of file\n  --> lp-file-format-errors.lp:11:8\n   |\n11 |  obj: x\n   |        ^ expected `end` after this\n   |\n   = help: an LP file must finish with the keyword `end`\n",
    ),
    (
        "delete-character",
        "min\n x\x7F\nend\n",
        "ERROR:   unexpected control character 0x7F\n --> lp-file-format-errors.lp:2:3\n  |\n2 |  x\x7F\n  |   ^ this character is not valid in an LP file\n",
    ),
    (
        "missing-end-after-number",
        "min\n obj: x + 1",
        "ERROR:   expected `end`, found end of file\n --> lp-file-format-errors.lp:2:12\n  |\n2 |  obj: x + 1\n  |            ^ expected `end` after this\n  |\n  = help: an LP file must finish with the keyword `end`\n",
    ),
    (
        "missing-end-after-exponent",
        "min\n obj: x + 2e",
        "ERROR:   expected `end`, found end of file\n --> lp-file-format-errors.lp:2:13\n  |\n2 |  obj: x + 2e\n  |             ^ expected `end` after this\n  |\n  = help: an LP file must finish with the keyword `end`\n",
    ),
    (
        "missing-sign-new-line",
        "min\n obj: x\n y\nend\n",
        "ERROR:   expected `+` or `-`, found `y`\n --> lp-file-format-errors.lp:3:2\n  |\n3 |  y\n  |  ^ expected `+` or `-` before this\n  |\n  = help: terms in an expression must be separated by `+` or `-`\n",
    ),
    (
        "missing-sign-constant-then-sign",
        "min\n obj: x 3 + y\nend\n",
        "ERROR:   expected `+` or `-`, found `3`\n --> lp-file-format-errors.lp:2:9\n  |\n2 |  obj: x 3 + y\n  |         ^ expected `+` or `-` before this\n  |\n  = help: terms in an expression must be separated by `+` or `-`\n",
    ),
    (
        "expected-variable-keyword",
        "min\n obj: 2 *\nend\n",
        "ERROR:   expected a variable, found `end`\n --> lp-file-format-errors.lp:3:1\n  |\n3 | end\n  | ^^^ expected a variable after `*`\n",
    ),
    (
        "right-hand-side-symbol",
        "min\n x\nst\n c: x >= [\nend\n",
        "ERROR:   expected a number, found `[`\n --> lp-file-format-errors.lp:4:10\n  |\n4 |  c: x >= [\n  |          ^ expected the right-hand side\n",
    ),
    (
        "constraint-equal-variable",
        "min\n x\nst\n c: x = y\nend\n",
        "ERROR:   expected a number, found `y`\n --> lp-file-format-errors.lp:4:9\n  |\n4 |  c: x = y\n  |         ^ expected the right-hand side\n",
    ),
    (
        "bound-not-free",
        "min\n x\nbounds\n x y\nend\n",
        "ERROR:   expected `free` or a comparison, found `y`\n --> lp-file-format-errors.lp:4:4\n  |\n4 |  x y\n  |    ^ expected `free`, `<=`, `>=`, or `=`\n",
    ),
    (
        "semi-dash-number",
        "min\n x\nsemi-2\nend\n",
        "ERROR:   expected a variable, found `-`\n --> lp-file-format-errors.lp:3:5\n  |\n3 | semi-2\n  |     ^ expected a variable\n",
    ),
    (
        "semi-dash-other",
        "min\n x\nsemi-cont\nend\n",
        "ERROR:   expected a variable, found `-`\n --> lp-file-format-errors.lp:3:5\n  |\n3 | semi-cont\n  |     ^ expected a variable\n",
    ),
    (
        "render-utf8-window-right-cut",
        "min\n obj: x y éééééééééééééééééééééééééééééé\nend\n",
        "ERROR:   expected `+` or `-`, found `y`\n --> lp-file-format-errors.lp:2:9\n  |\n2 |  obj: x y ééééééééééééééééééé...\n  |         ^ expected `+` or `-` before this\n  |\n  = help: terms in an expression must be separated by `+` or `-`\n",
    ),
];

const WARNINGS: &[(&str, &str, &str)] = &[
    (
        "constant",
        "min\n x\nst\n c: x - 1 >= 1\nend\n",
        "WARNING: a constant on the left-hand side of a constraint is ignored\n --> lp-file-format-warnings.lp:4:7\n  |\n4 |  c: x - 1 >= 1\n  |       ^^^ this constant is ignored\n  |\n  = help: move the constant to the right-hand side\n",
    ),
    (
        "duplicate",
        "min\n x\nst\n c: x + y + 2 x - x >= 1\nend\n",
        "WARNING: variable `x` appears more than once in this constraint\n --> lp-file-format-warnings.lp:4:15\n  |\n4 |  c: x + y + 2 x - x >= 1\n  |               ^ repeated here\n  |\n  = help: the coefficients are summed\n",
    ),
    (
        "eleven",
        "min\n x\nst\n c1: x + 1 >= 1\n c2: x + 2 >= 2\n c3: x + 3 >= 3\n c4: x + 4 >= 4\n c5: x + 5 >= 5\n c6: x + 6 >= 6\n c7: x + 7 >= 7\n c8: x + 8 >= 8\n c9: x + 9 >= 9\n c10: x + 10 >= 10\n c11: x + 11 >= 11\nend\n",
        "WARNING: a constant on the left-hand side of a constraint is ignored\n --> lp-file-format-warnings.lp:4:8\n  |\n4 |  c1: x + 1 >= 1\n  |        ^^^ this constant is ignored\n  |\n  = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n --> lp-file-format-warnings.lp:5:8\n  |\n5 |  c2: x + 2 >= 2\n  |        ^^^ this constant is ignored\n  |\n  = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n --> lp-file-format-warnings.lp:6:8\n  |\n6 |  c3: x + 3 >= 3\n  |        ^^^ this constant is ignored\n  |\n  = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n --> lp-file-format-warnings.lp:7:8\n  |\n7 |  c4: x + 4 >= 4\n  |        ^^^ this constant is ignored\n  |\n  = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n --> lp-file-format-warnings.lp:8:8\n  |\n8 |  c5: x + 5 >= 5\n  |        ^^^ this constant is ignored\n  |\n  = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n --> lp-file-format-warnings.lp:9:8\n  |\n9 |  c6: x + 6 >= 6\n  |        ^^^ this constant is ignored\n  |\n  = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n  --> lp-file-format-warnings.lp:10:8\n   |\n10 |  c7: x + 7 >= 7\n   |        ^^^ this constant is ignored\n   |\n   = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n  --> lp-file-format-warnings.lp:11:8\n   |\n11 |  c8: x + 8 >= 8\n   |        ^^^ this constant is ignored\n   |\n   = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n  --> lp-file-format-warnings.lp:12:8\n   |\n12 |  c9: x + 9 >= 9\n   |        ^^^ this constant is ignored\n   |\n   = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n  --> lp-file-format-warnings.lp:13:9\n   |\n13 |  c10: x + 10 >= 10\n   |         ^^^^ this constant is ignored\n   |\n   = help: move the constant to the right-hand side\nWARNING: 1 more warning was not shown\n",
    ),
    (
        "twelve",
        "min\n x\nst\n c1: x + 1 >= 1\n c2: x + 2 >= 2\n c3: x + 3 >= 3\n c4: x + 4 >= 4\n c5: x + 5 >= 5\n c6: x + 6 >= 6\n c7: x + 7 >= 7\n c8: x + 8 >= 8\n c9: x + 9 >= 9\n c10: x + 10 >= 10\n c11: x + 11 >= 11\n c12: x + 12 >= 12\nend\n",
        "WARNING: a constant on the left-hand side of a constraint is ignored\n --> lp-file-format-warnings.lp:4:8\n  |\n4 |  c1: x + 1 >= 1\n  |        ^^^ this constant is ignored\n  |\n  = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n --> lp-file-format-warnings.lp:5:8\n  |\n5 |  c2: x + 2 >= 2\n  |        ^^^ this constant is ignored\n  |\n  = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n --> lp-file-format-warnings.lp:6:8\n  |\n6 |  c3: x + 3 >= 3\n  |        ^^^ this constant is ignored\n  |\n  = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n --> lp-file-format-warnings.lp:7:8\n  |\n7 |  c4: x + 4 >= 4\n  |        ^^^ this constant is ignored\n  |\n  = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n --> lp-file-format-warnings.lp:8:8\n  |\n8 |  c5: x + 5 >= 5\n  |        ^^^ this constant is ignored\n  |\n  = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n --> lp-file-format-warnings.lp:9:8\n  |\n9 |  c6: x + 6 >= 6\n  |        ^^^ this constant is ignored\n  |\n  = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n  --> lp-file-format-warnings.lp:10:8\n   |\n10 |  c7: x + 7 >= 7\n   |        ^^^ this constant is ignored\n   |\n   = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n  --> lp-file-format-warnings.lp:11:8\n   |\n11 |  c8: x + 8 >= 8\n   |        ^^^ this constant is ignored\n   |\n   = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n  --> lp-file-format-warnings.lp:12:8\n   |\n12 |  c9: x + 9 >= 9\n   |        ^^^ this constant is ignored\n   |\n   = help: move the constant to the right-hand side\nWARNING: a constant on the left-hand side of a constraint is ignored\n  --> lp-file-format-warnings.lp:13:9\n   |\n13 |  c10: x + 10 >= 10\n   |         ^^^^ this constant is ignored\n   |\n   = help: move the constant to the right-hand side\nWARNING: 2 more warnings were not shown\n",
    ),
    (
        "two-constants",
        "min\n x\nst\n c: x - 1 + 2 >= 1\nend\n",
        "WARNING: a constant on the left-hand side of a constraint is ignored\n --> lp-file-format-warnings.lp:4:7\n  |\n4 |  c: x - 1 + 2 >= 1\n  |       ^^^ this constant is ignored\n  |\n  = help: move the constant to the right-hand side\n",
    ),
];
