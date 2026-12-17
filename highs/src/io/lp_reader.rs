//! Port of `highs/io/LpReader.cpp`, `highs/io/LpReader.h`.
use super::filereader::{
    FilereaderRetcode::{self, *},
    open_input,
};
use super::highs_io::{HighsLogOptions, highs_log_user};
use crate::lp_data::h_const::{
    HessianFormat, HighsLogType, HighsVarType::*, MatrixFormat, ObjSense, kHighsInf as INF,
};
use crate::model::highs_model::HighsModel;
use crate::util::highs_int::HighsInt;
use std::collections::{HashMap, VecDeque};
use std::io::{self, BufRead, BufReader, Read};

const kMaxWarnings: usize = 10;
#[derive(Clone, Copy, PartialEq, Eq)]
enum TokenKind {
    kIdentifier,
    kNumber,
    kPlus,
    kMinus,
    kTimes,
    kDivide,
    kPower,
    kOpenBracket,
    kCloseBracket,
    kColon,
    kLess,
    kGreater,
    kEqual,
    kImplies,
    kEndOfFile,
}
use TokenKind::*;
#[derive(Clone, Copy)]
struct Token {
    kind: TokenKind,
    pos: usize,
    len: usize,
    line: usize,
    line_start: bool,
    value: f64,
}
impl Token {
    fn is_sign(self) -> bool {
        matches!(self.kind, kPlus | kMinus)
    }
    fn is_comparison(self) -> bool {
        matches!(self.kind, kLess | kGreater | kEqual)
    }
    fn diagnostic(
        self,
        message: impl Into<String>,
        label: impl Into<String>,
        help: impl Into<String>,
    ) -> Diagnostic {
        Diagnostic {
            token: self,
            message: message.into(),
            label: label.into(),
            help: help.into(),
        }
    }
}
struct Diagnostic {
    token: Token,
    message: String,
    label: String,
    help: String,
}
enum ParseError {
    Syntax(Box<Diagnostic>),
    Io(io::Error),
}
impl From<io::Error> for ParseError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<Diagnostic> for ParseError {
    fn from(d: Diagnostic) -> Self {
        Self::Syntax(Box::new(d))
    }
}
type Parsed<T> = Result<T, ParseError>;
fn continuation(b: u8) -> bool {
    b & 0xc0 == 0x80
}
fn count_chars(bytes: &[u8]) -> usize {
    bytes.iter().filter(|&&b| !continuation(b)).count()
}
fn render_diagnostic(filename: &str, line: &[u8], line_pos: usize, d: &Diagnostic) -> String {
    let t = d.token;
    let pos = t.pos.saturating_sub(line_pos).min(line.len());
    let column = 1 + count_chars(&line[..pos]);
    let mut caret_end = (pos + t.len.min(40)).min(line.len());
    while caret_end < line.len() && continuation(line[caret_end]) {
        caret_end += 1;
    }
    let mut begin = pos.saturating_sub(40);
    if pos > 40 {
        while begin < pos && continuation(line[begin]) {
            begin += 1;
        }
    }
    let mut end = (caret_end + 40).min(line.len());
    while end < line.len() && end > caret_end && continuation(line[end]) {
        end -= 1;
    }
    let mut excerpt = line[begin..end].to_vec();
    for c in &mut excerpt {
        if *c < 32 {
            *c = b' ';
        }
    }
    let prefix = if begin > 0 { "..." } else { "" };
    let suffix = if end < line.len() { "..." } else { "" };
    let excerpt = String::from_utf8_lossy(&excerpt);
    let spaces = " ".repeat(count_chars(&line[begin..pos]) + prefix.len());
    let carets = "^".repeat(count_chars(&line[pos..caret_end]).max(1));
    let n = t.line;
    let g = " ".repeat(n.to_string().len());
    let mut out = format!(
        "{}\n{g}--> {filename}:{n}:{column}\n{g} |\n{n} | {prefix}{excerpt}{suffix}\n{g} | {spaces}{carets} {}\n",
        d.message, d.label
    );
    if !d.help.is_empty() {
        out += &format!("{g} |\n{g} = help: {}\n", d.help);
    }
    out
}
fn render_diagnostics(
    log: &HighsLogOptions,
    level: HighsLogType,
    filename: &str,
    diagnostics: &[Diagnostic],
) {
    if diagnostics.is_empty() {
        return;
    }
    let mut file = open_input(filename).map(BufReader::new);
    let mut line = Vec::new();
    let (mut number, mut pos, mut next) = (0, 0, 0);
    for d in diagnostics {
        while number < d.token.line {
            line.clear();
            if let Ok(f) = &mut file {
                // A bad checksum during rendering must not hide the original parse error.
                let _ = f.read_until(b'\n', &mut line);
            }
            pos = next;
            next += line.len();
            number += 1;
            while matches!(line.last(), Some(b'\n' | b'\r')) {
                line.pop();
            }
        }
        highs_log_user(log, level, &render_diagnostic(filename, &line, pos, d));
    }
}

struct Lexer {
    input: Box<dyn Read>,
    buf: Vec<u8>,
    buf_start: usize,
    eof: bool,
    chunk: usize,
    keep: usize,
    pos: usize,
    line: usize,
    line_start: bool,
    last_end: usize,
    last_line: usize,
    tokens: VecDeque<Token>,
}
fn identifier(c: u8) -> bool {
    c > 32 && c != 127 && !b"\\:+-*^<>=[]".contains(&c)
}
impl Lexer {
    fn new(input: Box<dyn Read>) -> Self {
        Self {
            input,
            buf: Vec::new(),
            buf_start: 0,
            eof: false,
            chunk: 1 << 14,
            keep: 0,
            pos: 0,
            line: 1,
            line_start: true,
            last_end: 0,
            last_line: 1,
            tokens: VecDeque::with_capacity(8),
        }
    }
    fn peek(&mut self, n: usize) -> Parsed<Token> {
        debug_assert!(n < 8);
        while self.tokens.len() <= n {
            let t = self.lex()?;
            self.tokens.push_back(t);
        }
        Ok(self.tokens[n])
    }
    fn next(&mut self) -> Parsed<Token> {
        let t = self.peek(0)?;
        self.tokens.pop_front();
        self.keep = t.pos;
        Ok(t)
    }
    fn data(&self, t: Token) -> &[u8] {
        let i = t.pos - self.buf_start;
        &self.buf[i..i + t.len]
    }
    fn text(&self, t: Token) -> String {
        String::from_utf8_lossy(self.data(t)).into_owned()
    }
    fn at(&mut self, pos: usize) -> io::Result<Option<u8>> {
        if let Some(&b) = self.buf.get(pos - self.buf_start) {
            return Ok(Some(b));
        }
        self.buf.drain(..self.keep - self.buf_start);
        self.buf_start = self.keep;
        while pos - self.buf_start >= self.buf.len() {
            if self.eof {
                return Ok(None);
            }
            let got = self
                .input
                .by_ref()
                .take(self.chunk as u64)
                .read_to_end(&mut self.buf)? as usize;
            if got < self.chunk {
                self.eof = true;
            } else {
                self.chunk = (2 * self.chunk).min(1 << 20);
            }
        }
        Ok(Some(self.buf[pos - self.buf_start]))
    }
    fn lex(&mut self) -> Parsed<Token> {
        let c = loop {
            match self.at(self.pos)? {
                None => {
                    return Ok(Token {
                        kind: kEndOfFile,
                        pos: self.last_end,
                        len: 0,
                        line: self.last_line,
                        line_start: false,
                        value: 0.,
                    });
                }
                Some(b'\\') => {
                    while !matches!(self.at(self.pos)?, None | Some(b'\n')) {
                        self.pos += 1;
                    }
                    continue;
                }
                Some(b'\n') => {
                    self.line += 1;
                    self.line_start = true;
                }
                Some(b' ' | b'\t' | b'\r' | 11 | 12) => {}
                Some(c) => break c,
            }
            self.pos += 1;
        };
        let mut t = Token {
            kind: kIdentifier,
            pos: self.pos,
            len: 1,
            line: self.line,
            line_start: self.line_start,
            value: 0.,
        };
        self.line_start = false;
        let next = self.at(self.pos + 1)?;
        if c.is_ascii_digit() || (c == b'.' && next.is_some_and(|x| x.is_ascii_digit())) {
            self.lex_number(&mut t)?;
        } else if identifier(c) && c != b'/' {
            while self.at(t.pos + t.len)?.is_some_and(identifier) {
                t.len += 1;
            }
        } else {
            t.kind = match (c, next) {
                (b'+', _) => kPlus,
                (b'-', Some(b'>')) => {
                    t.len = 2;
                    kImplies
                }
                (b'-', _) => kMinus,
                (b'*', _) => kTimes,
                (b'/', _) => kDivide,
                (b'^', _) => kPower,
                (b'[', _) => kOpenBracket,
                (b']', _) => kCloseBracket,
                (b':', _) => kColon,
                (b'<' | b'>', _) => {
                    if next == Some(b'=') {
                        t.len = 2;
                    }
                    if c == b'<' { kLess } else { kGreater }
                }
                (b'=', Some(op @ (b'<' | b'>' | b'='))) => {
                    t.len = 2;
                    match op {
                        b'<' => kLess,
                        b'>' => kGreater,
                        _ => kEqual,
                    }
                }
                (b'=', _) => kEqual,
                _ => {
                    return Err(t
                        .diagnostic(
                            format!("unexpected control character 0x{c:02X}"),
                            "this character is not valid in an LP file",
                            "",
                        )
                        .into());
                }
            };
        }
        self.pos += t.len;
        self.last_end = self.pos;
        self.last_line = self.line;
        Ok(t)
    }
    fn lex_number(&mut self, t: &mut Token) -> io::Result<()> {
        let mut end = t.pos;
        while matches!(self.at(end)?, Some(b'0'..=b'9')) {
            end += 1;
        }
        if self.at(end)? == Some(b'.') {
            end += 1;
            while matches!(self.at(end)?, Some(b'0'..=b'9')) {
                end += 1;
            }
        }
        if matches!(self.at(end)?, Some(b'e' | b'E')) {
            let mut exponent = end + 1;
            if matches!(self.at(exponent)?, Some(b'+' | b'-')) {
                exponent += 1;
            }
            if matches!(self.at(exponent)?, Some(b'0'..=b'9')) {
                end = exponent;
                while matches!(self.at(end)?, Some(b'0'..=b'9')) {
                    end += 1;
                }
            }
        }
        t.kind = kNumber;
        t.len = end - t.pos;
        t.value = std::str::from_utf8(self.data(*t)).unwrap().parse().unwrap();
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Section {
    kNone,
    kMinimize,
    kMaximize,
    kConstraints,
    kBounds,
    kGeneral,
    kBinary,
    kSemi,
    kSos,
    kEnd,
}
use Section::*;
fn keyword(word: &str) -> Section {
    match word {
        "minimize" | "minimise" | "minimum" | "min" => kMinimize,
        "maximize" | "maximise" | "maximum" | "max" => kMaximize,
        "st" | "s.t." | "st." => kConstraints,
        "bounds" | "bound" => kBounds,
        "general" | "generals" | "gen" | "integer" | "integers" => kGeneral,
        "binary" | "binaries" | "bin" => kBinary,
        "semi" | "semis" => kSemi,
        "sos" => kSos,
        "end" => kEnd,
        _ => kNone,
    }
}
struct RowEntry {
    col: usize,
    value: f64,
    repeated: bool,
}
struct Parser<'a> {
    lexer: Lexer,
    lp: &'a mut crate::lp_data::highs_lp::HighsLp,
    hessian: &'a mut crate::model::highs_hessian::HighsHessian,
    warnings: Vec<Diagnostic>,
    num_warnings: usize,
    col_index: HashMap<String, usize>,
    has_integrality: bool,
    binary_cols: Vec<usize>,
    hessian_entries: Vec<(usize, usize, f64)>,
    used_prefix: bool,
    prefix_ok: bool,
    row_entries: Vec<RowEntry>,
    row_has_constant: bool,
    col_slot: Vec<i32>,
}
impl<'a> Parser<'a> {
    fn new(input: Box<dyn Read>, model: &'a mut HighsModel) -> Self {
        model.lp_.a_matrix_.format_ = MatrixFormat::kRowwise;
        model.lp_.a_matrix_.start_ = vec![0];
        Self {
            lexer: Lexer::new(input),
            lp: &mut model.lp_,
            hessian: &mut model.hessian_,
            warnings: vec![],
            num_warnings: 0,
            col_index: HashMap::with_capacity(16),
            has_integrality: false,
            binary_cols: vec![],
            hessian_entries: vec![],
            used_prefix: false,
            prefix_ok: true,
            row_entries: vec![],
            row_has_constant: false,
            col_slot: vec![],
        }
    }
    fn keyword_at(&mut self) -> Parsed<(Section, usize)> {
        let t = self.lexer.peek(0)?;
        if t.kind != kIdentifier || !t.line_start {
            return Ok((kNone, 0));
        }
        let second = self.lexer.peek(1)?;
        if second.kind == kColon {
            return Ok((kNone, 0));
        }
        let word = self.lexer.text(t).to_ascii_lowercase();
        if !second.line_start {
            if (word == "subject" && self.lexer.data(second).eq_ignore_ascii_case(b"to"))
                || (word == "such" && self.lexer.data(second).eq_ignore_ascii_case(b"that"))
            {
                return Ok((kConstraints, 2));
            }
            if word == "semi" && second.kind == kMinus {
                let third = self.lexer.peek(2)?;
                if !third.line_start && self.lexer.data(third).eq_ignore_ascii_case(b"continuous") {
                    return Ok((kSemi, 3));
                }
            }
        }
        Ok((keyword(&word), 1))
    }
    fn at_section_end(&mut self) -> Parsed<bool> {
        Ok(self.lexer.peek(0)?.kind == kEndOfFile || self.keyword_at()?.0 != kNone)
    }
    fn describe(&self, t: Token) -> String {
        if t.kind == kEndOfFile {
            return "end of file".into();
        }
        let data = self.lexer.data(t);
        if data.len() <= 30 {
            return format!("`{}`", self.lexer.text(t));
        }
        let mut len = 30;
        while len > 0 && continuation(data[len]) {
            len -= 1;
        }
        if len == 0 {
            len = 30;
        }
        format!("`{}...`", String::from_utf8_lossy(&data[..len]))
    }
    fn keyword_help(&self, t: Token) -> String {
        if t.kind == kIdentifier && !t.line_start {
            let word = self.lexer.text(t).to_ascii_lowercase();
            if keyword(&word) != kNone || matches!(word.as_str(), "subject" | "such") {
                return format!(
                    "section keywords like {} must be at the start of a line",
                    self.describe(t)
                );
            }
        }
        String::new()
    }
    fn section_help(&self, t: Token) -> String {
        if t.kind == kIdentifier {
            format!(
                "{} is a section keyword because it is at the start of a line",
                self.describe(t)
            )
        } else {
            String::new()
        }
    }
    fn expected(&self, t: Token, what: &str, label: &str, help: impl Into<String>) -> ParseError {
        t.diagnostic(
            format!("expected {what}, found {}", self.describe(t)),
            label,
            help,
        )
        .into()
    }
    fn warning(&mut self, d: Diagnostic) {
        self.num_warnings += 1;
        if self.num_warnings <= kMaxWarnings {
            self.warnings.push(d);
        }
    }
    fn get_column(&mut self, t: Token) -> usize {
        let name = String::from_utf8_lossy(self.lexer.data(t));
        if let Some(&col) = self.col_index.get(name.as_ref()) {
            return col;
        }
        let col = self.lp.col_names_.len();
        self.lp.col_names_.push(name.to_string());
        self.col_index.insert(name.into_owned(), col);
        self.lp.col_cost_.push(0.);
        self.lp.col_lower_.push(0.);
        self.lp.col_upper_.push(INF);
        self.lp.integrality_.push(kContinuous);
        self.col_slot.push(-1);
        col
    }
    fn parse(&mut self) -> Parsed<()> {
        if self.lexer.peek(0)?.kind == kEndOfFile {
            return Ok(());
        }
        let mut objective_line = 0;
        loop {
            let t = self.lexer.peek(0)?;
            let (section, n) = self.keyword_at()?;
            if section == kNone {
                if t.kind == kEndOfFile {
                    return Err(self.expected(
                        t,
                        "`end`",
                        "expected `end` after this",
                        "an LP file must finish with the keyword `end`",
                    ));
                }
                return Err(self.expected(
                    t,
                    "a section keyword",
                    "expected a keyword like `minimize` or `maximize`",
                    "an LP file must start with a section keyword",
                ));
            }
            for _ in 0..n {
                self.lexer.next()?;
            }
            match section {
                kMinimize | kMaximize => {
                    if objective_line != 0 {
                        return Err(t
                            .diagnostic(
                                "the objective is defined more than once",
                                "second objective section",
                                format!("the first objective section is on line {objective_line}"),
                            )
                            .into());
                    }
                    objective_line = t.line;
                    self.lp.sense_ = if section == kMinimize {
                        ObjSense::kMinimize
                    } else {
                        ObjSense::kMaximize
                    };
                    if let Some(name) = self.parse_name()? {
                        self.lp.objective_name_ = name;
                    }
                    self.parse_expression(true)?;
                }
                kConstraints => {
                    while !self.at_section_end()? {
                        self.parse_constraint()?;
                    }
                }
                kBounds => {
                    while !self.at_section_end()? {
                        self.parse_bound()?;
                    }
                }
                kGeneral | kBinary | kSemi => self.parse_variable_list(section)?,
                kSos => {
                    return Err(t
                        .diagnostic(
                            "SOS constraints are not supported by HiGHS",
                            "SOS section",
                            "",
                        )
                        .into());
                }
                kEnd => {
                    let after = self.lexer.peek(0)?;
                    if after.kind != kEndOfFile {
                        return Err(self.expected(
                            after,
                            "end of file",
                            "unexpected content after `end`",
                            "",
                        ));
                    }
                    return Ok(());
                }
                kNone => unreachable!(),
            }
        }
    }
    fn parse_name(&mut self) -> Parsed<Option<String>> {
        let t = self.lexer.peek(0)?;
        if !matches!(t.kind, kIdentifier | kNumber) || self.lexer.peek(1)?.kind != kColon {
            return Ok(None);
        }
        self.lexer.next()?;
        let name = self.lexer.text(t);
        self.lexer.next()?;
        Ok(Some(name))
    }
    fn signs(&mut self, mut sign: f64) -> Parsed<f64> {
        while self.lexer.peek(0)?.is_sign() {
            if self.lexer.next()?.kind == kMinus {
                sign = -sign;
            }
        }
        Ok(sign)
    }
    fn infinity(&self, t: Token) -> bool {
        self.lexer.data(t).eq_ignore_ascii_case(b"inf")
            || self.lexer.data(t).eq_ignore_ascii_case(b"infinity")
    }
    fn parse_number(&mut self, label: &str) -> Parsed<f64> {
        let sign = self.signs(1.)?;
        let t = self.lexer.peek(0)?;
        if t.kind == kNumber {
            self.lexer.next()?;
            return Ok(sign * t.value);
        }
        if t.kind == kIdentifier && self.infinity(t) {
            self.lexer.next()?;
            return Ok(sign * INF);
        }
        Err(self.expected(t, "a number", label, self.keyword_help(t)))
    }
    fn parse_variable(&mut self, label: &str) -> Parsed<usize> {
        let t = self.lexer.peek(0)?;
        if t.kind != kIdentifier || self.keyword_at()?.0 != kNone {
            return Err(self.expected(t, "a variable", label, ""));
        }
        self.lexer.next()?;
        Ok(self.get_column(t))
    }
    fn check_new_line(&mut self, label: &str, help: &str) -> Parsed<()> {
        let t = self.lexer.peek(0)?;
        if t.kind != kEndOfFile && !t.line_start {
            return Err(self.expected(t, "a new line", label, help));
        }
        Ok(())
    }
    fn parse_expression(&mut self, objective: bool) -> Parsed<()> {
        let mut first = true;
        loop {
            let t = self.lexer.peek(0)?;
            if self.at_section_end()? || (!objective && t.is_comparison()) {
                return Ok(());
            }
            let sign = self.signs(1.)?;
            if !first && !t.is_sign() {
                let mut help = self.keyword_help(t);
                let next = self.lexer.peek(1)?;
                if t.kind == kNumber && next.kind == kIdentifier && next.pos == t.pos + t.len {
                    let name = Token {
                        len: t.len + next.len,
                        ..t
                    };
                    help = format!(
                        "{} looks like a name, but names cannot start with a digit",
                        self.describe(name)
                    );
                }
                if help.is_empty() {
                    help = "terms in an expression must be separated by `+` or `-`".into();
                }
                return Err(self.expected(
                    t,
                    "`+` or `-`",
                    "expected `+` or `-` before this",
                    help,
                ));
            }
            self.parse_term(sign, objective, t)?;
            first = false;
        }
    }
    fn parse_term(&mut self, sign: f64, objective: bool, start: Token) -> Parsed<()> {
        let t = self.lexer.peek(0)?;
        if t.kind == kNumber {
            self.lexer.next()?;
            let coef = sign * t.value;
            let next = self.lexer.peek(0)?;
            if next.kind == kTimes {
                self.lexer.next()?;
                let var = self.lexer.peek(0)?;
                let col = self.parse_variable("expected a variable after `*`")?;
                self.add_variable_term(col, var, coef, objective)?;
            } else if next.kind == kIdentifier && self.keyword_at()?.0 == kNone {
                let var = self.lexer.next()?;
                let col = self.get_column(var);
                self.add_variable_term(col, var, coef, objective)?;
            } else if next.kind == kOpenBracket {
                return Err(self.expected(
                    next,
                    "`+` or `-`",
                    "expected `+` or `-` before this",
                    "a coefficient cannot multiply `[ ]`; move it inside the brackets",
                ));
            } else if objective {
                self.lp.offset_ += coef;
            } else if coef != 0. && !self.row_has_constant {
                self.row_has_constant = true;
                let constant = Token {
                    len: t.pos + t.len - start.pos,
                    ..start
                };
                self.warning(constant.diagnostic(
                    "a constant on the left-hand side of a constraint is ignored",
                    "this constant is ignored",
                    "move the constant to the right-hand side",
                ));
            }
        } else if t.kind == kIdentifier && self.keyword_at()?.0 == kNone {
            let var = self.lexer.next()?;
            let col = self.get_column(var);
            self.add_variable_term(col, var, sign, objective)?;
        } else if t.kind == kOpenBracket {
            if !objective {
                return Err(t
                    .diagnostic(
                        "quadratic constraints are not supported by HiGHS",
                        "quadratic term in a constraint",
                        "",
                    )
                    .into());
            }
            self.parse_quadratic(sign)?;
        } else {
            return Err(self.expected(
                t,
                "a term",
                if start.pos != t.pos {
                    "expected a number, a variable, or `[` after the sign"
                } else {
                    "expected a number, a variable, or `[`"
                },
                self.section_help(t),
            ));
        }
        Ok(())
    }
    fn add_variable_term(
        &mut self,
        col: usize,
        var: Token,
        coef: f64,
        objective: bool,
    ) -> Parsed<()> {
        if objective {
            self.lp.col_cost_[col] += coef;
        } else {
            let slot = self.col_slot[col];
            if slot < 0 {
                self.col_slot[col] = self.row_entries.len() as i32;
                self.row_entries.push(RowEntry {
                    col,
                    value: coef,
                    repeated: false,
                });
            } else {
                let slot = slot as usize;
                if !self.row_entries[slot].repeated {
                    self.warning(var.diagnostic(
                        format!(
                            "variable {} appears more than once in this constraint",
                            self.describe(var)
                        ),
                        "repeated here",
                        "the coefficients are summed",
                    ));
                }
                self.row_entries[slot].repeated = true;
                self.row_entries[slot].value += coef;
            }
        }
        let next = self.lexer.peek(0)?;
        if matches!(next.kind, kTimes | kPower) {
            return Err(next
                .diagnostic(
                    "quadratic terms must be inside `[` and `]`",
                    format!("unexpected {} outside `[ ]`", self.describe(next)),
                    "",
                )
                .into());
        }
        Ok(())
    }
    fn parse_quadratic(&mut self, sign: f64) -> Parsed<()> {
        let open = self.lexer.next()?;
        let first_entry = self.hessian_entries.len();
        let mut first = true;
        while self.lexer.peek(0)?.kind != kCloseBracket {
            let t = self.lexer.peek(0)?;
            if self.at_section_end()? {
                return Err(self.expected(
                    t,
                    "`]`",
                    "expected `]` before this",
                    format!("the `[` on line {} is never closed", open.line),
                ));
            }
            let term_sign = self.signs(sign)?;
            if !first && !t.is_sign() {
                return Err(self.expected(
                    t,
                    "`+`, `-`, or `]`",
                    "expected `+` or `-` before this",
                    "terms in an expression must be separated by `+` or `-`",
                ));
            }
            self.parse_quadratic_term(term_sign, 2.)?;
            first = false;
        }
        self.lexer.next()?;
        // Terms initially represent 2 q(x). Only the trailing divisor changes the scale.
        if self.lexer.peek(0)?.kind == kDivide {
            self.lexer.next()?;
            let two = self.lexer.peek(0)?;
            if two.kind != kNumber || two.value != 2. {
                return Err(self.expected(
                    two,
                    "`2`",
                    "expected `2` after `/`",
                    "the quadratic part of the objective can only be divided by 2",
                ));
            }
            self.lexer.next()?;
            for entry in &mut self.hessian_entries[first_entry..] {
                entry.2 /= 2.;
            }
        }
        Ok(())
    }
    fn parse_quadratic_term(&mut self, sign: f64, scale: f64) -> Parsed<()> {
        let mut coef = sign * scale;
        if self.lexer.peek(0)?.kind == kNumber {
            coef *= self.lexer.next()?.value;
            if self.lexer.peek(0)?.kind == kTimes {
                self.lexer.next()?;
            }
        }
        let col1 = self.parse_variable("expected a variable in this term")?;
        let op = self.lexer.peek(0)?;
        let mut col2 = col1;
        if op.kind == kPower {
            self.lexer.next()?;
            let two = self.lexer.peek(0)?;
            if two.kind != kNumber || two.value != 2. {
                return Err(self.expected(
                    two,
                    "`2`",
                    "expected `2` after `^`",
                    "only squared terms like `x ^ 2` are supported",
                ));
            }
            self.lexer.next()?;
        } else if op.kind == kTimes {
            self.lexer.next()?;
            col2 = self.parse_variable("expected a variable after `*`")?;
        } else {
            return Err(self.expected(
                op,
                "`^` or `*`",
                "expected `^ 2` or `* <variable>`",
                "linear terms must be outside `[` and `]`",
            ));
        }
        if col1 == col2 {
            self.hessian_entries.push((col1, col1, coef));
        } else {
            self.hessian_entries.push((col1, col2, coef / 2.));
            self.hessian_entries.push((col2, col1, coef / 2.));
        }
        Ok(())
    }
    fn check_unsupported_constraint(&mut self) -> Parsed<()> {
        let t = self.lexer.peek(0)?;
        if matches!(t.kind, kIdentifier | kNumber)
            && self.lexer.peek(1)?.kind == kColon
            && self.lexer.peek(2)?.kind == kColon
        {
            return Err(t
                .diagnostic(
                    "SOS constraints are not supported by HiGHS",
                    "SOS constraint",
                    "",
                )
                .into());
        }
        if t.kind == kIdentifier
            && self.lexer.peek(1)?.kind == kEqual
            && self.lexer.peek(2)?.kind == kNumber
            && self.lexer.peek(3)?.kind == kImplies
        {
            return Err(self
                .lexer
                .peek(3)?
                .diagnostic(
                    "indicator constraints are not supported by HiGHS",
                    "indicator constraint",
                    "",
                )
                .into());
        }
        Ok(())
    }
    fn parse_constraint(&mut self) -> Parsed<()> {
        self.check_unsupported_constraint()?;
        let name = self.parse_name()?;
        if name.is_some() {
            self.check_unsupported_constraint()?;
        }
        self.row_has_constant = false;
        self.parse_expression(false)?;
        let op = self.lexer.peek(0)?;
        if !op.is_comparison() {
            return Err(self.expected(
                op,
                "a comparison",
                "expected `<=`, `>=`, or `=` before this",
                self.section_help(op),
            ));
        }
        self.lexer.next()?;
        let rhs = self.parse_number("expected the right-hand side")?;
        let after = self.lexer.peek(0)?;
        if after.kind == kIdentifier && !after.line_start {
            return Err(self.expected(
                after,
                "a new line",
                "unexpected variable on the right-hand side",
                "move the variables to the left-hand side",
            ));
        }
        self.check_new_line("expected the constraint to end before this","a constraint ends with a comparison and a number; the next constraint must start on a new line")?;
        self.finish_row(
            name.unwrap_or_default(),
            if op.kind == kLess { -INF } else { rhs },
            if op.kind == kGreater { INF } else { rhs },
        );
        Ok(())
    }
    fn finish_row(&mut self, mut name: String, lower: f64, upper: f64) {
        let matrix = &mut self.lp.a_matrix_;
        for e in self.row_entries.drain(..) {
            self.col_slot[e.col] = -1;
            if e.value != 0. {
                matrix.index_.push(e.col as HighsInt);
                matrix.value_.push(e.value);
            }
        }
        matrix.start_.push(matrix.index_.len() as HighsInt);
        if name.starts_with("HiGHS_R") {
            self.prefix_ok = false;
        } else if name.is_empty() {
            name = format!("HiGHS_R{}", self.lp.row_names_.len());
            self.used_prefix = true;
        }
        self.lp.row_names_.push(name);
        self.lp.row_lower_.push(lower);
        self.lp.row_upper_.push(upper);
    }
    fn parse_bound(&mut self) -> Parsed<()> {
        let t = self.lexer.peek(0)?;
        let infinity = self.infinity(t);
        if t.kind == kIdentifier && !infinity {
            self.lexer.next()?;
            let col = self.get_column(t);
            let op = self.lexer.peek(0)?;
            if op.kind == kIdentifier && self.lexer.data(op).eq_ignore_ascii_case(b"free") {
                self.lexer.next()?;
                self.lp.col_lower_[col] = -INF;
                self.lp.col_upper_[col] = INF;
            } else if op.is_comparison() {
                self.lexer.next()?;
                let value = self.parse_number("expected the value of the bound")?;
                if op.kind != kLess {
                    self.lp.col_lower_[col] = value;
                }
                if op.kind != kGreater {
                    self.lp.col_upper_[col] = value;
                }
            } else {
                return Err(self.expected(
                    op,
                    "`free` or a comparison",
                    "expected `free`, `<=`, `>=`, or `=`",
                    "",
                ));
            }
        } else {
            if !t.is_sign() && t.kind != kNumber && !infinity {
                return Err(self.expected(t, "a bound", "expected a variable or a number", ""));
            }
            let value = self.parse_number("expected a number")?;
            let op = self.lexer.peek(0)?;
            if !op.is_comparison() {
                return Err(self.expected(op, "a comparison", "expected `<=`, `>=`, or `=`", ""));
            }
            self.lexer.next()?;
            let col = self.parse_variable("expected a variable")?;
            let op2 = self.lexer.peek(0)?;
            if op2.is_comparison() {
                if op.kind == kEqual {
                    return Err(op
                        .diagnostic(
                            "a bound on both sides of a variable cannot use `=`",
                            "expected `<=` or `>=`",
                            "",
                        )
                        .into());
                }
                if op.kind != op2.kind {
                    return Err(op2
                        .diagnostic(
                            "the comparisons in a bound on both sides of a variable must match",
                            if op.kind == kLess {
                                "expected `<=`"
                            } else {
                                "expected `>=`"
                            },
                            "",
                        )
                        .into());
                }
                self.lexer.next()?;
                let value2 = self.parse_number("expected the value of the bound")?;
                self.lp.col_lower_[col] = if op.kind == kLess { value } else { value2 };
                self.lp.col_upper_[col] = if op.kind == kLess { value2 } else { value };
            } else {
                if op.kind != kGreater {
                    self.lp.col_lower_[col] = value;
                }
                if op.kind != kLess {
                    self.lp.col_upper_[col] = value;
                }
            }
        }
        self.check_new_line(
            "expected the bound to end before this",
            "each bound must be on its own line",
        )
    }
    fn parse_variable_list(&mut self, section: Section) -> Parsed<()> {
        while !self.at_section_end()? {
            let col = self.parse_variable("expected a variable")?;
            let kind = &mut self.lp.integrality_[col];
            let semi = matches!(*kind, kSemiContinuous | kSemiInteger);
            let integer = matches!(*kind, kInteger | kSemiInteger);
            if section == kSemi {
                *kind = if integer {
                    kSemiInteger
                } else {
                    kSemiContinuous
                };
            } else {
                *kind = if semi { kSemiInteger } else { kInteger };
                if section == kBinary {
                    self.binary_cols.push(col);
                }
            }
            self.has_integrality = true;
        }
        Ok(())
    }
    fn finish(&mut self, log: &HighsLogOptions) {
        let lp = &mut self.lp;
        for &col in &self.binary_cols {
            if lp.col_upper_[col] == INF {
                lp.col_upper_[col] = 1.;
            }
        }
        if !self.has_integrality {
            lp.integrality_.clear();
        }
        if self.used_prefix && !self.prefix_ok {
            lp.row_names_.clear();
            highs_log_user(
                log,
                HighsLogType::kWarning,
                "Cannot create row name beginning \"HiGHS_R\" due to others with same prefix: row names cleared\n",
            );
        }
        lp.num_col_ = lp.col_names_.len() as HighsInt;
        lp.num_row_ = lp.row_lower_.len() as HighsInt;
        lp.set_matrix_dimensions();
        lp.a_matrix_.ensure_colwise();
        // Preserve the C++ tie order when summing repeated Hessian entries.
        let entries = &mut self.hessian_entries;
        crate::util::std_algo::sort_by(entries, |a, b| (a.0, a.1) < (b.0, b.1));
        let q = &mut self.hessian;
        q.clear();
        q.start_.clear();
        let mut i = 0;
        while i < entries.len() {
            let (col, row, _) = entries[i];
            let mut value = 0.;
            while i < entries.len() && entries[i].0 == col && entries[i].1 == row {
                value += entries[i].2;
                i += 1;
            }
            if value == 0. {
                continue;
            }
            while q.start_.len() <= col {
                q.start_.push(q.index_.len() as HighsInt);
            }
            q.index_.push(row as HighsInt);
            q.value_.push(value);
        }
        if q.index_.is_empty() {
            q.clear();
        } else {
            q.dim_ = lp.num_col_;
            q.start_
                .resize(lp.num_col_ as usize + 1, q.index_.len() as HighsInt);
            q.format_ = HessianFormat::kSquare;
        }
    }
}

pub fn read_lp_file(
    log: &HighsLogOptions,
    filename: &str,
    model: &mut HighsModel,
) -> FilereaderRetcode {
    let io_error = |e: io::Error| {
        highs_log_user(
            log,
            HighsLogType::kError,
            &format!("Error reading {filename}: {e}\n"),
        );
        kParserError
    };
    let input = match open_input(filename) {
        Ok(file) => file,
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied
            ) =>
        {
            return kFileNotFound;
        }
        Err(e) => return io_error(e),
    };
    let mut parser = Parser::new(input, model);
    match parser.parse() {
        Err(ParseError::Syntax(d)) => {
            drop(parser);
            render_diagnostics(log, HighsLogType::kError, filename, &[*d]);
            return kParserError;
        }
        Err(ParseError::Io(e)) => return io_error(e),
        Ok(()) => {}
    }
    parser.finish(log);
    drop(parser.lexer);
    render_diagnostics(log, HighsLogType::kWarning, filename, &parser.warnings);
    if parser.num_warnings > kMaxWarnings {
        let n = parser.num_warnings - kMaxWarnings;
        let suffix = if n == 1 { " was" } else { "s were" };
        highs_log_user(
            log,
            HighsLogType::kWarning,
            &format!("{n} more warning{suffix} not shown\n"),
        );
    }
    if parser.num_warnings == 0 {
        kOk
    } else {
        kWarning
    }
}
