//! CLI argument parsing and multi-format rendering (`md`, `csv`, `json`, `jsonl`, `sql`).
//!
//! Also handles schema validation for `llama-bench` and `flm bench batched` (`docs/design/llama_cpp_parity_ecosystem.md` §8.3, `L146.B.1`).

use std::{
    fmt::Write as _,
    path::{Path, PathBuf},
};

use flm_common::{Error, Result};

use super::{
    BatchedBenchCliArgs, COL_BACKEND, COL_MODEL, COL_MPR_ID, DEFAULT_BATCHED_NPL,
    DEFAULT_BATCHED_NPP, DEFAULT_BATCHED_NTG, DEFAULT_LLAMA_BENCH_DEPTH, DEFAULT_LLAMA_BENCH_PP,
    DEFAULT_LLAMA_BENCH_REPS, DEFAULT_LLAMA_BENCH_TG, LlamaBenchCellValue, LlamaBenchCliArgs,
    LlamaBenchOutputFormat, LlamaBenchRow, LlamaBenchSchemaKind, PromptGenPair, SQL_TABLE_NAME,
};

/// `llama-bench`-compatible sweep flags accepted by `flm bench` (`§8.3`, `L146.B.1`).
///
/// Values stay raw strings here; [`parse_llama_bench_cli_args`] validates them, so `flm bench`
/// and `llama-bench` share one parser and one set of error messages.
#[derive(Debug, Clone, Default, clap::Args)]
pub struct LlamaBenchFlags {
    /// Prompt lengths to sweep (`llama-bench -p`, e.g. `128,512`).
    #[arg(long)]
    pub pp: Option<String>,
    /// Generation lengths to sweep (`llama-bench -n`, e.g. `128`).
    #[arg(long)]
    pub tg: Option<String>,
    /// Prompt+generation pairs (`llama-bench -pg`, e.g. `512,128`).
    #[arg(long)]
    pub pg: Option<String>,
    /// KV depths to prefill before each test (`llama-bench -d`, e.g. `0,4096`).
    #[arg(long, alias = "n-depth")]
    pub depth: Option<String>,
    /// Repetitions per test (`llama-bench -r`).
    #[arg(long)]
    pub reps: Option<String>,
    /// Output format (`md`, `csv`, `json`, `jsonl`, `sql`).
    #[arg(long)]
    pub output: Option<String>,
    /// Batched-bench prompt lengths (`llama-batched-bench -npp`).
    #[arg(long)]
    pub npp: Option<String>,
    /// Batched-bench generation lengths (`llama-batched-bench -ntg`).
    #[arg(long)]
    pub ntg: Option<String>,
    /// Batched-bench parallel sequence counts (`llama-batched-bench -npl`).
    #[arg(long)]
    pub npl: Option<String>,
    /// Model path when the positional argument names the `batched` sweep.
    #[arg(long)]
    pub model: Option<PathBuf>,
}

impl LlamaBenchFlags {
    /// Re-assembles the flags as the argument list [`parse_llama_bench_cli_args`] consumes.
    #[must_use]
    pub fn to_raw_args(&self, positional: Option<&Path>) -> Vec<String> {
        let mut raw = vec![BENCH_COMMAND_TOKEN.to_owned()];
        if let Some(positional) = positional {
            raw.push(positional.display().to_string());
        }
        let model = self.model.as_ref().map(|path| path.display().to_string());
        let flags = [
            ("--pp", self.pp.as_ref()),
            ("--tg", self.tg.as_ref()),
            ("--pg", self.pg.as_ref()),
            ("--depth", self.depth.as_ref()),
            ("--reps", self.reps.as_ref()),
            ("--output", self.output.as_ref()),
            ("--npp", self.npp.as_ref()),
            ("--ntg", self.ntg.as_ref()),
            ("--npl", self.npl.as_ref()),
            ("--model", model.as_ref()),
        ];
        for (flag, value) in flags {
            if let Some(value) = value {
                raw.push(flag.to_owned());
                raw.push(value.clone());
            }
        }
        raw
    }
}

/// Subcommand token that anchors [`parse_llama_bench_cli_args`].
const BENCH_COMMAND_TOKEN: &str = "bench";

/// Parse a comma-separated list of `usize` values (e.g. `"128,512"` or `"0,4096"`).
///
/// # Errors
/// Returns [`Error::Config`] if `raw` is empty or any element fails to parse.
pub fn parse_usize_csv(raw: &str, flag_name: &str) -> Result<Vec<usize>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(Error::Config(format!("{flag_name} list cannot be empty")));
    }
    let mut out = Vec::new();
    for token in trimmed.split(',') {
        let item = token.trim();
        if item.is_empty() {
            return Err(Error::Config(format!(
                "empty element in {flag_name} list '{raw}'"
            )));
        }
        let parsed = item.parse::<usize>().map_err(|err| {
            Error::Config(format!("invalid integer '{item}' in {flag_name}: {err}"))
        })?;
        out.push(parsed);
    }
    Ok(out)
}

/// Parse `--pg N,M` pairs (supports `"512,128"` or semicolon-delimited `"512,128;256,64"`).
///
/// # Errors
/// Returns [`Error::Config`] if any pair is not formatted as `N,M`.
pub fn parse_pg_pairs(raw: &str) -> Result<Vec<PromptGenPair>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(Error::Config("--pg argument cannot be empty".to_owned()));
    }
    let mut pairs = Vec::new();
    for segment in trimmed.split(';') {
        let part = segment.trim();
        if part.is_empty() {
            continue;
        }
        let (pp_str, tg_str) = part.split_once(',').ok_or_else(|| {
            Error::Config(format!(
                "invalid --pg value '{part}'; expected 'N,M' pair such as '512,128'"
            ))
        })?;
        let n_prompt = pp_str.trim().parse::<usize>().map_err(|err| {
            Error::Config(format!("invalid prompt length in --pg '{part}': {err}"))
        })?;
        let n_gen = tg_str.trim().parse::<usize>().map_err(|err| {
            Error::Config(format!("invalid generation length in --pg '{part}': {err}"))
        })?;
        pairs.push(PromptGenPair { n_prompt, n_gen });
    }
    if pairs.is_empty() {
        return Err(Error::Config("--pg produced no (N,M) pairs".to_owned()));
    }
    Ok(pairs)
}

/// Parse `flm bench` CLI arguments when `llama-bench` flags (`--pp`, `--tg`, `--pg`, `--depth`,
/// `--reps`, `--output`) or `flm bench batched` (`--npp`, `--ntg`, `--npl`) are present.
///
/// Returns `Ok(None)` when the invocation uses the legacy `flm bench` interface.
///
/// # Errors
/// Returns [`Error::Config`] if any flag value is invalid or `<MODEL_DIR>` is missing.
pub fn parse_llama_bench_cli_args<I, S>(
    raw_args: I,
    fallback_model_dir: Option<&Path>,
    json_flag: bool,
) -> Result<Option<LlamaBenchCliArgs>>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let tokens: Vec<String> = raw_args
        .into_iter()
        .map(|item| item.as_ref().to_owned())
        .collect();
    let Some(bench_idx) = tokens.iter().position(|tok| tok == "bench") else {
        return Ok(None);
    };
    let tail = tokens.get(bench_idx.saturating_add(1)..).unwrap_or(&[]);
    if tail
        .first()
        .is_some_and(|sub| sub == "moe-prefetch" || sub == "browser")
    {
        return Ok(None);
    }

    let mut state = CliParseState::default();
    let mut cursor = 0usize;
    while cursor < tail.len() {
        let Some(arg) = tail.get(cursor) else {
            break;
        };
        let next_arg = tail.get(cursor.saturating_add(1)).map(String::as_str);
        let consumed = state.consume_token(cursor, arg, next_arg)?;
        cursor = cursor.saturating_add(consumed);
    }

    if !state.matched {
        return Ok(None);
    }

    state.into_cli_args(fallback_model_dir, json_flag).map(Some)
}

#[derive(Default)]
struct CliParseState {
    matched: bool,
    is_batched: bool,
    model_dir: Option<PathBuf>,
    pp: Vec<usize>,
    tg: Vec<usize>,
    pg: Vec<PromptGenPair>,
    depth: Vec<usize>,
    npp: Vec<usize>,
    ntg: Vec<usize>,
    npl: Vec<usize>,
    reps: Option<usize>,
    output: Option<LlamaBenchOutputFormat>,
}

impl CliParseState {
    fn into_cli_args(
        mut self,
        fallback_model_dir: Option<&Path>,
        json_flag: bool,
    ) -> Result<LlamaBenchCliArgs> {
        let resolved_model_dir = self
            .model_dir
            .or_else(|| fallback_model_dir.map(Path::to_path_buf))
            .ok_or_else(|| {
                Error::Config(
                    "missing <MODEL_DIR> for `flm bench` (pass `<MODEL_DIR>` or `--model <DIR>`)"
                        .to_owned(),
                )
            })?;

        let resolved_depth = if self.depth.is_empty() {
            vec![DEFAULT_LLAMA_BENCH_DEPTH]
        } else {
            self.depth
        };
        let resolved_output = self.output.unwrap_or(if json_flag {
            LlamaBenchOutputFormat::Json
        } else {
            LlamaBenchOutputFormat::Md
        });

        let batched = if self.is_batched {
            Some(BatchedBenchCliArgs {
                npp: if self.npp.is_empty() {
                    vec![DEFAULT_BATCHED_NPP]
                } else {
                    self.npp
                },
                ntg: if self.ntg.is_empty() {
                    vec![DEFAULT_BATCHED_NTG]
                } else {
                    self.ntg
                },
                npl: if self.npl.is_empty() {
                    vec![DEFAULT_BATCHED_NPL]
                } else {
                    self.npl
                },
            })
        } else {
            None
        };

        if !self.is_batched && self.pp.is_empty() && self.tg.is_empty() && self.pg.is_empty() {
            self.pp.push(DEFAULT_LLAMA_BENCH_PP);
            self.tg.push(DEFAULT_LLAMA_BENCH_TG);
        }

        Ok(LlamaBenchCliArgs {
            model_dir: resolved_model_dir,
            pp: self.pp,
            tg: self.tg,
            pg: self.pg,
            depth: resolved_depth,
            reps: self.reps.unwrap_or(if self.is_batched {
                1
            } else {
                DEFAULT_LLAMA_BENCH_REPS
            }),
            output: resolved_output,
            batched,
        })
    }

    fn require_next<'a>(flag: &str, next_arg: Option<&'a str>) -> Result<&'a str> {
        next_arg.ok_or_else(|| Error::Config(format!("missing value for {flag}")))
    }

    fn consume_token(&mut self, idx: usize, arg: &str, next_arg: Option<&str>) -> Result<usize> {
        if arg == "batched" && idx == 0 {
            self.matched = true;
            self.is_batched = true;
            return Ok(1);
        }
        if let Some((flag, inline_val)) = arg.split_once('=') {
            return self.consume_flag_value(flag, inline_val).map(|()| 1);
        }
        match arg {
            "--pp" | "-p" | "--tg" | "-n" | "--pg" | "--depth" | "--n-depth" | "-d" | "--reps"
            | "-r" | "--output" | "-o" | "--npp" | "--ntg" | "--npl" | "--model" | "-m" => {
                let val = Self::require_next(arg, next_arg)?;
                self.consume_flag_value(arg, val)?;
                Ok(2)
            }
            "--arch" | "--backend" | "--slots" | "--threads" | "-t" | "--stream-mode"
            | "--prompt" | "--tokens" | "--baseline" | "--output-markdown" => Ok(2),
            _ if !arg.starts_with('-') && self.model_dir.is_none() => {
                self.model_dir = Some(PathBuf::from(arg));
                Ok(1)
            }
            _ => Ok(1),
        }
    }

    fn consume_flag_value(&mut self, flag: &str, val: &str) -> Result<()> {
        match flag {
            "--pp" | "-p" => {
                self.matched = true;
                self.pp.extend(parse_usize_csv(val, "--pp")?);
            }
            "--tg" | "-n" => {
                self.matched = true;
                self.tg.extend(parse_usize_csv(val, "--tg")?);
            }
            "--pg" => {
                self.matched = true;
                self.pg.extend(parse_pg_pairs(val)?);
            }
            "--depth" | "--n-depth" | "-d" => {
                self.matched = true;
                self.depth.extend(parse_usize_csv(val, "--depth")?);
            }
            "--reps" | "-r" => {
                self.matched = true;
                let parsed = val
                    .parse::<usize>()
                    .map_err(|err| Error::Config(format!("invalid --reps integer: {err}")))?;
                if parsed == 0 {
                    return Err(Error::Config("--reps must be >= 1".to_owned()));
                }
                self.reps = Some(parsed);
            }
            "--output" | "-o" => {
                self.matched = true;
                self.output = Some(val.parse::<LlamaBenchOutputFormat>()?);
            }
            "--npp" => {
                self.matched = true;
                self.is_batched = true;
                self.npp.extend(parse_usize_csv(val, "--npp")?);
            }
            "--ntg" => {
                self.matched = true;
                self.is_batched = true;
                self.ntg.extend(parse_usize_csv(val, "--ntg")?);
            }
            "--npl" => {
                self.matched = true;
                self.is_batched = true;
                let list = parse_usize_csv(val, "--npl")?;
                if list.contains(&0) {
                    return Err(Error::Config("--npl values must be >= 1".to_owned()));
                }
                self.npl.extend(list);
            }
            "--model" | "-m" => {
                self.model_dir = Some(PathBuf::from(val));
            }
            _ => {}
        }
        Ok(())
    }
}

/// Format a slice of [`LlamaBenchRow`] items into `md`, `csv`, `json`, `jsonl`, or `sql` (`L146.B.1`).
///
/// # Errors
/// Returns [`Error::Config`] if serialization fails.
pub fn format_llama_bench_rows(
    rows: &[LlamaBenchRow],
    format: LlamaBenchOutputFormat,
    schema_kind: LlamaBenchSchemaKind,
) -> Result<String> {
    let header_cols: Vec<&'static str> = match rows.first() {
        Some(first) => first
            .column_entries(schema_kind)
            .into_iter()
            .map(|(col, _)| col)
            .collect(),
        None => schema_kind.required_columns().to_vec(),
    };
    match format {
        LlamaBenchOutputFormat::Md => Ok(format_markdown_rows(rows, &header_cols, schema_kind)),
        LlamaBenchOutputFormat::Csv => Ok(format_csv_rows(rows, &header_cols, schema_kind)),
        LlamaBenchOutputFormat::Json => format_json_rows(rows, schema_kind),
        LlamaBenchOutputFormat::Jsonl => format_jsonl_rows(rows, schema_kind),
        LlamaBenchOutputFormat::Sql => Ok(format_sql_rows(rows, &header_cols, schema_kind)),
    }
}

fn format_markdown_rows(
    rows: &[LlamaBenchRow],
    header_cols: &[&'static str],
    schema_kind: LlamaBenchSchemaKind,
) -> String {
    let mut out = String::new();
    out.push_str("| ");
    out.push_str(&header_cols.join(" | "));
    out.push_str(" |\n|");
    for &col in header_cols {
        if col == COL_MODEL || col == COL_BACKEND || col == COL_MPR_ID {
            out.push_str(" --- |");
        } else {
            out.push_str(" ---: |");
        }
    }
    out.push('\n');
    for row in rows {
        out.push_str("| ");
        let cells: Vec<String> = row
            .column_entries(schema_kind)
            .into_iter()
            .map(|(_, val)| match val {
                LlamaBenchCellValue::Text(text) => text.replace('|', "\\|"),
                LlamaBenchCellValue::UInt(num) => num.to_string(),
                LlamaBenchCellValue::Float(flt) => format!("{flt:.2}"),
            })
            .collect();
        out.push_str(&cells.join(" | "));
        out.push_str(" |\n");
    }
    out
}

fn format_csv_rows(
    rows: &[LlamaBenchRow],
    header_cols: &[&'static str],
    schema_kind: LlamaBenchSchemaKind,
) -> String {
    let mut out = String::new();
    out.push_str(&header_cols.join(","));
    out.push('\n');
    for row in rows {
        let cells: Vec<String> = row
            .column_entries(schema_kind)
            .into_iter()
            .map(|(_, val)| match val {
                LlamaBenchCellValue::Text(text) => csv_escape(&text),
                LlamaBenchCellValue::UInt(num) => num.to_string(),
                LlamaBenchCellValue::Float(flt) => format!("{flt:.6}"),
            })
            .collect();
        out.push_str(&cells.join(","));
        out.push('\n');
    }
    out
}

fn format_json_rows(rows: &[LlamaBenchRow], schema_kind: LlamaBenchSchemaKind) -> Result<String> {
    let mut items = Vec::with_capacity(rows.len());
    for row in rows {
        items.push(serde_json::Value::Object(row_to_json_map(row, schema_kind)));
    }
    serde_json::to_string_pretty(&items)
        .map_err(|err| Error::Config(format!("failed to serialize llama-bench JSON: {err}")))
}

fn format_jsonl_rows(rows: &[LlamaBenchRow], schema_kind: LlamaBenchSchemaKind) -> Result<String> {
    let mut out = String::new();
    for row in rows {
        let obj = serde_json::Value::Object(row_to_json_map(row, schema_kind));
        let line = serde_json::to_string(&obj).map_err(|err| {
            Error::Config(format!("failed to serialize llama-bench JSONL row: {err}"))
        })?;
        out.push_str(&line);
        out.push('\n');
    }
    Ok(out)
}

fn format_sql_rows(
    rows: &[LlamaBenchRow],
    header_cols: &[&'static str],
    schema_kind: LlamaBenchSchemaKind,
) -> String {
    let mut out = String::new();
    let col_defs: Vec<String> = match rows.first() {
        Some(first) => first
            .column_entries(schema_kind)
            .into_iter()
            .map(|(col, val)| {
                let sql_type = match val {
                    LlamaBenchCellValue::Text(_) => "TEXT",
                    LlamaBenchCellValue::UInt(_) => "INTEGER",
                    LlamaBenchCellValue::Float(_) => "REAL",
                };
                format!("{col} {sql_type}")
            })
            .collect(),
        None => header_cols
            .iter()
            .map(|col| format!("{col} TEXT"))
            .collect(),
    };
    if let Err(err) = writeln!(
        out,
        "CREATE TABLE IF NOT EXISTS {SQL_TABLE_NAME} ({});",
        col_defs.join(", ")
    ) {
        tracing::debug!(error = %err, "formatting SQL CREATE TABLE failed");
    }
    let col_names = header_cols.join(", ");
    for row in rows {
        let values: Vec<String> = row
            .column_entries(schema_kind)
            .into_iter()
            .map(|(_, val)| match val {
                LlamaBenchCellValue::Text(text) => format!("'{}'", text.replace('\'', "''")),
                LlamaBenchCellValue::UInt(num) => num.to_string(),
                LlamaBenchCellValue::Float(flt) => format!("{flt:.6}"),
            })
            .collect();
        if let Err(err) = writeln!(
            out,
            "INSERT INTO {SQL_TABLE_NAME} ({col_names}) VALUES ({});",
            values.join(", ")
        ) {
            tracing::debug!(error = %err, "formatting SQL INSERT failed");
        }
    }
    out
}

fn csv_escape(input: &str) -> String {
    if input.contains(',') || input.contains('"') || input.contains('\n') {
        format!("\"{}\"", input.replace('"', "\"\""))
    } else {
        input.to_owned()
    }
}

fn row_to_json_map(
    row: &LlamaBenchRow,
    schema_kind: LlamaBenchSchemaKind,
) -> serde_json::Map<String, serde_json::Value> {
    let mut map = serde_json::Map::new();
    for (col, val) in row.column_entries(schema_kind) {
        let json_val = match val {
            LlamaBenchCellValue::Text(text) => serde_json::Value::String(text),
            LlamaBenchCellValue::UInt(num) => {
                serde_json::Value::Number(serde_json::Number::from(num))
            }
            LlamaBenchCellValue::Float(flt) => serde_json::Number::from_f64(flt)
                .map_or(serde_json::Value::Null, serde_json::Value::Number),
        };
        map.insert(col.to_owned(), json_val);
    }
    map
}

/// Validate that a rendered `llama-bench` output string carries all required columns for `schema_kind` (`L146.B.1`).
///
/// # Errors
/// Returns [`Error::Config`] naming any missing column or structural error.
pub fn validate_llama_bench_output_schema(
    rendered: &str,
    format: LlamaBenchOutputFormat,
    schema_kind: LlamaBenchSchemaKind,
) -> Result<()> {
    let required = schema_kind.required_columns();
    match format {
        LlamaBenchOutputFormat::Md => validate_markdown_schema(rendered, required),
        LlamaBenchOutputFormat::Csv => validate_csv_schema(rendered, required),
        LlamaBenchOutputFormat::Json => validate_json_schema(rendered, required),
        LlamaBenchOutputFormat::Jsonl => validate_jsonl_schema(rendered, required),
        LlamaBenchOutputFormat::Sql => validate_sql_schema(rendered, required),
    }
}

fn split_unescaped_pipes(line: &str) -> Vec<String> {
    let trimmed = line.trim();
    let without_leading = trimmed.strip_prefix('|').unwrap_or(trimmed);
    let inner = if without_leading.ends_with('|') && !without_leading.ends_with("\\|") {
        &without_leading[..without_leading.len() - 1]
    } else {
        without_leading
    };
    let mut cells = Vec::new();
    let mut current = String::new();
    let mut chars = inner.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' && chars.peek() == Some(&'|') {
            if let Some(escaped_pipe) = chars.next() {
                current.push(escaped_pipe);
            }
        } else if ch == '|' {
            cells.push(current.trim().to_owned());
            current.clear();
        } else {
            current.push(ch);
        }
    }
    cells.push(current.trim().to_owned());
    cells
}

fn validate_markdown_schema(rendered: &str, required: &[&str]) -> Result<()> {
    let mut lines = rendered.lines().filter(|line| !line.trim().is_empty());
    let header_line = lines
        .next()
        .ok_or_else(|| Error::Config("markdown output missing header line".to_owned()))?;
    let sep_line = lines
        .next()
        .ok_or_else(|| Error::Config("markdown output missing separator line".to_owned()))?;
    if !sep_line.contains('-') {
        return Err(Error::Config(
            "markdown separator line missing '-' delimiter".to_owned(),
        ));
    }
    let cols = split_unescaped_pipes(header_line);
    for &req in required {
        if !cols.iter().any(|c| c == req) {
            return Err(Error::Config(format!(
                "markdown header missing required column '{req}'; found {cols:?}"
            )));
        }
    }
    let mut data_rows = 0usize;
    for line in lines {
        let cells = split_unescaped_pipes(line);
        if cells.len() != cols.len() {
            return Err(Error::Config(format!(
                "markdown row cell count ({}) != header column count ({})",
                cells.len(),
                cols.len()
            )));
        }
        data_rows = data_rows.saturating_add(1);
    }
    if data_rows == 0 {
        return Err(Error::Config("markdown output has 0 data rows".to_owned()));
    }
    Ok(())
}

fn parse_csv_line(line: &str) -> Result<Vec<String>> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    if let Some(escaped_quote) = chars.next() {
                        current.push(escaped_quote);
                    }
                } else {
                    in_quotes = false;
                }
            } else {
                current.push(ch);
            }
        } else if ch == '"' {
            in_quotes = true;
        } else if ch == ',' {
            fields.push(current.trim().to_owned());
            current.clear();
        } else {
            current.push(ch);
        }
    }
    if in_quotes {
        return Err(Error::Config(format!(
            "unclosed double quote in CSV line: {line}"
        )));
    }
    fields.push(current.trim().to_owned());
    Ok(fields)
}

fn validate_csv_schema(rendered: &str, required: &[&str]) -> Result<()> {
    let mut lines = rendered.lines().filter(|line| !line.trim().is_empty());
    let header_line = lines
        .next()
        .ok_or_else(|| Error::Config("csv output missing header line".to_owned()))?;
    let cols = parse_csv_line(header_line)?;
    for &req in required {
        if !cols.iter().any(|c| c == req) {
            return Err(Error::Config(format!(
                "csv header missing required column '{req}'; found {cols:?}"
            )));
        }
    }
    let mut data_rows = 0usize;
    for line in lines {
        let fields = parse_csv_line(line)?;
        if fields.len() != cols.len() {
            return Err(Error::Config(format!(
                "csv row field count ({}) != header column count ({})",
                fields.len(),
                cols.len()
            )));
        }
        data_rows = data_rows.saturating_add(1);
    }
    if data_rows == 0 {
        return Err(Error::Config("csv output has 0 data rows".to_owned()));
    }
    Ok(())
}

fn validate_json_schema(rendered: &str, required: &[&str]) -> Result<()> {
    let parsed: Vec<serde_json::Value> = serde_json::from_str(rendered)
        .map_err(|err| Error::Config(format!("invalid JSON array output: {err}")))?;
    if parsed.is_empty() {
        return Err(Error::Config(
            "JSON array output contains 0 rows".to_owned(),
        ));
    }
    for (idx, item) in parsed.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| Error::Config(format!("JSON item {idx} is not an object")))?;
        for &req in required {
            if !obj.contains_key(req) {
                return Err(Error::Config(format!(
                    "JSON row {idx} missing required column '{req}'"
                )));
            }
        }
    }
    Ok(())
}

fn validate_jsonl_schema(rendered: &str, required: &[&str]) -> Result<()> {
    let lines: Vec<&str> = rendered
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    if lines.is_empty() {
        return Err(Error::Config("JSONL output contains 0 lines".to_owned()));
    }
    for (idx, line) in lines.iter().enumerate() {
        let parsed: serde_json::Value = serde_json::from_str(line)
            .map_err(|err| Error::Config(format!("invalid JSONL line {idx}: {err}")))?;
        let obj = parsed
            .as_object()
            .ok_or_else(|| Error::Config(format!("JSONL line {idx} is not an object")))?;
        for &req in required {
            if !obj.contains_key(req) {
                return Err(Error::Config(format!(
                    "JSONL line {idx} missing required column '{req}'"
                )));
            }
        }
    }
    Ok(())
}

fn validate_sql_schema(rendered: &str, required: &[&str]) -> Result<()> {
    let lines: Vec<&str> = rendered
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    let create_stmt = lines
        .first()
        .copied()
        .ok_or_else(|| Error::Config("SQL output missing CREATE TABLE line".to_owned()))?;
    let (_, after_open) = create_stmt
        .split_once('(')
        .ok_or_else(|| Error::Config("SQL CREATE TABLE missing '('".to_owned()))?;
    let (defs_str, _) = after_open
        .rsplit_once(')')
        .ok_or_else(|| Error::Config("SQL CREATE TABLE missing ')'".to_owned()))?;
    let create_cols: Vec<&str> = defs_str
        .split(',')
        .filter_map(|def| def.split_whitespace().next())
        .collect();
    for &req in required {
        if !create_cols.contains(&req) {
            return Err(Error::Config(format!(
                "SQL CREATE TABLE missing required column '{req}'; found {create_cols:?}"
            )));
        }
    }
    let inserts: Vec<&&str> = lines
        .iter()
        .skip(1)
        .filter(|line| line.starts_with("INSERT INTO"))
        .collect();
    if inserts.is_empty() {
        return Err(Error::Config(
            "SQL output contains 0 INSERT INTO statements".to_owned(),
        ));
    }
    for (idx, stmt) in inserts.iter().enumerate() {
        let (_, after_into) = stmt
            .split_once('(')
            .ok_or_else(|| Error::Config(format!("SQL INSERT {idx} missing '('")))?;
        let (cols_part, _) = after_into
            .split_once(')')
            .ok_or_else(|| Error::Config(format!("SQL INSERT {idx} missing ')'")))?;
        let ins_cols: Vec<&str> = cols_part.split(',').map(str::trim).collect();
        for &req in required {
            if !ins_cols.contains(&req) {
                return Err(Error::Config(format!(
                    "SQL INSERT {idx} missing required column '{req}'; found {ins_cols:?}"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_csv_and_markdown_schema_with_commas_and_pipes() {
        let rows = vec![LlamaBenchRow {
            model: "qwen3.5,4b|variant".to_owned(),
            size: 1024,
            params: 512,
            backend: "cpu,scalar".to_owned(),
            threads: 4,
            n_prompt: 128,
            n_gen: 64,
            n_depth: 0,
            n_pl: None,
            avg_ts: 42.5,
            stddev_ts: 1.2,
            mpr_id: "mpr-123".to_owned(),
        }];
        let csv = format_llama_bench_rows(
            &rows,
            LlamaBenchOutputFormat::Csv,
            LlamaBenchSchemaKind::Standard,
        )
        .expect("format csv");
        validate_llama_bench_output_schema(
            &csv,
            LlamaBenchOutputFormat::Csv,
            LlamaBenchSchemaKind::Standard,
        )
        .expect("validate csv schema");

        let md = format_llama_bench_rows(
            &rows,
            LlamaBenchOutputFormat::Md,
            LlamaBenchSchemaKind::Standard,
        )
        .expect("format md");
        validate_llama_bench_output_schema(
            &md,
            LlamaBenchOutputFormat::Md,
            LlamaBenchSchemaKind::Standard,
        )
        .expect("validate md schema");
    }
}
