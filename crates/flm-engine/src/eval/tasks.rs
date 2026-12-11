//! Downstream task evaluation harness (`flm eval --task hellaswag|winogrande|multiple-choice --tasks-file FILE [--tasks N]`, `L146.A.2`).
//!
//! Reads upstream `llama-perplexity` and standard JSONL/TSV task data formats for:
//! - `hellaswag`: commonsense NLI ending completion scored by byte/character-length-normalized log-probability.
//! - `winogrande`: coreference resolution (`_` blank fill) scored by normalized log-probability of `option + suffix` conditioned on `prefix`.
//! - `multiple-choice`: question answering (`ARC`, `TruthfulQA`, general multiple-choice) scored by byte/character-length-normalized log-probability.

use std::path::Path;

use flm_common::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Engine, decode::decode_step, eval::perplexity::negative_log_likelihood_f64};

const MIN_CHOICES_PER_ITEM: usize = 2;
const HELLASWAG_TXT_LINES_PER_ITEM: usize = 6;
const HELLASWAG_TXT_CHOICE_COUNT: usize = 4;

/// Downstream evaluation task kind (`L146.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EvalTaskKind {
    /// `HellaSwag` ending completion (`--task hellaswag`).
    #[serde(rename = "hellaswag")]
    HellaSwag,
    /// `WinoGrande` pronoun/coreference resolution (`--task winogrande`).
    #[serde(rename = "winogrande")]
    WinoGrande,
    /// General multiple-choice evaluation (`--task multiple-choice`).
    #[serde(rename = "multiple-choice")]
    MultipleChoice,
}

impl EvalTaskKind {
    /// Parse a CLI `--task` specifier (`hellaswag`, `winogrande`, or `multiple-choice`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `raw` does not match a supported task kind.
    pub fn parse_cli_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "hellaswag" | "hellaswag-score" | "hs" => Ok(Self::HellaSwag),
            "winogrande" | "winogrande-score" | "wg" => Ok(Self::WinoGrande),
            "multiple-choice" | "multiple_choice" | "mc" | "arc" | "truthfulqa" => {
                Ok(Self::MultipleChoice)
            }
            other => Err(Error::Config(format!(
                "unsupported eval `--task '{other}'`: expected 'hellaswag', 'winogrande', or 'multiple-choice'"
            ))),
        }
    }

    /// Canonical CLI identifier string for this task kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HellaSwag => "hellaswag",
            Self::WinoGrande => "winogrande",
            Self::MultipleChoice => "multiple-choice",
        }
    }
}

impl std::fmt::Display for EvalTaskKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Normalization denominator policy for candidate continuation log-probabilities (`L146.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskLengthNorm {
    /// Divide summed log-probability by candidate character/byte length (`hellaswag`, `multiple-choice`).
    CharLength,
    /// Divide summed log-probability by candidate token count (`winogrande`).
    TokenCount,
}

/// A single parsed evaluation item for `hellaswag`, `winogrande`, or `multiple-choice` (`L146.A.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalTaskItem {
    /// Shared context prefix preceding all candidate continuations.
    pub context: String,
    /// Candidate continuations (`endings` for `HellaSwag`, `option + suffix` for `WinoGrande`, `choices` for `MultipleChoice`).
    pub continuations: Vec<String>,
    /// Normalization lengths per candidate (character length when `norm_kind == CharLength`).
    pub norm_lengths: Vec<usize>,
    /// Normalization mode for this item.
    pub norm_kind: TaskLengthNorm,
    /// 0-indexed ground-truth gold answer (`0..continuations.len()`).
    pub gold_index: usize,
}

/// Per-item scoring details (`L146.A.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskItemResult {
    /// 0-based index of the item in the evaluated task set.
    pub item_index: usize,
    /// 0-based ground-truth gold choice index.
    pub gold_index: usize,
    /// 0-based model-selected choice index (`argmax_k normalized_scores[k]`).
    pub predicted_index: usize,
    /// Whether `predicted_index == gold_index`.
    pub correct: bool,
    /// Normalized log-probability score for each candidate choice.
    pub normalized_scores: Vec<f64>,
    /// Unnormalized summed log-probability across all tokens of each candidate choice.
    pub raw_logprob_sums: Vec<f64>,
    /// Number of continuation tokens scored for each candidate choice.
    pub continuation_token_counts: Vec<usize>,
}

/// Aggregated report for `flm eval --task <task> --tasks-file <file> [--tasks <N>]` (`L146.A.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskEvalReport {
    /// Task benchmark evaluated (`hellaswag`, `winogrande`, or `multiple-choice`).
    pub task: EvalTaskKind,
    /// Total number of task items evaluated.
    pub evaluated_tasks: usize,
    /// Number of items where `predicted_index == gold_index`.
    pub correct_tasks: usize,
    /// Accuracy in `[0.0, 1.0]` (`correct_tasks / evaluated_tasks`).
    pub accuracy: f64,
    /// Binomial standard error of accuracy $\sqrt{\text{acc}(1 - \text{acc}) / N}$.
    pub accuracy_std_err: f64,
    /// Detailed per-item results.
    pub items: Vec<TaskItemResult>,
}

fn usize_to_f64(n: usize) -> Result<f64> {
    let n_u32 = u32::try_from(n)
        .map_err(|err| Error::InvalidShape(format!("task count {n} exceeds u32::MAX: {err}")))?;
    Ok(f64::from(n_u32))
}

/// Tokenize a task context or continuation span into token IDs (`u32`).
///
/// Supports explicit whitespace-separated integer token IDs prefixed with `"tokens:"` (or all-numeric spans
/// with $\ge 2$ tokens) as well as raw natural-language text via `engine.tokenizer.encode`.
///
/// # Errors
/// Returns [`Error`] if tokenization fails or yields zero tokens.
pub fn tokenize_task_span(engine: &Engine, span: &str) -> Result<Vec<u32>> {
    let vocab_limit = u32::try_from(engine.model.config.vocab_size.max(1)).map_err(|err| {
        Error::InvalidShape(format!("vocab_size overflow in tokenize_task_span: {err}"))
    })?;
    let trimmed = span.trim();
    if trimmed.is_empty() {
        return Err(Error::Config(
            "task context or continuation span cannot be empty".to_owned(),
        ));
    }
    if let Some(rest) = trimmed.strip_prefix("tokens:") {
        let mut ids = Vec::new();
        for part in rest.split_whitespace() {
            let id = part.parse::<u32>().map_err(|err| {
                Error::Config(format!(
                    "invalid token ID '{part}' in 'tokens:' span: {err}"
                ))
            })?;
            ids.push(id % vocab_limit);
        }
        if ids.is_empty() {
            return Err(Error::Config(
                "'tokens:' span contained zero token IDs".to_owned(),
            ));
        }
        return Ok(ids);
    }

    let tokens = engine.tokenizer.encode(trimmed, false)?;
    if tokens.is_empty() {
        return Err(Error::Config("task span produced zero tokens".to_owned()));
    }
    Ok(tokens.into_iter().map(|t| t % vocab_limit).collect())
}

/// Score a single [`EvalTaskItem`] on `engine` by summing teacher-forced log-probabilities over all
/// continuation tokens of each candidate choice and normalizing per upstream rules (`L146.A.2`).
///
/// # Errors
/// Returns [`Error`] if the item has fewer than 2 choices, `gold_index` is out of bounds, or model execution fails.
pub fn score_task_item(
    engine: &mut Engine,
    item: &EvalTaskItem,
    item_index: usize,
) -> Result<TaskItemResult> {
    if item.continuations.len() < MIN_CHOICES_PER_ITEM {
        return Err(Error::Config(format!(
            "task item {item_index} must have at least {MIN_CHOICES_PER_ITEM} choices, got {}",
            item.continuations.len()
        )));
    }
    if item.gold_index >= item.continuations.len() {
        return Err(Error::Config(format!(
            "task item {item_index} gold_index {} out of bounds for {} choices",
            item.gold_index,
            item.continuations.len()
        )));
    }

    let ctx_tokens = tokenize_task_span(engine, &item.context)?;
    let vocab_size = engine.model.config.vocab_size;
    let mut logits = vec![0.0_f32; vocab_size];

    let mut normalized_scores = Vec::with_capacity(item.continuations.len());
    let mut raw_logprob_sums = Vec::with_capacity(item.continuations.len());
    let mut continuation_token_counts = Vec::with_capacity(item.continuations.len());

    for (choice_idx, continuation) in item.continuations.iter().enumerate() {
        let cont_tokens = tokenize_task_span(engine, continuation)?;
        let mut session = engine.create_session()?;

        for &ctx_tok in &ctx_tokens {
            decode_step(&engine.model, ctx_tok, &mut session, &mut logits)?;
        }

        let mut logprob_sum = 0.0_f64;
        let scored_len = cont_tokens.len();
        for step_idx in 0..scored_len {
            let target_tok = *cont_tokens.get(step_idx).ok_or_else(|| {
                Error::InvalidShape("continuation token index out of bounds".to_owned())
            })?;
            let nll = negative_log_likelihood_f64(&logits, target_tok as usize)?;
            logprob_sum -= nll;
            if step_idx.saturating_add(1) < scored_len {
                decode_step(&engine.model, target_tok, &mut session, &mut logits)?;
            }
        }

        let denom_usize = match item.norm_kind {
            TaskLengthNorm::CharLength => item
                .norm_lengths
                .get(choice_idx)
                .copied()
                .unwrap_or_else(|| continuation.chars().count())
                .max(1),
            TaskLengthNorm::TokenCount => scored_len.max(1),
        };
        let denom_f64 = usize_to_f64(denom_usize)?;
        let norm_score = logprob_sum / denom_f64;

        raw_logprob_sums.push(logprob_sum);
        normalized_scores.push(norm_score);
        continuation_token_counts.push(scored_len);
    }

    let mut predicted_index = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for (idx, &score) in normalized_scores.iter().enumerate() {
        if score > best_score {
            best_score = score;
            predicted_index = idx;
        }
    }

    Ok(TaskItemResult {
        item_index,
        gold_index: item.gold_index,
        predicted_index,
        correct: predicted_index == item.gold_index,
        normalized_scores,
        raw_logprob_sums,
        continuation_token_counts,
    })
}

/// Evaluate a slice of [`EvalTaskItem`]s (optionally capped at `max_tasks`) and return a [`TaskEvalReport`] (`L146.A.2`).
///
/// # Errors
/// Returns [`Error`] if `items` is empty, `max_tasks == Some(0)`, or scoring any item fails.
pub fn evaluate_task_items(
    engine: &mut Engine,
    task: EvalTaskKind,
    items: &[EvalTaskItem],
    max_tasks: Option<usize>,
) -> Result<TaskEvalReport> {
    if items.is_empty() {
        return Err(Error::Config(format!(
            "task evaluation for '{task}' received 0 task items"
        )));
    }
    let limit = match max_tasks {
        Some(0) => {
            return Err(Error::Config(
                "`--tasks` limit must be at least 1".to_owned(),
            ));
        }
        Some(n) => n.min(items.len()),
        None => items.len(),
    };
    let slice = items
        .get(0..limit)
        .ok_or_else(|| Error::InvalidShape("task slice out of bounds".to_owned()))?;

    let mut results = Vec::with_capacity(slice.len());
    let mut correct_tasks = 0usize;
    for (idx, item) in slice.iter().enumerate() {
        let res = score_task_item(engine, item, idx)?;
        if res.correct {
            correct_tasks = correct_tasks.saturating_add(1);
        }
        results.push(res);
    }

    let total_f64 = usize_to_f64(results.len())?;
    let correct_f64 = usize_to_f64(correct_tasks)?;
    let accuracy = correct_f64 / total_f64;
    let accuracy_std_err = ((accuracy * (1.0 - accuracy)).max(0.0) / total_f64).sqrt();

    Ok(TaskEvalReport {
        task,
        evaluated_tasks: results.len(),
        correct_tasks,
        accuracy,
        accuracy_std_err,
        items: results,
    })
}

/// Parse and evaluate a task file from disk (`L146.A.2`).
///
/// # Errors
/// Returns [`Error`] if reading, parsing, or scoring fails.
pub fn evaluate_task_file(
    engine: &mut Engine,
    task: EvalTaskKind,
    tasks_file: &Path,
    max_tasks: Option<usize>,
) -> Result<TaskEvalReport> {
    let items = parse_task_file(task, tasks_file)?;
    evaluate_task_items(engine, task, &items, max_tasks)
}

/// Parse a task dataset file (`hellaswag`, `winogrande`, or `multiple-choice`) from disk (`L146.A.2`).
///
/// # Errors
/// Returns [`Error`] if the file cannot be read or contains malformed task records.
pub fn parse_task_file(task: EvalTaskKind, path: &Path) -> Result<Vec<EvalTaskItem>> {
    let raw = std::fs::read_to_string(path).map_err(Error::Io)?;
    parse_task_items_str(task, &raw)
}

/// Parse task items from an in-memory string in JSONL, TSV, or `llama-perplexity` plain-text format (`L146.A.2`).
///
/// # Errors
/// Returns [`Error`] if the input is empty or fails validation for `task`.
pub fn parse_task_items_str(task: EvalTaskKind, raw: &str) -> Result<Vec<EvalTaskItem>> {
    let non_empty_lines: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    if non_empty_lines.is_empty() {
        return Err(Error::Config(format!("task dataset for '{task}' is empty")));
    }
    let first_line = *non_empty_lines
        .first()
        .ok_or_else(|| Error::Config("empty task lines".to_owned()))?;

    if first_line.starts_with('{') {
        let mut items = Vec::with_capacity(non_empty_lines.len());
        for (line_idx, line) in non_empty_lines.iter().enumerate() {
            let val: Value = serde_json::from_str(line).map_err(|err| {
                Error::Config(format!(
                    "invalid JSON on line {} of '{task}' task file: {err}",
                    line_idx.saturating_add(1)
                ))
            })?;
            let item = match task {
                EvalTaskKind::HellaSwag => parse_hellaswag_json(&val, line_idx)?,
                EvalTaskKind::WinoGrande => parse_winogrande_json(&val, line_idx)?,
                EvalTaskKind::MultipleChoice => parse_multiple_choice_json(&val, line_idx)?,
            };
            items.push(item);
        }
        return Ok(items);
    }

    match task {
        EvalTaskKind::HellaSwag => parse_hellaswag_text_or_tsv(&non_empty_lines),
        EvalTaskKind::WinoGrande => parse_winogrande_tsv(&non_empty_lines),
        EvalTaskKind::MultipleChoice => parse_multiple_choice_tsv(&non_empty_lines),
    }
}

fn parse_label_value(val: &Value, num_choices: usize, one_indexed_numeric: bool) -> Result<usize> {
    if let Some(n) = val.as_u64() {
        let idx = usize::try_from(n)
            .map_err(|err| Error::Config(format!("label index overflow: {err}")))?;
        let adjusted = if one_indexed_numeric && idx >= 1 && idx <= num_choices {
            idx.saturating_sub(1)
        } else {
            idx
        };
        if adjusted < num_choices {
            return Ok(adjusted);
        }
        return Err(Error::Config(format!(
            "gold label {idx} out of bounds for {num_choices} choices"
        )));
    }
    if let Some(s) = val.as_str() {
        return parse_label_str(s, num_choices, one_indexed_numeric);
    }
    Err(Error::Config(format!(
        "unsupported label field value: {val}"
    )))
}

fn parse_label_str(raw: &str, num_choices: usize, one_indexed_numeric: bool) -> Result<usize> {
    let trimmed = raw.trim();
    if !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit()) {
        let idx = trimmed
            .parse::<usize>()
            .map_err(|e| Error::Config(format!("invalid numeric gold label '{trimmed}': {e}")))?;
        let adjusted = if one_indexed_numeric && idx >= 1 && idx <= num_choices {
            idx.saturating_sub(1)
        } else {
            idx
        };
        if adjusted < num_choices {
            return Ok(adjusted);
        }
        return Err(Error::Config(format!(
            "gold label {idx} out of bounds for {num_choices} choices"
        )));
    }
    if trimmed.len() == 1
        && let Some(ch) = trimmed.chars().next()
    {
        let upper = ch.to_ascii_uppercase();
        if upper.is_ascii_uppercase() {
            let idx = (upper as usize).saturating_sub('A' as usize);
            if idx < num_choices {
                return Ok(idx);
            }
        }
    }
    Err(Error::Config(format!(
        "cannot parse gold label '{trimmed}' for {num_choices} choices"
    )))
}

fn extract_string_array(val: &Value, field_names: &[&str]) -> Option<Vec<String>> {
    for &name in field_names {
        if let Some(arr) = val.get(name).and_then(Value::as_array) {
            let mut out = Vec::with_capacity(arr.len());
            for elem in arr {
                if let Some(s) = elem.as_str() {
                    out.push(s.to_owned());
                } else if let Some(text) = elem.get("text").and_then(Value::as_str) {
                    out.push(text.to_owned());
                }
            }
            if !out.is_empty() {
                return Some(out);
            }
        }
        if let Some(obj) = val.get(name).and_then(Value::as_object)
            && let Some(arr) = obj.get("text").and_then(Value::as_array)
        {
            let out: Vec<String> = arr
                .iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect();
            if !out.is_empty() {
                return Some(out);
            }
        }
    }
    None
}

fn parse_hellaswag_json(val: &Value, line_idx: usize) -> Result<EvalTaskItem> {
    let raw_ctx = val
        .get("ctx")
        .or_else(|| val.get("context"))
        .or_else(|| val.get("query"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            Error::Config(format!(
                "HellaSwag JSONL item {line_idx} missing 'ctx' or 'context' string"
            ))
        })?;
    let context = match val.get("activity_label").and_then(Value::as_str) {
        Some(act) if !act.trim().is_empty() && !raw_ctx.starts_with(act) => {
            format!("{}: {}", act.trim(), raw_ctx.trim())
        }
        _ => raw_ctx.trim().to_owned(),
    };
    let continuations =
        extract_string_array(val, &["endings", "choices", "options"]).ok_or_else(|| {
            Error::Config(format!(
                "HellaSwag JSONL item {line_idx} missing 'endings' array"
            ))
        })?;
    if continuations.len() < MIN_CHOICES_PER_ITEM {
        return Err(Error::Config(format!(
            "HellaSwag JSONL item {line_idx} requires at least 2 endings"
        )));
    }
    let label_val = val
        .get("label")
        .or_else(|| val.get("gold"))
        .or_else(|| val.get("answer"))
        .ok_or_else(|| Error::Config(format!("HellaSwag JSONL item {line_idx} missing 'label'")))?;
    let gold_index = parse_label_value(label_val, continuations.len(), false)?;
    let norm_lengths: Vec<usize> = continuations
        .iter()
        .map(|s| s.chars().count().max(1))
        .collect();
    Ok(EvalTaskItem {
        context,
        continuations,
        norm_lengths,
        norm_kind: TaskLengthNorm::CharLength,
        gold_index,
    })
}

fn parse_winogrande_json(val: &Value, line_idx: usize) -> Result<EvalTaskItem> {
    let sentence = val
        .get("sentence")
        .or_else(|| val.get("ctx"))
        .or_else(|| val.get("context"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            Error::Config(format!(
                "WinoGrande JSONL item {line_idx} missing 'sentence' string"
            ))
        })?;
    let options = if let (Some(opt1), Some(opt2)) = (
        val.get("option1").and_then(Value::as_str),
        val.get("option2").and_then(Value::as_str),
    ) {
        vec![opt1.to_owned(), opt2.to_owned()]
    } else {
        extract_string_array(val, &["options", "choices", "endings"]).ok_or_else(|| {
            Error::Config(format!(
                "WinoGrande JSONL item {line_idx} missing 'option1'/'option2' or 'options'"
            ))
        })?
    };
    if options.len() < MIN_CHOICES_PER_ITEM {
        return Err(Error::Config(format!(
            "WinoGrande JSONL item {line_idx} requires at least 2 options"
        )));
    }
    let gold_index = if let Some(ans_val) = val.get("answer") {
        parse_label_value(ans_val, options.len(), true)?
    } else if let Some(lbl_val) = val.get("label").or_else(|| val.get("gold")) {
        parse_label_value(lbl_val, options.len(), false)?
    } else {
        return Err(Error::Config(format!(
            "WinoGrande JSONL item {line_idx} missing 'answer' or 'label'"
        )));
    };

    build_winogrande_item(sentence, &options, gold_index, line_idx)
}

fn build_winogrande_item(
    sentence: &str,
    options: &[String],
    gold_index: usize,
    line_idx: usize,
) -> Result<EvalTaskItem> {
    let (prefix_raw, suffix_raw) = sentence.split_once('_').ok_or_else(|| {
        Error::Config(format!(
            "WinoGrande item {line_idx} sentence must contain a '_' placeholder: {sentence:?}"
        ))
    })?;
    let context = prefix_raw.trim().to_owned();
    if context.is_empty() {
        return Err(Error::Config(format!(
            "WinoGrande item {line_idx} has empty prefix before '_'"
        )));
    }
    let mut continuations = Vec::with_capacity(options.len());
    let mut norm_lengths = Vec::with_capacity(options.len());
    for opt in options {
        let joined = format!("{}{}", opt.trim(), suffix_raw);
        let char_len = joined.chars().count().max(1);
        continuations.push(joined);
        norm_lengths.push(char_len);
    }
    Ok(EvalTaskItem {
        context,
        continuations,
        norm_lengths,
        norm_kind: TaskLengthNorm::TokenCount,
        gold_index,
    })
}

fn parse_multiple_choice_json(val: &Value, line_idx: usize) -> Result<EvalTaskItem> {
    let context = val
        .get("question")
        .or_else(|| val.get("ctx"))
        .or_else(|| val.get("context"))
        .or_else(|| val.get("prompt"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            Error::Config(format!(
                "multiple-choice JSONL item {line_idx} missing 'question' or 'ctx'"
            ))
        })?
        .trim()
        .to_owned();
    let continuations =
        extract_string_array(val, &["choices", "endings", "options"]).ok_or_else(|| {
            Error::Config(format!(
                "multiple-choice JSONL item {line_idx} missing 'choices' or 'endings' array"
            ))
        })?;
    if continuations.len() < MIN_CHOICES_PER_ITEM {
        return Err(Error::Config(format!(
            "multiple-choice JSONL item {line_idx} requires at least 2 choices"
        )));
    }
    let label_val = val
        .get("label")
        .or_else(|| val.get("answer"))
        .or_else(|| val.get("answerKey"))
        .or_else(|| val.get("gold"))
        .ok_or_else(|| {
            Error::Config(format!(
                "multiple-choice JSONL item {line_idx} missing 'label' or 'answer'"
            ))
        })?;
    let gold_index = parse_label_value(label_val, continuations.len(), false)?;
    let norm_lengths: Vec<usize> = continuations
        .iter()
        .map(|s| s.chars().count().max(1))
        .collect();
    Ok(EvalTaskItem {
        context,
        continuations,
        norm_lengths,
        norm_kind: TaskLengthNorm::CharLength,
        gold_index,
    })
}

fn parse_hellaswag_text_or_tsv(lines: &[&str]) -> Result<Vec<EvalTaskItem>> {
    let first = *lines
        .first()
        .ok_or_else(|| Error::Config("empty HellaSwag lines".to_owned()))?;
    if first.contains('\t') {
        return parse_tab_separated_choices(lines, TaskLengthNorm::CharLength);
    }
    if !lines.len().is_multiple_of(HELLASWAG_TXT_LINES_PER_ITEM) {
        return Err(Error::Config(format!(
            "HellaSwag text format requires a multiple of {HELLASWAG_TXT_LINES_PER_ITEM} non-empty lines (got {}) or tab-separated / JSONL records",
            lines.len()
        )));
    }
    let num_items = lines.len().div_euclid(HELLASWAG_TXT_LINES_PER_ITEM);
    let mut items = Vec::with_capacity(num_items);
    for item_idx in 0..num_items {
        let base = item_idx.saturating_mul(HELLASWAG_TXT_LINES_PER_ITEM);
        let header_ctx = *lines
            .get(base)
            .ok_or_else(|| Error::Config("missing HellaSwag header line".to_owned()))?;
        let label_line = *lines
            .get(base.saturating_add(1))
            .ok_or_else(|| Error::Config("missing HellaSwag label line".to_owned()))?;
        let gold_index = parse_label_str(label_line, HELLASWAG_TXT_CHOICE_COUNT, false)?;
        let mut continuations = Vec::with_capacity(HELLASWAG_TXT_CHOICE_COUNT);
        for offset in 0..HELLASWAG_TXT_CHOICE_COUNT {
            let line = *lines
                .get(base.saturating_add(2).saturating_add(offset))
                .ok_or_else(|| Error::Config("missing HellaSwag ending line".to_owned()))?;
            let stripped = line
                .strip_prefix(header_ctx)
                .map_or(line, str::trim)
                .to_owned();
            continuations.push(stripped);
        }
        let norm_lengths: Vec<usize> = continuations
            .iter()
            .map(|s| s.chars().count().max(1))
            .collect();
        items.push(EvalTaskItem {
            context: header_ctx.to_owned(),
            continuations,
            norm_lengths,
            norm_kind: TaskLengthNorm::CharLength,
            gold_index,
        });
    }
    Ok(items)
}

fn parse_winogrande_tsv(lines: &[&str]) -> Result<Vec<EvalTaskItem>> {
    let mut items = Vec::with_capacity(lines.len());
    for (idx, &line) in lines.iter().enumerate() {
        let parts: Vec<&str> = line.split('\t').map(str::trim).collect();
        if parts.len() < 4 {
            return Err(Error::Config(format!(
                "WinoGrande TSV line {} requires 4 tab-separated columns (sentence, option1, option2, answer), got {}",
                idx.saturating_add(1),
                parts.len()
            )));
        }
        let sentence = *parts
            .first()
            .ok_or_else(|| Error::Config("missing sentence column".to_owned()))?;
        let opt1 = *parts
            .get(1)
            .ok_or_else(|| Error::Config("missing option1 column".to_owned()))?;
        let opt2 = *parts
            .get(2)
            .ok_or_else(|| Error::Config("missing option2 column".to_owned()))?;
        let ans_str = *parts
            .get(3)
            .ok_or_else(|| Error::Config("missing answer column".to_owned()))?;
        let options = vec![opt1.to_owned(), opt2.to_owned()];
        let gold_index = parse_label_str(ans_str, options.len(), true)?;
        items.push(build_winogrande_item(sentence, &options, gold_index, idx)?);
    }
    Ok(items)
}

fn parse_multiple_choice_tsv(lines: &[&str]) -> Result<Vec<EvalTaskItem>> {
    parse_tab_separated_choices(lines, TaskLengthNorm::CharLength)
}

fn parse_tab_separated_choices(
    lines: &[&str],
    norm_kind: TaskLengthNorm,
) -> Result<Vec<EvalTaskItem>> {
    let mut items = Vec::with_capacity(lines.len());
    for (idx, &line) in lines.iter().enumerate() {
        let parts: Vec<&str> = line.split('\t').map(str::trim).collect();
        if parts.len() < 4 {
            return Err(Error::Config(format!(
                "TSV task line {} requires at least 4 tab-separated columns (label, context, choice0, choice1, ...), got {}",
                idx.saturating_add(1),
                parts.len()
            )));
        }
        let label_str = *parts
            .first()
            .ok_or_else(|| Error::Config("missing label column".to_owned()))?;
        let context = (*parts
            .get(1)
            .ok_or_else(|| Error::Config("missing context column".to_owned()))?)
        .to_owned();
        let choice_slice = parts
            .get(2..)
            .ok_or_else(|| Error::Config("missing choices columns".to_owned()))?;
        let continuations: Vec<String> = choice_slice.iter().map(|&s| s.to_owned()).collect();
        let gold_index = parse_label_str(label_str, continuations.len(), false)?;
        let norm_lengths: Vec<usize> = continuations
            .iter()
            .map(|s| s.chars().count().max(1))
            .collect();
        items.push(EvalTaskItem {
            context,
            continuations,
            norm_lengths,
            norm_kind,
            gold_index,
        });
    }
    Ok(items)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use flm_tokenizer::{DecodeOptions, EncodeOptions, EncodeScratch, Tokenizer};

    use super::*;
    use crate::eval::perplexity::build_seeded_test_engine;

    #[derive(Debug)]
    struct FailingOrEmptyTokenizer {
        fail: bool,
    }

    impl Tokenizer for FailingOrEmptyTokenizer {
        fn encode_into(
            &self,
            _text: &str,
            _options: EncodeOptions,
            _scratch: &mut EncodeScratch,
            _out: &mut Vec<u32>,
        ) -> Result<()> {
            if self.fail {
                Err(Error::Config("simulated tokenizer failure".to_owned()))
            } else {
                Ok(())
            }
        }

        fn decode_into(
            &self,
            _ids: &[u32],
            _options: DecodeOptions,
            _out: &mut Vec<u8>,
        ) -> Result<()> {
            Ok(())
        }

        fn decode(&self, _tokens: &[u32], _skip_special: bool) -> Result<String> {
            Ok(String::new())
        }

        fn vocab_size(&self) -> usize {
            256
        }

        fn eos_token_id(&self) -> Option<u32> {
            Some(0)
        }

        fn eos_token_ids(&self) -> &[u32] {
            &[0]
        }

        fn is_eos(&self, token: u32) -> bool {
            token == 0
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }
    }

    #[test]
    fn test_tokenize_task_span_propagates_tokenizer_error_and_rejects_empty_tokens() -> Result<()> {
        let mut engine = build_seeded_test_engine(42)?;
        engine.tokenizer = Arc::new(FailingOrEmptyTokenizer { fail: true });
        let err = tokenize_task_span(&engine, "hello world")
            .expect_err("tokenizer error must propagate instead of fabricating byte tokens");
        assert!(err.to_string().contains("simulated tokenizer failure"));

        engine.tokenizer = Arc::new(FailingOrEmptyTokenizer { fail: false });
        let empty_err = tokenize_task_span(&engine, "hello world")
            .expect_err("zero-token output must fail instead of fabricating byte tokens");
        assert!(
            empty_err
                .to_string()
                .contains("task span produced zero tokens")
        );
        Ok(())
    }
}
