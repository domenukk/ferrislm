#![forbid(unsafe_code)]
//! `IPython` magic execution (`%pwd`, `%cd`, `%env`, `%time`, `%timeit`, `!cmd`) and live
//! namespace classification helpers for [`super::MontyReplEngine`] (`L181.B`).

use std::sync::atomic::Ordering;

use flm_box::{AutomatedApprovalBroker, BoxError, EXIT_CODE_ERROR, execute_pipeline_with_policy};
use flm_common::Instant;
use monty_types::MontyObject;

use super::{
    ENV_KEY_OLDPWD, ENV_KEY_PWD, MAX_NUMBERED_OUT_HISTORY, MontyReplEngine, REPL_SCRIPT_NAME,
    VAR_LAST_1, VAR_LAST_2, VAR_LAST_3, build_fresh_monty_repl,
    helpers::{
        TYPE_CLASS, TYPE_FUNCTION, classify_monty_object, escape_py_single_quoted,
        extract_assignment_targets, format_monty_out_repr, is_valid_python_ident,
        parse_del_ident_list, record_top_level_definition_blocks, split_top_level_semicolons,
    },
};
use crate::terminal::{
    completion::IpythonEnvAction,
    flm_box::{BoxPythonStreamCallback, BoxPythonToolDispatcher},
};

const EXIT_CODE_OK: i32 = 0;
const EXIT_CODE_POLICY_DENIED: i32 = 126;
const EXIT_CODE_SIGINT: i32 = 130;
const CD_PREV_DIR_TOKEN: &str = "-";
const DEL_KEYWORD_PREFIX: &str = "del ";

const NANOS_PER_MICRO_F64: f64 = 1_000.0;
const NANOS_PER_MILLI_F64: f64 = 1_000_000.0;
const NANOS_PER_SEC_F64: f64 = 1_000_000_000.0;
const NANOS_PER_MICRO_U128: u128 = 1_000;
const CALIBRATION_TARGET_NS: u128 = 2_000_000;
const CALIBRATION_STEP_FACTOR: usize = 10;
const MAX_AUTO_CALIBRATED_LOOPS: usize = 100;
const MIN_LOOPS: usize = 1;

pub(super) struct TimeMagicSpec<'a> {
    pub(super) turn_num: usize,
    pub(super) code: &'a str,
    pub(super) explicit_loops: Option<usize>,
    pub(super) repeats: usize,
    pub(super) is_timeit: bool,
}

pub(super) struct MagicTurnOutput {
    pub(super) stdout: String,
    pub(super) stderr: String,
    pub(super) exit_code: i32,
    pub(super) out_repr: Option<String>,
}

impl MagicTurnOutput {
    pub(super) const fn ok(stdout: String) -> Self {
        Self {
            stdout,
            stderr: String::new(),
            exit_code: EXIT_CODE_OK,
            out_repr: None,
        }
    }

    pub(super) const fn err(stderr: String, exit_code: i32) -> Self {
        Self {
            stdout: String::new(),
            stderr,
            exit_code,
            out_repr: None,
        }
    }
}

fn u64_to_f64_lossless_split(v: u64) -> f64 {
    const SPLIT_SHIFT: u32 = 32;
    const TWO_POW_32: f64 = 4_294_967_296.0;
    let top = match u32::try_from(v >> SPLIT_SHIFT).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    };
    let bot = match u32::try_from(v & u64::from(u32::MAX)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    };
    f64::from(top).mul_add(TWO_POW_32, f64::from(bot))
}

fn u128_ns_to_f64(ns: u128) -> f64 {
    const HIGH_SHIFT: u32 = 64;
    const TWO_POW_32: f64 = 4_294_967_296.0;
    let two_pow_64 = TWO_POW_32 * TWO_POW_32;
    let hi = match u64::try_from(ns >> HIGH_SHIFT).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };
    let lo_masked = ns & u128::from(u64::MAX);
    let lo = match u64::try_from(lo_masked).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };
    u64_to_f64_lossless_split(hi).mul_add(two_pow_64, u64_to_f64_lossless_split(lo))
}

fn usize_to_f64(n: usize) -> f64 {
    let clamped = match u32::try_from(n).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    };
    f64::from(clamped)
}

fn format_wall_duration_ns(ns: u128) -> String {
    let ns_f = u128_ns_to_f64(ns);
    if ns < NANOS_PER_MICRO_U128 {
        format!("{ns} ns")
    } else if ns_f < NANOS_PER_MILLI_F64 {
        format!("{:.2} us", ns_f / NANOS_PER_MICRO_F64)
    } else if ns_f < NANOS_PER_SEC_F64 {
        format!("{:.2} ms", ns_f / NANOS_PER_MILLI_F64)
    } else {
        format!("{:.3} s", ns_f / NANOS_PER_SEC_F64)
    }
}

pub(super) fn format_monty_exception(exc: &monty_types::MontyException) -> (String, i32) {
    let text = format!("{exc}");
    let code = if text.contains("KeyboardInterrupt") {
        EXIT_CODE_SIGINT
    } else {
        EXIT_CODE_ERROR
    };
    let formatted = if text.contains("Traceback (") {
        if text.ends_with('\n') {
            text
        } else {
            format!("{text}\n")
        }
    } else {
        format!(
            "Traceback (most recent call last):\n  File \"{REPL_SCRIPT_NAME}\", line 1\n{text}\n"
        )
    };
    (formatted, code)
}

impl MontyReplEngine {
    pub(super) fn exec_cd_magic(&mut self, target: Option<&str>) -> MagicTurnOutput {
        let raw_target = match target {
            None => self.root_path.clone(),
            Some(CD_PREV_DIR_TOKEN) => match self.env.vars.get(ENV_KEY_OLDPWD) {
                Some(prev) if !prev.is_empty() => prev.clone(),
                _ => {
                    return MagicTurnOutput::err(
                        "UsageError: %cd -: OLDPWD is not set\n".to_owned(),
                        EXIT_CODE_ERROR,
                    );
                }
            },
            Some(explicit) => explicit.to_owned(),
        };
        if let Err(err) =
            crate::terminal::error::validate_terminal_cwd_path(std::path::Path::new(&raw_target))
        {
            return MagicTurnOutput::err(format!("ValueError: %cd: {err}\n"), EXIT_CODE_ERROR);
        }
        let resolved = match self
            .safety_policy
            .allowed_roots()
            .validate_path(&self.env.cwd, &raw_target)
        {
            Ok(p) => p,
            Err(BoxError::SafetyPolicyViolation { reason, .. }) => {
                return MagicTurnOutput::err(
                    format!(
                        "PermissionError: %cd '{raw_target}' rejected by safety policy: {reason}\n"
                    ),
                    EXIT_CODE_POLICY_DENIED,
                );
            }
            Err(err) => {
                return MagicTurnOutput::err(
                    format!("OSError: %cd failed resolving '{raw_target}': {err}\n"),
                    EXIT_CODE_ERROR,
                );
            }
        };
        if !self.box_vfs.exists(&resolved) {
            return MagicTurnOutput::err(
                format!("FileNotFoundError: [Errno 2] No such file or directory: '{raw_target}'\n"),
                EXIT_CODE_ERROR,
            );
        }
        if !self.box_vfs.is_dir(&resolved) {
            return MagicTurnOutput::err(
                format!("NotADirectoryError: [Errno 20] Not a directory: '{raw_target}'\n"),
                EXIT_CODE_ERROR,
            );
        }
        let previous = self.env.cwd.clone();
        self.env.vars.insert(ENV_KEY_OLDPWD.to_owned(), previous);
        self.env.cwd.clone_from(&resolved);
        self.env
            .vars
            .insert(ENV_KEY_PWD.to_owned(), resolved.clone());
        MagicTurnOutput::ok(format!("{resolved}\n"))
    }

    pub(super) fn exec_env_magic(&mut self, action: IpythonEnvAction) -> MagicTurnOutput {
        self.env
            .vars
            .insert(ENV_KEY_PWD.to_owned(), self.env.cwd.clone());
        match action {
            IpythonEnvAction::ListAll => {
                let mut pairs: Vec<String> = Vec::with_capacity(self.env.vars.len());
                for (k, v) in &self.env.vars {
                    pairs.push(format!(
                        "{}: {}",
                        escape_py_single_quoted(k),
                        escape_py_single_quoted(v)
                    ));
                }
                MagicTurnOutput::ok(format!("{{{}}}\n", pairs.join(", ")))
            }
            IpythonEnvAction::Get { key } => match self.env.vars.get(&key) {
                Some(val) => MagicTurnOutput::ok(format!("{val}\n")),
                None => MagicTurnOutput::err(
                    format!("KeyError: environment variable '{key}' is not set\n"),
                    EXIT_CODE_ERROR,
                ),
            },
            IpythonEnvAction::Set { key, value } => {
                let formatted = format!("env: {key}={value}\n");
                self.env.vars.insert(key, value);
                MagicTurnOutput::ok(formatted)
            }
        }
    }

    pub(super) fn exec_shell_escape(
        &mut self,
        shell_cmd: &str,
        capture_var: Option<&str>,
        mut stream_cb: Option<BoxPythonStreamCallback<'_>>,
    ) -> MagicTurnOutput {
        if self.cancel_flag.load(Ordering::Acquire) {
            return MagicTurnOutput::err(
                "KeyboardInterrupt: execution interrupted by user\n".to_owned(),
                EXIT_CODE_SIGINT,
            );
        }
        self.env
            .vars
            .insert(ENV_KEY_PWD.to_owned(), self.env.cwd.clone());
        let broker = AutomatedApprovalBroker::new(self.shell_approval_decision);
        let pipeline_res = execute_pipeline_with_policy(
            shell_cmd,
            self.box_vfs.as_ref(),
            &mut self.env,
            &self.safety_policy,
            &broker,
        );
        self.env
            .vars
            .insert(ENV_KEY_PWD.to_owned(), self.env.cwd.clone());

        match pipeline_res {
            Ok(out) => {
                if let Some(var_name) = capture_var {
                    let list_obj = MontyObject::list(out.stdout.lines().map(MontyObject::string));
                    let (ty, preview) = classify_monty_object(&list_obj);
                    self.vars.insert(var_name.to_owned(), (ty, preview));
                    self.inject_runtime_bindings(vec![(var_name.to_owned(), list_obj)]);
                    if !out.stderr.is_empty()
                        && let Some(cb) = stream_cb.as_mut()
                    {
                        cb(true, &out.stderr);
                    }
                    return MagicTurnOutput {
                        stdout: String::new(),
                        stderr: out.stderr,
                        exit_code: out.exit_code,
                        out_repr: None,
                    };
                }
                if let Some(cb) = stream_cb.as_mut() {
                    if !out.stdout.is_empty() {
                        cb(false, &out.stdout);
                    }
                    if !out.stderr.is_empty() {
                        cb(true, &out.stderr);
                    }
                }
                MagicTurnOutput {
                    stdout: out.stdout,
                    stderr: out.stderr,
                    exit_code: out.exit_code,
                    out_repr: None,
                }
            }
            Err(box_err) => {
                let code = match &box_err {
                    BoxError::SafetyPolicyViolation { .. }
                    | BoxError::ApprovalDenied { .. }
                    | BoxError::PermissionDenied { .. } => EXIT_CODE_POLICY_DENIED,
                    _ => EXIT_CODE_ERROR,
                };
                let msg = format!("{box_err}\n");
                if let Some(cb) = stream_cb.as_mut() {
                    cb(true, &msg);
                }
                MagicTurnOutput::err(msg, code)
            }
        }
    }

    pub(super) fn exec_time_magic(
        &mut self,
        spec: &TimeMagicSpec<'_>,
        tool_dispatcher: Option<BoxPythonToolDispatcher<'_>>,
        stream_cb: Option<BoxPythonStreamCallback<'_>>,
    ) -> MagicTurnOutput {
        if !spec.is_timeit {
            let mut stdout_buf = String::new();
            let start = Instant::now();
            let eval_res =
                self.feed_repl_internal(spec.code, &mut stdout_buf, tool_dispatcher, stream_cb);
            let elapsed_ns = start.elapsed().as_nanos();
            return match eval_res {
                Ok(val) => {
                    self.record_assigned_variables_live(spec.code);
                    let out_repr = self.record_turn_output(spec.turn_num, &val, &mut stdout_buf);
                    let wall_line = format!("Wall time: {}\n", format_wall_duration_ns(elapsed_ns));
                    stdout_buf.push_str(&wall_line);
                    MagicTurnOutput {
                        stdout: stdout_buf,
                        stderr: String::new(),
                        exit_code: EXIT_CODE_OK,
                        out_repr,
                    }
                }
                Err(exc) => {
                    let (stderr, code) = format_monty_exception(&exc);
                    MagicTurnOutput {
                        stdout: stdout_buf,
                        stderr,
                        exit_code: code,
                        out_repr: None,
                    }
                }
            };
        }

        let mut first_stdout = String::new();
        let resolved_loops = match spec.explicit_loops {
            Some(n) => n.max(MIN_LOOPS),
            None => match self.calibrate_timeit_loops(spec.code, &mut first_stdout) {
                Ok(n) => n,
                Err(exc) => {
                    let (stderr, code) = format_monty_exception(&exc);
                    return MagicTurnOutput {
                        stdout: first_stdout,
                        stderr,
                        exit_code: code,
                        out_repr: None,
                    };
                }
            },
        };
        let resolved_repeats = spec.repeats.max(MIN_LOOPS);
        let mut per_loop_us_samples: Vec<f64> = Vec::with_capacity(resolved_repeats);
        let mut total_ns: u128 = 0;

        for _ in 0..resolved_repeats {
            let batch_start = Instant::now();
            for _ in 0..resolved_loops {
                if self.cancel_flag.load(Ordering::Acquire) {
                    return MagicTurnOutput::err(
                        "KeyboardInterrupt: benchmark interrupted by user\n".to_owned(),
                        EXIT_CODE_SIGINT,
                    );
                }
                let mut iter_out = String::new();
                if let Err(exc) = self.feed_repl_internal(spec.code, &mut iter_out, None, None) {
                    let (stderr, err_code) = format_monty_exception(&exc);
                    return MagicTurnOutput {
                        stdout: first_stdout,
                        stderr,
                        exit_code: err_code,
                        out_repr: None,
                    };
                }
                if first_stdout.is_empty() && !iter_out.is_empty() {
                    first_stdout = iter_out;
                }
            }
            let batch_ns = batch_start.elapsed().as_nanos();
            total_ns = total_ns.saturating_add(batch_ns);
            let per_loop_us =
                u128_ns_to_f64(batch_ns) / (usize_to_f64(resolved_loops) * NANOS_PER_MICRO_F64);
            per_loop_us_samples.push(per_loop_us);
        }

        let sample_count = usize_to_f64(per_loop_us_samples.len());
        let sum_us: f64 = per_loop_us_samples.iter().copied().sum();
        let mean_us = sum_us / sample_count;
        let variance_us: f64 = per_loop_us_samples
            .iter()
            .map(|sample| {
                let diff = *sample - mean_us;
                diff * diff
            })
            .sum::<f64>()
            / sample_count;
        let std_us = variance_us.sqrt();
        let best_us = per_loop_us_samples
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let elapsed_micros = u128_ns_to_f64(total_ns) / NANOS_PER_MICRO_F64;

        let summary = format!(
            "{resolved_loops} loop(s), best of {resolved_repeats}: {best_us:.2} us per loop (mean {mean_us:.2} us +- {std_us:.2} us, total {elapsed_micros:.2} us)\n"
        );
        first_stdout.push_str(&summary);
        MagicTurnOutput::ok(first_stdout)
    }

    fn calibrate_timeit_loops(
        &mut self,
        code: &str,
        first_stdout: &mut String,
    ) -> Result<usize, monty_types::MontyException> {
        let mut loops = MIN_LOOPS;
        loop {
            let start = Instant::now();
            for _ in 0..loops {
                let mut iter_out = String::new();
                let _val = self.feed_repl_internal(code, &mut iter_out, None, None)?;
                if first_stdout.is_empty() && !iter_out.is_empty() {
                    *first_stdout = iter_out;
                }
            }
            let elapsed_ns = start.elapsed().as_nanos();
            if elapsed_ns >= CALIBRATION_TARGET_NS || loops >= MAX_AUTO_CALIBRATED_LOOPS {
                return Ok(loops);
            }
            loops = loops
                .saturating_mul(CALIBRATION_STEP_FACTOR)
                .min(MAX_AUTO_CALIBRATED_LOOPS);
        }
    }

    pub(super) fn build_ipython_context_inputs(&self) -> Vec<(String, MontyObject)> {
        let mut inputs = Vec::with_capacity(5 + self.numbered_outputs.len());
        inputs.push(("In".to_owned(), MontyObject::list(self.in_history.clone())));
        inputs.push((
            "Out".to_owned(),
            MontyObject::dict(self.out_history.clone()),
        ));
        if let Some(ref last) = self.last_result {
            inputs.push((VAR_LAST_1.to_owned(), last.clone()));
        }
        if let Some(v2) = self.last_outputs.get(1) {
            inputs.push((VAR_LAST_2.to_owned(), v2.clone()));
        }
        if let Some(v3) = self.last_outputs.get(2) {
            inputs.push((VAR_LAST_3.to_owned(), v3.clone()));
        }
        for (turn_idx, obj) in &self.numbered_outputs {
            inputs.push((format!("_{turn_idx}"), obj.clone()));
        }
        inputs
    }

    pub(super) fn record_turn_output(
        &mut self,
        turn_num: usize,
        val: &MontyObject,
        stdout_buf: &mut String,
    ) -> Option<String> {
        if matches!(
            monty_types::unstable::root_node(val),
            monty_types::unstable::MontyNode::None
        ) {
            self.sync_explicit_underscore_assignment();
            self.inject_runtime_bindings(vec![
                ("In".to_owned(), MontyObject::list(self.in_history.clone())),
                (
                    "Out".to_owned(),
                    MontyObject::dict(self.out_history.clone()),
                ),
            ]);
            return None;
        }
        let repr_str = format_monty_out_repr(val);
        let display_str = val.to_string();
        let classified = classify_monty_object(val);
        let hist_var = format!("_{turn_num}");
        self.last_result = Some(val.clone());
        self.last_outputs.push_front(val.clone());
        while self.last_outputs.len() > 3 {
            let _evicted = self.last_outputs.pop_back();
        }
        self.numbered_outputs.push_back((turn_num, val.clone()));
        while self.numbered_outputs.len() > MAX_NUMBERED_OUT_HISTORY {
            let _evicted = self.numbered_outputs.pop_front();
        }
        self.vars.insert(VAR_LAST_1.to_owned(), classified.clone());
        self.vars.insert(hist_var.clone(), classified);

        let mut bindings = Vec::with_capacity(6);
        bindings.push((VAR_LAST_1.to_owned(), val.clone()));
        if let Some(v2) = self.last_outputs.get(1) {
            bindings.push((VAR_LAST_2.to_owned(), v2.clone()));
        }
        if let Some(v3) = self.last_outputs.get(2) {
            bindings.push((VAR_LAST_3.to_owned(), v3.clone()));
        }
        bindings.push((hist_var, val.clone()));
        match i64::try_from(turn_num) {
            Ok(turn_i64) => {
                self.out_history
                    .push((MontyObject::int(turn_i64), val.clone()));
            }
            Err(overflow) => {
                tracing::warn!(
                    turn_num,
                    error = %overflow,
                    "MontyReplEngine turn_num exceeded i64::MAX for Out history"
                );
            }
        }
        bindings.push(("In".to_owned(), MontyObject::list(self.in_history.clone())));
        bindings.push((
            "Out".to_owned(),
            MontyObject::dict(self.out_history.clone()),
        ));
        self.inject_runtime_bindings(bindings);

        if !stdout_buf.is_empty() && !stdout_buf.ends_with('\n') {
            stdout_buf.push('\n');
        }
        stdout_buf.push_str("Out[");
        stdout_buf.push_str(&turn_num.to_string());
        stdout_buf.push_str("]: ");
        stdout_buf.push_str(&repr_str);
        stdout_buf.push('\n');
        Some(display_str)
    }

    fn sync_explicit_underscore_assignment(&mut self) {
        if let Some(live_underscore) = self.probe_live_variable(VAR_LAST_1)
            && !matches!(
                monty_types::unstable::root_node(&live_underscore),
                monty_types::unstable::MontyNode::None
            )
        {
            self.vars.insert(
                VAR_LAST_1.to_owned(),
                classify_monty_object(&live_underscore),
            );
            self.last_result = Some(live_underscore);
        }
    }

    pub(super) fn record_assigned_variables_live(&mut self, command: &str) {
        record_top_level_definition_blocks(command, &mut self.definitions, &mut self.imports);
        let mut candidate_idents: Vec<(String, String)> = Vec::new();
        for raw_line in command.lines() {
            if raw_line.starts_with([' ', '\t']) {
                continue;
            }
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            for stmt_raw in split_top_level_semicolons(trimmed) {
                let stmt = stmt_raw.trim();
                if stmt.is_empty() || stmt.starts_with('#') {
                    continue;
                }
                if let Some(def_rest) = stmt
                    .strip_prefix("def ")
                    .or_else(|| stmt.strip_prefix("async def "))
                {
                    if let Some(fn_name) = def_rest.split('(').next() {
                        let clean_name = fn_name.trim();
                        if is_valid_python_ident(clean_name) {
                            let sig = stmt.trim_end_matches(':').to_owned();
                            self.vars
                                .insert(clean_name.to_owned(), (TYPE_FUNCTION.to_owned(), sig));
                        }
                    }
                    continue;
                }
                if let Some(class_rest) = stmt.strip_prefix("class ") {
                    if let Some(cls_name) = class_rest.split(['(', ':']).next() {
                        let clean_name = cls_name.trim();
                        if is_valid_python_ident(clean_name) {
                            let sig = stmt.trim_end_matches(':').to_owned();
                            self.vars
                                .insert(clean_name.to_owned(), (TYPE_CLASS.to_owned(), sig));
                        }
                    }
                    continue;
                }
                if let Some(del_rest) = stmt.strip_prefix(DEL_KEYWORD_PREFIX) {
                    self.apply_del_clause(del_rest);
                    continue;
                }
                extract_assignment_targets(stmt, &mut candidate_idents);
            }
        }
        for (ident, _rhs) in candidate_idents {
            if let Some(live_val) = self.probe_live_variable(&ident) {
                let classified = classify_monty_object(&live_val);
                if ident == VAR_LAST_1 {
                    self.last_result = Some(live_val);
                }
                self.vars.insert(ident, classified);
            }
        }
    }

    fn apply_del_clause(&mut self, del_rest: &str) {
        if let Some(names) = parse_del_ident_list(del_rest) {
            for name in names {
                let _removed = self.vars.remove(&name);
                let _removed_def = self.definitions.remove(&name);
                if name == VAR_LAST_1 {
                    self.last_result = None;
                    let _front = self.last_outputs.pop_front();
                }
            }
        }
    }

    pub(super) fn unbind_deleted_globals(
        &mut self,
        deleted_idents: &[String],
    ) -> Result<(), String> {
        for ident in deleted_idents {
            let exists = (ident == VAR_LAST_1 && self.last_result.is_some())
                || self.vars.contains_key(ident)
                || self.definitions.contains_key(ident)
                || self.probe_live_variable(ident).is_some();
            if !exists {
                return Err(format!(
                    "Traceback (most recent call last):\n  File \"{REPL_SCRIPT_NAME}\", line 1\nNameError: name '{ident}' is not defined\n"
                ));
            }
            let _removed = self.vars.remove(ident);
            let _removed_def = self.definitions.remove(ident);
            if ident == VAR_LAST_1 {
                self.last_result = None;
                let _front = self.last_outputs.pop_front();
            }
        }

        let mut surviving_bindings: Vec<(String, MontyObject)> = Vec::new();
        for (name, (ty, _)) in &self.vars {
            if deleted_idents.iter().any(|d| d == name) {
                continue;
            }
            if ty == TYPE_FUNCTION || ty == TYPE_CLASS {
                continue;
            }
            if let Some(val) = self.probe_live_variable(name) {
                surviving_bindings.push((name.clone(), val));
            }
        }
        if let Some(ref last) = self.last_result
            && !surviving_bindings.iter().any(|(k, _)| k == VAR_LAST_1)
        {
            surviving_bindings.push((VAR_LAST_1.to_owned(), last.clone()));
        }
        if let Some(v2) = self.last_outputs.get(1)
            && !deleted_idents.iter().any(|d| d == VAR_LAST_2)
        {
            surviving_bindings.push((VAR_LAST_2.to_owned(), v2.clone()));
        }
        if let Some(v3) = self.last_outputs.get(2)
            && !deleted_idents.iter().any(|d| d == VAR_LAST_3)
        {
            surviving_bindings.push((VAR_LAST_3.to_owned(), v3.clone()));
        }
        for (turn_idx, obj) in &self.numbered_outputs {
            let key = format!("_{turn_idx}");
            if !deleted_idents.iter().any(|d| d == &key)
                && !surviving_bindings.iter().any(|(k, _)| k == &key)
            {
                surviving_bindings.push((key, obj.clone()));
            }
        }
        surviving_bindings.push(("In".to_owned(), MontyObject::list(self.in_history.clone())));
        surviving_bindings.push((
            "Out".to_owned(),
            MontyObject::dict(self.out_history.clone()),
        ));

        let mut replay_snippets: Vec<String> = self.imports.clone();
        for (def_name, block) in &self.definitions {
            if !deleted_idents.iter().any(|d| d == def_name) {
                replay_snippets.push(block.clone());
            }
        }
        self.stdlib_runtime_loaded = false;
        {
            let mut repl_guard = match self.repl.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *repl_guard = Some(build_fresh_monty_repl());
        }
        for snippet in replay_snippets {
            let mut discard = String::new();
            if let Err(err) = self.feed_repl_internal(&snippet, &mut discard, None, None) {
                tracing::debug!(error = %err, "MontyReplEngine definition replay after del skipped");
            }
        }
        self.inject_runtime_bindings(surviving_bindings);
        Ok(())
    }
}
