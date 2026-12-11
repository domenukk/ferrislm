//! Monty argument marshalling and schema-guided positional-to-keyword binding (`L113.B.1`).

pub(super) use super::*;

const SCHEMA_KEY_REQUIRED: &str = "required";
const SCHEMA_KEY_PROPERTIES: &str = "properties";
const SCHEMA_TYPE_STRING: &str = "string";
const SCHEMA_TYPE_NUMBER: &str = "number";
const SCHEMA_TYPE_INTEGER: &str = "integer";
const SCHEMA_TYPE_BOOLEAN: &str = "boolean";

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum SchemaPropertyTypeSpec {
    Single(String),
    Multiple(Vec<String>),
}

#[derive(serde::Deserialize)]
struct CoercionParamTypeReader {
    r#type: Option<SchemaPropertyTypeSpec>,
}

/// Canonical priority ordering for positional parameters across built-in agent tools (`L113.B.1`).
///
/// Because `serde_json::Map` and `schemars` store `properties` and `required` in `BTreeMap` / `BTreeSet`
/// (alphabetical order), `file_write(path, content)` would otherwise sort `"content"` before `"path"`,
/// and `file_edit(path, old_text, new_text)` would sort `"new_text"` before `"old_text"` before `"path"`.
/// Placing schema properties that match this priority list first guarantees natural declaration-order
/// positional calls (`tools.file_write("a.txt", "hello")`, `tools.search_files("TODO", "src")`).
const CANONICAL_POSITIONAL_PARAM_PRIORITY: &[&str] = &[
    "code",
    "expression",
    "command",
    "pattern",
    "query",
    "url",
    "action",
    "patch",
    "prompt",
    "from",
    "to",
    "path",
    "content",
    "old_str",
    "new_str",
    "old_text",
    "new_text",
    "start_line",
    "end_line",
    "file_pattern",
    "cwd",
    "method",
    "headers",
    "body",
    "recursive",
    "max_depth",
    "case_sensitive",
    "max_results",
    "timeout_secs",
    "daemon",
];

/// Common keyword argument aliases used by small models when calling tools in Python or JSON.
const CANONICAL_KWARG_ALIASES: &[(&str, &str)] = &[
    ("file", "path"),
    ("filename", "path"),
    ("filepath", "path"),
    ("dir", "path"),
    ("directory", "path"),
    ("cmd", "command"),
    ("expr", "expression"),
    ("formula", "expression"),
    ("query", "pattern"),
    ("regex", "pattern"),
    ("pattern", "query"),
    ("text", "content"),
    ("data", "content"),
    ("contents", "content"),
    ("file_content", "content"),
    ("file_contents", "content"),
    ("body", "content"),
    ("source", "from"),
    ("src", "from"),
    ("dest", "to"),
    ("dst", "to"),
    ("destination", "to"),
    ("old_text", "old_str"),
    ("old_string", "old_str"),
    ("target_content", "old_str"),
    ("old", "old_str"),
    ("target", "old_str"),
    ("new_text", "new_str"),
    ("new_string", "new_str"),
    ("replacement_content", "new_str"),
    ("new", "new_str"),
    ("replacement", "new_str"),
    ("old", "old_text"),
    ("old_string", "old_text"),
    ("target", "old_text"),
    ("new", "new_text"),
    ("new_string", "new_text"),
    ("replacement", "new_text"),
    ("target", "url"),
    ("path", "url"),
    ("file", "url"),
];

/// Builds a JSON arguments object from Python positional (`args`) and keyword (`kwargs`) arguments.
///
/// Maps positional arguments onto the tool's JSON Schema parameter names in canonical declaration
/// order and normalizes common keyword argument aliases.
#[must_use]
pub fn build_tool_args_json(
    spec: &ToolSpec,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    let schema_props = spec
        .parameters
        .get(SCHEMA_KEY_PROPERTIES)
        .and_then(serde_json::Value::as_object);

    if !args.is_empty() {
        if args.len() == 1
            && kwargs.is_empty()
            && let Some(first_arg) = args.first()
            && matches!(
                monty_types::unstable::root_node(first_arg),
                monty_types::unstable::MontyNode::Dict(_)
            )
            && let serde_json::Value::Object(dict_map) = monty_to_json(first_arg)
        {
            for (k, v) in dict_map {
                let normalized_key = normalize_kwarg_alias(&k, schema_props, &map);
                map.insert(normalized_key, v);
            }
        } else {
            let param_names = extract_schema_param_order(&spec.parameters);
            for (idx, pos_arg) in args.iter().enumerate() {
                if let Some(param_name) = param_names.get(idx) {
                    map.insert(param_name.clone(), monty_to_json(pos_arg));
                }
            }
        }
    }

    for (k, v) in kwargs {
        let raw_key = k
            .as_ref()
            .as_str()
            .map_or_else(|| k.to_string(), str::to_owned);
        let normalized_key = normalize_kwarg_alias(&raw_key, schema_props, &map);
        map.insert(normalized_key, monty_to_json(v));
    }

    serde_json::Value::Object(map)
}

/// Normalizes common small-model parameter aliases on a JSON arguments object against `schema` properties.
#[must_use]
pub(crate) fn normalize_json_args_aliases(
    schema: &serde_json::Value,
    args: &serde_json::Value,
) -> serde_json::Value {
    let Some(args_map) = args.as_object() else {
        return args.clone();
    };
    let schema_props = schema
        .get(SCHEMA_KEY_PROPERTIES)
        .and_then(serde_json::Value::as_object);
    let mut normalized = serde_json::Map::with_capacity(args_map.len());
    for (k, v) in args_map {
        let canonical_key = normalize_kwarg_alias(k, schema_props, args_map);
        let coerced_val = coerce_scalar_if_schema_string(&canonical_key, v, schema_props);
        normalized.entry(canonical_key).or_insert(coerced_val);
    }
    let val = serde_json::Value::Object(normalized);
    crate::tools::schedule::manage::ManageTasksRequest::normalize_json_aliases(&val).into_owned()
}

fn coerce_scalar_if_schema_string(
    canonical_key: &str,
    val: &serde_json::Value,
    schema_props: Option<&serde_json::Map<String, serde_json::Value>>,
) -> serde_json::Value {
    let expects_string = schema_props
        .and_then(|props| props.get(canonical_key))
        .and_then(
            |prop| match serde_json::from_value::<CoercionParamTypeReader>(prop.clone()) {
                Ok(reader) => reader.r#type,
                Err(err) => {
                    tracing::debug!(
                        key = %canonical_key,
                        error = %err,
                        "Skipping non-standard schema property type stub during scalar coercion"
                    );
                    None
                }
            },
        )
        .is_some_and(|ty| match ty {
            SchemaPropertyTypeSpec::Single(s) => s == SCHEMA_TYPE_STRING,
            SchemaPropertyTypeSpec::Multiple(arr) => {
                arr.iter().any(|item| item == SCHEMA_TYPE_STRING)
                    && !arr.iter().any(|item| {
                        matches!(
                            item.as_str(),
                            SCHEMA_TYPE_NUMBER | SCHEMA_TYPE_INTEGER | SCHEMA_TYPE_BOOLEAN
                        )
                    })
            }
        });
    if !expects_string {
        return val.clone();
    }
    match val {
        serde_json::Value::Number(n) => serde_json::Value::String(n.to_string()),
        serde_json::Value::Bool(b) => serde_json::Value::String(b.to_string()),
        _ => val.clone(),
    }
}

fn normalize_kwarg_alias(
    key: &str,
    schema_props: Option<&serde_json::Map<String, serde_json::Value>>,
    existing_map: &serde_json::Map<String, serde_json::Value>,
) -> String {
    let Some(props) = schema_props else {
        return key.to_owned();
    };
    if props.contains_key(key) {
        return key.to_owned();
    }
    for &(alias, canonical) in CANONICAL_KWARG_ALIASES {
        if key == alias && props.contains_key(canonical) && !existing_map.contains_key(canonical) {
            return canonical.to_owned();
        }
    }
    key.to_owned()
}

pub(crate) fn extract_schema_param_order(schema: &serde_json::Value) -> Vec<String> {
    let mut ordered = Vec::new();
    let props = schema
        .get(SCHEMA_KEY_PROPERTIES)
        .and_then(serde_json::Value::as_object);
    let req_set: Vec<&str> = schema
        .get(SCHEMA_KEY_REQUIRED)
        .and_then(serde_json::Value::as_array)
        .map_or_else(Vec::new, |arr| {
            arr.iter().filter_map(serde_json::Value::as_str).collect()
        });

    // 1. Required parameters in canonical priority order
    for &prio in CANONICAL_POSITIONAL_PARAM_PRIORITY {
        if req_set.contains(&prio) && !ordered.iter().any(|existing| existing == prio) {
            ordered.push(prio.to_owned());
        }
    }
    // 2. Any remaining required parameters
    for &req_name in &req_set {
        if !ordered.iter().any(|existing| existing == req_name) {
            ordered.push(req_name.to_owned());
        }
    }
    // 3. Optional parameters in canonical priority order
    if let Some(props_map) = props {
        for &prio in CANONICAL_POSITIONAL_PARAM_PRIORITY {
            if props_map.contains_key(prio) && !ordered.iter().any(|existing| existing == prio) {
                ordered.push(prio.to_owned());
            }
        }
        // 4. Any remaining optional parameters
        for k in props_map.keys() {
            if !ordered.iter().any(|existing| existing == k) {
                ordered.push(k.clone());
            }
        }
    }
    ordered
}

fn truncate_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

pub(crate) fn bound_python_stdout(stdout: String, max_bytes: usize) -> String {
    if stdout.len() <= max_bytes {
        return stdout;
    }
    let prefix = truncate_utf8_prefix(&stdout, max_bytes);
    format!(
        "{prefix}\n...[stdout truncated from {} to {max_bytes} bytes; filter/summarize in Python before printing]",
        stdout.len()
    )
}

pub(crate) fn bound_python_result_json(
    val: serde_json::Value,
    max_bytes: usize,
) -> serde_json::Value {
    let serialized = match serde_json::to_string(&val) {
        Ok(s) => s,
        Err(err) => {
            tracing::error!("failed serializing python result JSON: {err}");
            return val;
        }
    };
    if serialized.len() <= max_bytes {
        return val;
    }
    let preview = truncate_utf8_prefix(&serialized, max_bytes.min(1024));
    let mut map = serde_json::Map::new();
    map.insert("_truncated".to_owned(), serde_json::Value::Bool(true));
    map.insert(
        "original_bytes".to_owned(),
        serde_json::Value::Number(serialized.len().into()),
    );
    map.insert(
        "preview".to_owned(),
        serde_json::Value::String(format!("{preview}...")),
    );
    map.insert(
        "hint".to_owned(),
        serde_json::Value::String(format!(
            "Return value exceeded {max_bytes} bytes context cap; filter/slice data in Python and print() concise summaries."
        )),
    );
    serde_json::Value::Object(map)
}

/// Executes a bridged tool call from inside a Python script, handling `run_async=True`,
/// per-tool [`crate::tool::Tool::timeout_for`], and active polling when `manage_tasks(action="wait_for")`
/// waits on background tasks or subagents in [`crate::inbox::AsyncToolRuntime`].
///
/// # Errors
/// Returns [`crate::tool::ToolError`] if argument validation, execution, or timeout fails.
pub(crate) async fn execute_bridged_python_tool_call(
    target_tool: &Arc<dyn Tool>,
    raw_args: &serde_json::Value,
    async_runtime: Option<&(crate::inbox::AsyncToolRuntime, String)>,
    max_wait_budget: Duration,
) -> Result<(serde_json::Value, serde_json::Value), crate::tool::ToolError> {
    let (mut cleaned_args, explicit_run_async) =
        crate::hardening::strip_optional_run_async_arg(target_tool.spec(), raw_args)?;
    if target_tool.name().as_str() == crate::tools::TOOL_NAME_MANAGE_TASKS
        && let serde_json::Value::Object(ref mut map) = cleaned_args
    {
        if let Some(tms) = map.remove("timeout_ms") {
            map.entry("timeout".to_owned()).or_insert(tms);
        }
        if let Some(ids) = map.remove("ids") {
            map.entry("handles".to_owned()).or_insert(ids);
        }
        if let Some(task_ids) = map.remove("task_ids") {
            map.entry("handles".to_owned()).or_insert(task_ids);
        }
    }
    target_tool.spec().validate_args(&cleaned_args)?;

    let should_spawn_async = explicit_run_async
        || matches!(
            target_tool.execution_affinity(),
            crate::tool::ExecutionAffinity::AlwaysBackground
        );

    if should_spawn_async
        && target_tool.name().as_str() != crate::tools::TOOL_NAME_SPAWN_SUBAGENT
        && target_tool.name().as_str() != crate::tools::TOOL_NAME_MANAGE_TASKS
        && let Some((rt, owner_run_id)) = async_runtime
    {
        let tool_name_str = target_tool.name().as_str().to_owned();
        let (task_id, cancel_tok) = rt.register_background_task_record(
            owner_run_id.clone(),
            tool_name_str.clone(),
            cleaned_args.to_string(),
            0,
        );
        let rt_clone = rt.clone();
        let tool_clone = Arc::clone(target_tool);
        let args_clone = cleaned_args.clone();
        let tid_str = task_id.as_str().to_owned();
        let timeout_dur = tool_clone.timeout_for(&args_clone);
        crate::ownership::spawn_background_owned(
            None,
            crate::ownership::AsyncTaskKind::BackgroundJob,
            async move {
                tokio::select! {
                    () = cancel_tok.cancelled() => {
                        let cancelled = rt_clone.cancel_task(&tid_str, 0);
                        tracing::trace!(
                            task_id = %tid_str,
                            cancelled,
                            "cancelled bridged background python tool call"
                        );
                    }
                    res = tokio::time::timeout(timeout_dur, tool_clone.execute(&args_clone)) => {
                        match res {
                            Ok(Ok(val)) => {
                                let text = match &val {
                                    serde_json::Value::String(s) => s.clone(),
                                    other => other.to_string(),
                                };
                                let completed = rt_clone.complete_task(&tid_str, text, false, 1);
                                tracing::trace!(
                                    task_id = %tid_str,
                                    completed,
                                    "completed bridged background python tool call"
                                );
                            }
                            Ok(Err(err)) => {
                                let completed = rt_clone.complete_task(&tid_str, err.to_string(), true, 1);
                                tracing::trace!(
                                    task_id = %tid_str,
                                    completed,
                                    "completed failed bridged background python tool call"
                                );
                            }
                            Err(elapsed) => {
                                tracing::warn!(?elapsed, tool = %tool_name_str, "bridged background python tool call timed out");
                                let msg = format!("tool '{tool_name_str}' timed out");
                                let completed = rt_clone.complete_task(&tid_str, msg, true, 1);
                                tracing::trace!(
                                    task_id = %tid_str,
                                    completed,
                                    "completed timed-out bridged background python tool call"
                                );
                            }
                        }
                    }
                }
            },
        );
        let async_resp = {
            #[derive(serde::Serialize, serde::Deserialize)]
            struct BridgedPythonAsyncLaunchReceipt<'a> {
                status: &'static str,
                task_id: crate::durable::AsyncTaskId,
                handle: crate::durable::AsyncTaskId,
                tool: &'a str,
            }
            serde_json::to_value(BridgedPythonAsyncLaunchReceipt {
                status: "running",
                task_id,
                handle: task_id,
                tool: target_tool.name().as_str(),
            })
            .map_err(|err| crate::tool::ToolError::ExecutionFailed {
                name: target_tool.name().clone(),
                message: format!("failed serializing BridgedPythonAsyncLaunchReceipt: {err}"),
            })?
        };
        return Ok((cleaned_args, async_resp));
    }

    let timeout_dur = target_tool
        .timeout_for(&cleaned_args)
        .min(max_wait_budget.max(Duration::from_millis(100)));
    let timeout_ms = match u64::try_from(timeout_dur.as_millis()) {
        Ok(ms) => ms,
        Err(err) => {
            tracing::debug!(
                ?err,
                "timeout_dur milliseconds overflowed u64; clamping to u64::MAX"
            );
            u64::MAX
        }
    };
    let mut result = if tokio::runtime::Handle::try_current().is_ok() {
        tokio::time::timeout(timeout_dur, target_tool.execute(&cleaned_args))
            .await
            .map_err(|_elapsed| crate::tool::ToolError::Timeout {
                name: target_tool.name().clone(),
                timeout_ms,
            })??
    } else {
        target_tool.execute(&cleaned_args).await?
    };

    if target_tool.name().as_str() == crate::tools::TOOL_NAME_MANAGE_TASKS
        && result.get("status").and_then(serde_json::Value::as_str) == Some("parked")
    {
        let requested_ms = cleaned_args
            .get("timeout")
            .and_then(serde_json::Value::as_u64)
            .or_else(|| {
                cleaned_args
                    .get("timeout_ms")
                    .and_then(serde_json::Value::as_u64)
            })
            .or_else(|| {
                cleaned_args
                    .get("timeout")
                    .and_then(|t| t.get("timeout_ms"))
                    .and_then(serde_json::Value::as_u64)
            })
            .unwrap_or(2_000);
        let wait_budget = Duration::from_millis(requested_ms).min(max_wait_budget);
        let start = flm_common::Instant::now();
        while result.get("status").and_then(serde_json::Value::as_str) == Some("parked")
            && start.elapsed() < wait_budget
        {
            crate::tools::schedule::driver::sleep_for_duration(Duration::from_millis(10)).await;
            match crate::tools::schedule::driver::timeout_future(
                timeout_dur,
                target_tool.execute(&cleaned_args),
            )
            .await
            {
                Ok(Ok(updated)) => {
                    result = updated;
                }
                Ok(Err(err)) => {
                    tracing::debug!(
                        ?err,
                        "manage_tasks poll returned error during parked wait; stopping poll"
                    );
                    break;
                }
                Err(()) => {
                    tracing::debug!(
                        "manage_tasks poll timed out during parked wait; stopping poll"
                    );
                    break;
                }
            }
        }
        if let Some((rt, owner_run_id)) = async_runtime {
            let cleared = rt.inbox().clear_idle_awaiting(owner_run_id);
            tracing::trace!(owner_run_id = %owner_run_id, cleared, "cleared idle awaiting state after sync python bridge wait");
        }
    }

    Ok((cleaned_args, result))
}

pub(crate) fn map_monty_exception(
    execution_control: &crate::execution_control::ExecutionControlHandle,
    tool_name: &ToolName,
    exc: &MontyException,
    max_memory_bytes: usize,
) -> crate::tool::ToolError {
    if execution_control.is_cancelled()
        || execution_control.state() == crate::execution_control::ExecutionState::Stopped
        || exc.exc_type() == monty_types::ExcType::KeyboardInterrupt
    {
        return crate::tool::ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message: "execution cancelled by user".to_owned(),
        };
    }
    let live_bytes = monty_types::LIVE_MEMORY.load(std::sync::atomic::Ordering::Relaxed);
    if exc.exc_type() == monty_types::ExcType::MemoryError
        || (max_memory_bytes > 0 && live_bytes > max_memory_bytes)
    {
        let observed = live_bytes.max(max_memory_bytes.saturating_add(1));
        execution_control.kill_oom(observed);
        return crate::execution_control::ExecutionControlHandle::build_oom_error(
            tool_name,
            observed,
            max_memory_bytes,
        );
    }
    if exc.exc_type() == monty_types::ExcType::TimeoutError {
        return crate::tool::ToolError::Timeout {
            name: tool_name.clone(),
            timeout_ms: flm_config::DEFAULT_MAX_PYTHON_DURATION_SECS * 1000,
        };
    }
    if exc.exc_type() == monty_types::ExcType::PermissionError {
        return crate::tool::ToolError::PermissionDenied {
            name: tool_name.clone(),
            permission: crate::Permission::WriteLocal,
            reason: exc.summary(),
        };
    }
    let summary = exc.summary();
    let message = if exc.exc_type() == monty_types::ExcType::NotImplementedError
        && summary.contains(MONTY_CLASS_INHERITANCE_MARKER)
    {
        format!("{summary}. {CLASS_INHERITANCE_HINT}")
    } else {
        summary
    };
    crate::tool::ToolError::ExecutionFailed {
        name: tool_name.clone(),
        message,
    }
}

/// Fragment of monty's `NotImplementedError` for `class Child(Base):` definitions.
const MONTY_CLASS_INHERITANCE_MARKER: &str = "class inheritance";

/// Retry guidance appended to monty's class-inheritance error: models most often subclass
/// `SimpleHTTPRequestHandler` just to pass a directory, which the sandbox accepts directly.
const CLASS_INHERITANCE_HINT: &str = "Rewrite without subclassing (plain functions and classes \
     without a base class). To serve a folder, call \
     `http.server.HTTPServer((\"127.0.0.1\", port), http.server.SimpleHTTPRequestHandler, \
     directory=\"folder\")` directly; `serve_forever()` returns immediately and the server keeps \
     running";
