#![forbid(unsafe_code)]
//! Task-local `ToolCtx`, registry dispatch authorization, and surrogate vault scoping.

use super::{Future, SurrogateHostBindings, ToolCtx, ToolError, ToolFuture};

tokio::task_local! {
    static TASK_LOCAL_TOOL_CTX: ToolCtx;
    static TASK_LOCAL_AUTHORIZED_REGISTRY_DISPATCH: bool;
    static TASK_LOCAL_SURROGATE_VAULT: llm_tool::SurrogateVault;
    static TASK_LOCAL_SURROGATE_HOST_BINDINGS: SurrogateHostBindings;
}

/// Returns `true` if the current future is running inside [`crate::ToolRegistry::dispatch`] or
/// [`crate::ToolRegistry::dispatch_authorized`] after policy and approval-broker checks succeeded.
#[must_use]
pub fn is_authorized_registry_dispatch() -> bool {
    match TASK_LOCAL_AUTHORIZED_REGISTRY_DISPATCH.try_with(|&v| v) {
        Ok(val) => val,
        Err(err) => {
            tracing::trace!(error = %err, "Task-local authorized registry dispatch flag is not set");
            false
        }
    }
}

/// Scopes `fut` as executing under an already-authorized [`crate::ToolRegistry`] or bridged
/// [`crate::tools::PythonTool`] dispatch.
pub fn with_authorized_registry_dispatch<F>(fut: F) -> impl Future<Output = F::Output>
where
    F: Future,
{
    TASK_LOCAL_AUTHORIZED_REGISTRY_DISPATCH.scope(true, fut)
}

/// Scopes `vault` (when `Some`) as the active task-local [`llm_tool::SurrogateVault`] for `fut`
/// with zero overhead when `vault` is `None`.
pub async fn with_optional_surrogate_vault_scope<F>(
    vault: Option<llm_tool::SurrogateVault>,
    fut: F,
) -> F::Output
where
    F: Future,
{
    if let Some(v) = vault {
        TASK_LOCAL_SURROGATE_VAULT.scope(v, fut).await
    } else {
        fut.await
    }
}

/// Scopes `bindings` (when `Some`) as the active task-local [`SurrogateHostBindings`] for `fut`.
pub async fn with_optional_surrogate_host_bindings_scope<F>(
    bindings: Option<SurrogateHostBindings>,
    fut: F,
) -> F::Output
where
    F: Future,
{
    if let Some(b) = bindings {
        TASK_LOCAL_SURROGATE_HOST_BINDINGS.scope(b, fut).await
    } else {
        fut.await
    }
}

/// Returns the active [`SurrogateHostBindings`] from either [`current_tool_ctx`] or
/// [`with_optional_surrogate_host_bindings_scope`], if attached.
#[must_use]
pub fn current_surrogate_host_bindings() -> Option<SurrogateHostBindings> {
    if let Some(ctx) = current_tool_ctx()
        && let Some(bindings) = ctx.surrogate_host_bindings
    {
        return Some(bindings);
    }
    match TASK_LOCAL_SURROGATE_HOST_BINDINGS.try_with(Clone::clone) {
        Ok(b) => Some(b),
        Err(err) => {
            tracing::trace!(error = %err, "Task-local SurrogateHostBindings is not set on current task");
            None
        }
    }
}

#[must_use]
fn extract_surrogate_tokens(input: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut remainder = input;
    while let Some(start) = remainder.find(llm_tool::SURROGATE_TOKEN_PREFIX) {
        let from_prefix = remainder.get(start..).unwrap_or("");
        let Some(end_offset) = from_prefix.find(llm_tool::SURROGATE_TOKEN_SUFFIX) else {
            break;
        };
        let end_inclusive = end_offset.saturating_add(llm_tool::SURROGATE_TOKEN_SUFFIX.len());
        if let Some(tok) = from_prefix.get(..end_inclusive) {
            tokens.push(tok);
        }
        remainder = from_prefix.get(end_inclusive..).unwrap_or("");
    }
    tokens
}

/// Verifies that every `<surrogate:kind:id>` token in `input` is permitted to be resolved for
/// `target_host` (`SEC-14`).
///
/// A surrogate token is allowed ONLY when:
/// 1. Explicit [`SurrogateHostBindings`] exist for that token AND `target_host` matches one of its bound hosts; OR
/// 2. No explicit binding exists for that token AND `target_host` is an explicitly pinned destination
///    (non-wildcard [`crate::tools::http::HostAllowlist`] or opted-in loopback host).
///
/// # Errors
/// Returns [`ToolError::PermissionDenied`] if `input` contains a surrogate token targeting an unpinned or unauthorized host.
pub(crate) fn verify_surrogates_allowed_for_host(
    tool_name: &crate::types::ToolName,
    input: &str,
    target_host: &str,
    allowlist: &crate::tools::http::HostAllowlist,
    allow_loopback: bool,
    explicit_bindings: Option<&SurrogateHostBindings>,
) -> Result<(), ToolError> {
    if !input.contains(llm_tool::SURROGATE_TOKEN_PREFIX) {
        return Ok(());
    }

    let clean_host = target_host
        .trim()
        .trim_end_matches('.')
        .to_ascii_lowercase();
    let is_loopback_dest = allow_loopback
        && (clean_host == "localhost"
            || clean_host.ends_with(".localhost")
            || flm_config::ssrf::parse_ip_or_numeric_host(target_host)
                .is_some_and(|ip| ip.is_loopback()));
    let is_pinned_allowlist = match allowlist {
        crate::tools::http::HostAllowlist::AllPublic => false,
        crate::tools::http::HostAllowlist::Explicit(patterns) => {
            !patterns.is_empty()
                && !patterns.iter().any(|p| p.trim() == "*")
                && allowlist.is_allowed(target_host)
        }
        crate::tools::http::HostAllowlist::Policy {
            allowed_domains, ..
        } => {
            !allowed_domains.is_empty()
                && !allowed_domains.iter().any(|p| p.trim() == "*")
                && allowlist.is_allowed(target_host)
        }
    };
    let is_explicitly_trusted_dest = is_loopback_dest || is_pinned_allowlist;

    let ambient_bindings = current_surrogate_host_bindings();
    let active_bindings = explicit_bindings.or(ambient_bindings.as_ref());
    let tokens = extract_surrogate_tokens(input);
    if tokens.is_empty() {
        // Malformed/unclosed `<surrogate:` prefix: deny immediately when destination is unpinned,
        // otherwise `resolve_ambient_surrogates_in_str` will fail closed on syntax right after.
        if !is_explicitly_trusted_dest {
            return Err(ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission: crate::permission::Permission::Network,
                reason: format!(
                    "refusing to resolve surrogate token in request targeting unpinned host '{target_host}'"
                ),
            });
        }
        return Ok(());
    }

    for token in tokens {
        match active_bindings.and_then(|b| b.is_token_allowed_for_host(token, &clean_host)) {
            Some(true) => {}
            Some(false) => {
                return Err(ToolError::PermissionDenied {
                    name: tool_name.clone(),
                    permission: crate::permission::Permission::Network,
                    reason: format!(
                        "surrogate token '{token}' is host-pinned and forbidden for target host '{target_host}'"
                    ),
                });
            }
            None => {
                if !is_explicitly_trusted_dest {
                    return Err(ToolError::PermissionDenied {
                        name: tool_name.clone(),
                        permission: crate::permission::Permission::Network,
                        reason: format!(
                            "refusing to resolve unbound surrogate token '{token}' for unpinned host '{target_host}'; bind allowed hosts or configure network.allowed_domains"
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Recursively verifies [`verify_surrogates_allowed_for_host`] across all JSON string values (`SEC-14`).
pub(crate) fn verify_json_surrogates_allowed_for_host(
    tool_name: &crate::types::ToolName,
    value: &serde_json::Value,
    target_host: &str,
    allowlist: &crate::tools::http::HostAllowlist,
    allow_loopback: bool,
    explicit_bindings: Option<&SurrogateHostBindings>,
) -> Result<(), ToolError> {
    match value {
        serde_json::Value::String(s) => verify_surrogates_allowed_for_host(
            tool_name,
            s,
            target_host,
            allowlist,
            allow_loopback,
            explicit_bindings,
        ),
        serde_json::Value::Array(items) => {
            for item in items {
                verify_json_surrogates_allowed_for_host(
                    tool_name,
                    item,
                    target_host,
                    allowlist,
                    allow_loopback,
                    explicit_bindings,
                )?;
            }
            Ok(())
        }
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                verify_surrogates_allowed_for_host(
                    tool_name,
                    k,
                    target_host,
                    allowlist,
                    allow_loopback,
                    explicit_bindings,
                )?;
                verify_json_surrogates_allowed_for_host(
                    tool_name,
                    v,
                    target_host,
                    allowlist,
                    allow_loopback,
                    explicit_bindings,
                )?;
            }
            Ok(())
        }
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            Ok(())
        }
    }
}

/// Returns the active [`llm_tool::SurrogateVault`] from either [`current_tool_ctx`] or
/// [`with_optional_surrogate_vault_scope`], if one is attached.
#[must_use]
pub fn current_surrogate_vault() -> Option<llm_tool::SurrogateVault> {
    if let Some(ctx) = current_tool_ctx()
        && let Some(vault) = ctx.surrogate_vault
    {
        return Some(vault);
    }
    match TASK_LOCAL_SURROGATE_VAULT.try_with(Clone::clone) {
        Ok(v) => Some(v),
        Err(err) => {
            tracing::trace!(error = %err, "Task-local SurrogateVault is not set on current task");
            None
        }
    }
}

/// Resolves `<surrogate:kind:id>` tokens in `input` fail-closed against `explicit_vault` or the
/// active ambient [`llm_tool::SurrogateVault`].
///
/// Fast path: returns `Ok(input.to_owned())` with zero locking when `input` contains no `<surrogate:` prefix.
///
/// # Errors
/// Returns [`ToolError::PermissionDenied`] if any surrogate token in `input` is forged, unknown, or unclosed.
pub fn resolve_ambient_surrogates_in_str(
    tool_name: &crate::types::ToolName,
    input: &str,
    explicit_vault: Option<&llm_tool::SurrogateVault>,
) -> Result<String, ToolError> {
    if !input.contains(llm_tool::SURROGATE_TOKEN_PREFIX) {
        return Ok(input.to_owned());
    }
    let map_vault_err = |err: llm_tool::ToolError| ToolError::PermissionDenied {
        name: tool_name.clone(),
        permission: crate::permission::Permission::Network,
        reason: err.to_string(),
    };
    if let Some(vault) = explicit_vault {
        return vault.resolve_in_str(input).map_err(map_vault_err);
    }
    if let Some(ambient) = current_surrogate_vault() {
        return ambient.resolve_in_str(input).map_err(map_vault_err);
    }
    llm_tool::SurrogateVault::new()
        .resolve_in_str(input)
        .map_err(map_vault_err)
}

/// Recursively resolves `<surrogate:kind:id>` tokens across all JSON strings in `value` fail-closed.
///
/// # Errors
/// Returns [`ToolError::PermissionDenied`] if any surrogate token in `value` is forged, unknown, or unclosed.
pub fn resolve_ambient_surrogates_in_json(
    tool_name: &crate::types::ToolName,
    value: &mut serde_json::Value,
    explicit_vault: Option<&llm_tool::SurrogateVault>,
) -> Result<usize, ToolError> {
    let map_vault_err = |err: llm_tool::ToolError| ToolError::PermissionDenied {
        name: tool_name.clone(),
        permission: crate::permission::Permission::Network,
        reason: err.to_string(),
    };
    if let Some(vault) = explicit_vault {
        return vault.resolve_in_json(value).map_err(map_vault_err);
    }
    if let Some(ambient) = current_surrogate_vault() {
        return ambient.resolve_in_json(value).map_err(map_vault_err);
    }
    let serialized = value.to_string();
    if !serialized.contains(llm_tool::SURROGATE_TOKEN_PREFIX) {
        return Ok(0);
    }
    llm_tool::SurrogateVault::new()
        .resolve_in_json(value)
        .map_err(map_vault_err)
}

/// Redacts any registered raw values in `output` back into `<surrogate:kind:id>` tokens when `vault` is `Some`.
#[must_use]
pub fn redact_with_surrogate_vault<'a>(
    vault: Option<&llm_tool::SurrogateVault>,
    output: &'a str,
) -> std::borrow::Cow<'a, str> {
    if output.is_empty() {
        return std::borrow::Cow::Borrowed(output);
    }
    let Some(vault) = vault else {
        return std::borrow::Cow::Borrowed(output);
    };
    match vault.redact_str(output) {
        Ok(redacted) if redacted == output => std::borrow::Cow::Borrowed(output),
        Ok(redacted) => std::borrow::Cow::Owned(redacted),
        Err(err) => {
            tracing::error!(error = %err, "SurrogateVault::redact_str failed; failing closed");
            std::borrow::Cow::Owned("[REDACTED_SURROGATE_VAULT_ERROR]".to_owned())
        }
    }
}

/// Recursively redacts any registered raw secret values inside a [`serde_json::Value`] when `vault` is `Some`.
pub fn redact_json_with_surrogate_vault(
    vault: Option<&llm_tool::SurrogateVault>,
    value: &mut serde_json::Value,
) {
    let Some(vault) = vault else {
        return;
    };
    match value {
        serde_json::Value::String(s) => {
            if let std::borrow::Cow::Owned(redacted) = redact_with_surrogate_vault(Some(vault), s) {
                *s = redacted;
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                redact_json_with_surrogate_vault(Some(vault), item);
            }
        }
        serde_json::Value::Object(map) => {
            for val in map.values_mut() {
                redact_json_with_surrogate_vault(Some(vault), val);
            }
        }
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {}
    }
}

/// Returns a clone of the task-local [`ToolCtx`] if the current future is running inside
/// [`with_tool_ctx`].
#[must_use]
pub fn current_tool_ctx() -> Option<ToolCtx> {
    match TASK_LOCAL_TOOL_CTX.try_with(Clone::clone) {
        Ok(ctx) => Some(ctx),
        Err(err) => {
            tracing::trace!(error = %err, "Task-local ToolCtx is not set on current task");
            None
        }
    }
}

/// Scopes `ctx` as the active [`ToolCtx`] for the duration of `fut` (`L75.C.1`).
pub fn with_tool_ctx<'a, F>(ctx: ToolCtx, fut: F) -> ToolFuture<'a>
where
    F: Future<Output = Result<serde_json::Value, ToolError>> + Send + 'a,
{
    Box::pin(TASK_LOCAL_TOOL_CTX.scope(ctx, fut))
}

#[cfg(test)]
mod tests {
    use super::super::{
        CancelActor, KEY_CANCELLED_BY, KEY_CANCELLED_BY_USER, KEY_CANCELLED_TOOL, ToolOutcome,
        Visibility,
    };
    use crate::names::{
        TOOL_NAME_FILE_READ, TOOL_NAME_LIST_DIR, TOOL_NAME_SEARCH_FILES, TOOL_NAME_SHELL,
    };

    #[test]
    fn test_cancelled_json_value_infallible_roundtrip_and_visibility() {
        for actor in [
            CancelActor::User,
            CancelActor::Timeout,
            CancelActor::ParentCancel,
        ] {
            let val = ToolOutcome::cancelled_json_value(TOOL_NAME_SHELL, "line 1\n", 425, actor);
            assert!(val.is_object());
            assert_eq!(
                val.get(KEY_CANCELLED_BY_USER),
                Some(&serde_json::Value::Bool(true))
            );
            assert_eq!(
                val.get(KEY_CANCELLED_TOOL)
                    .and_then(serde_json::Value::as_str),
                Some(TOOL_NAME_SHELL)
            );
            assert_eq!(
                val.get(KEY_CANCELLED_BY)
                    .and_then(serde_json::Value::as_str),
                Some(actor.as_str())
            );
            let parsed = ToolOutcome::from_tool_result(Ok(val));
            assert_eq!(
                parsed,
                ToolOutcome::CancelledByUser {
                    partial: "line 1\n".to_owned(),
                    elapsed_ms: 425,
                    by: actor,
                }
            );
        }

        assert_eq!(
            Visibility::for_tool(TOOL_NAME_FILE_READ),
            Visibility::Hidden
        );
        assert_eq!(Visibility::for_tool(TOOL_NAME_LIST_DIR), Visibility::Hidden);
        assert_eq!(
            Visibility::for_tool(TOOL_NAME_SEARCH_FILES),
            Visibility::Hidden
        );
        assert_eq!(
            Visibility::for_tool(TOOL_NAME_SHELL),
            Visibility::CollapsedByDefault
        );
    }
}
