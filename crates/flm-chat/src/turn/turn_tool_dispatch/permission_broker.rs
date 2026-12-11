//! Turn-scoped nested permission broker and auto-classifier override helpers for tool dispatch.

pub(super) use super::*;

pub(super) fn apply_auto_classifier_override(
    app: &ChatAppInner,
    tool_call: &flm_agent::ParsedToolCall,
    tool_name: &ToolName,
    perm: Permission,
    decision: flm_agent::Decision,
) -> flm_agent::Decision {
    if decision != flm_agent::Decision::AskUser
        || !app
            .subsystems
            .auto_classifier_enabled
            .load(std::sync::atomic::Ordering::Acquire)
    {
        return decision;
    }
    let target_hint = tool_call
        .arguments
        .get(flm_agent::ARG_COMMAND)
        .or_else(|| tool_call.arguments.get(flm_agent::ARG_PATH))
        .or_else(|| tool_call.arguments.get(flm_agent::ARG_FILE_PATH))
        .or_else(|| tool_call.arguments.get(flm_agent::ARG_URL))
        .and_then(serde_json::Value::as_str)
        .map(ToOwned::to_owned);
    let req = flm_agent::ApprovalRequest::new(
        tool_call.id.as_str(),
        tool_name.as_str(),
        perm,
        target_hint,
        tool_name.as_str(),
    );
    let env_policy = flm_agent::AutoModeEnvironmentPolicy::default();
    let verdict = flm_agent::DeterministicAutoClassifier.evaluate(&req, &env_policy);
    match verdict.verdict {
        flm_agent::AutoModeVerdict::Allow => {
            tracing::debug!(tool = %tool_name, reason = %verdict.reason, "AutoModeClassifier approved tool call");
            flm_agent::Decision::Approve
        }
        flm_agent::AutoModeVerdict::Deny => {
            tracing::warn!(tool = %tool_name, reason = %verdict.reason, "AutoModeClassifier denied tool call");
            flm_agent::Decision::Deny
        }
        flm_agent::AutoModeVerdict::EscalateToUser => decision,
    }
}

/// Turn-scoped [`flm_agent::PermissionBroker`] routing nested tool approval prompts (such as
/// embedded Python VFS writes or network calls) through `pending_approvals` and `ChatEvent::ApprovalRequest`.
struct TurnPermissionBroker {
    pending_approvals:
        Arc<tokio::sync::Mutex<std::collections::HashMap<ApprovalId, PendingApproval>>>,
    stream_tx: mpsc::WeakSender<ChatEvent>,
    turn_id: TurnId,
    cancel_token: CancellationToken,
}

impl flm_agent::PermissionBroker for TurnPermissionBroker {
    fn request(
        &self,
        req: flm_agent::ApprovalRequest,
    ) -> flm_agent::broker::BrokerApprovalFuture<'_> {
        let pending_approvals = Arc::clone(&self.pending_approvals);
        let stream_tx = self.stream_tx.clone();
        let turn_id = self.turn_id.clone();
        let cancel_token = self.cancel_token.clone();
        Box::pin(async move {
            let Some(stream_tx) = stream_tx.upgrade() else {
                tracing::debug!(
                    tool = %req.tool_name,
                    "dropped nested approval request because turn stream already completed"
                );
                return flm_agent::ApprovalGrantScope::DenyOnce;
            };
            let approval_id = ApprovalId::new(uuid::Uuid::new_v4().to_string());
            let args = if let Some(raw) = req.target.as_deref() {
                match serde_json::from_str::<serde_json::Value>(raw) {
                    Ok(parsed) => parsed,
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            tool = %req.tool_name,
                            "nested approval target is not JSON; wrapping as string"
                        );
                        let mut map = serde_json::Map::with_capacity(2);
                        map.insert(
                            "target".to_owned(),
                            serde_json::Value::String(raw.to_owned()),
                        );
                        map.insert(
                            "reason".to_owned(),
                            serde_json::Value::String(req.reason.clone()),
                        );
                        serde_json::Value::Object(map)
                    }
                }
            } else {
                let mut map = serde_json::Map::with_capacity(1);
                map.insert(
                    "reason".to_owned(),
                    serde_json::Value::String(req.reason.clone()),
                );
                serde_json::Value::Object(map)
            };

            let (appr_tx, appr_rx) = oneshot::channel();
            pending_approvals.lock().await.insert(
                approval_id.clone(),
                PendingApproval {
                    turn_id,
                    tx: appr_tx,
                },
            );

            let req_ev = ChatEvent::ApprovalRequest {
                id: approval_id.clone(),
                tool: ToolName::new(req.tool_name.clone()),
                args,
                permission: req.permission,
                config_preview: None,
            };
            if let Err(err) = stream_tx.send(req_ev).await {
                tracing::debug!(
                    error = %err,
                    approval_id = %approval_id,
                    "dropped nested approval request because stream receiver closed"
                );
                pending_approvals.lock().await.remove(&approval_id);
                return flm_agent::ApprovalGrantScope::DenyOnce;
            }

            let ttl = std::time::Duration::from_millis(effective_approval_ttl_ms());
            tokio::select! {
                () = cancel_token.cancelled() => {
                    pending_approvals.lock().await.remove(&approval_id);
                    flm_agent::ApprovalGrantScope::AbortScript
                }
                () = tokio::time::sleep(ttl) => {
                    pending_approvals.lock().await.remove(&approval_id);
                    flm_agent::ApprovalGrantScope::DenyOnce
                }
                decision = appr_rx => match decision {
                    Ok(ApprovalDecision::AllowOnce) => flm_agent::ApprovalGrantScope::AllowOnce,
                    Ok(ApprovalDecision::AllowConversation) => {
                        flm_agent::ApprovalGrantScope::AllowForSession
                    }
                    Ok(ApprovalDecision::Deny) => flm_agent::ApprovalGrantScope::DenyOnce,
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            approval_id = %approval_id,
                            "nested approval sender dropped before decision"
                        );
                        flm_agent::ApprovalGrantScope::DenyOnce
                    }
                },
            }
        })
    }
}

pub(super) async fn build_turn_tool_registry(
    ctx: &TurnContext<'_>,
    cancel_token: &CancellationToken,
) -> Arc<flm_agent::ToolRegistry> {
    let turn_broker: Arc<dyn flm_agent::PermissionBroker> = Arc::new(TurnPermissionBroker {
        pending_approvals: Arc::clone(&ctx.app.pending_approvals),
        stream_tx: ctx.stream_tx.downgrade(),
        turn_id: ctx.turn_id.clone(),
        cancel_token: cancel_token.clone(),
    });
    let live_policy = ctx.app.policy.read().await.clone();
    ctx.app
        .tools_for_conversation_with_broker(ctx.conv_id, Some(live_policy), Some(turn_broker))
}
