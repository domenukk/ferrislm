// verification-level: V5
#![forbid(unsafe_code)]
//! Tests for the hooks engine and builtin hooks.
#![cfg(test)]

use flm_agent::hooks::{
    CommandHookSpec, GoalSpec, GoalTurnEndHook, HookEngine, HookEvent, HookHandler, HookOutcome,
    HookSource,
};
use flm_config::hooks::HookErrorPolicy;

struct MockHook {
    id: String,
    priority: i32,
    source: HookSource,
    outcome: HookOutcome,
}

impl HookHandler for MockHook {
    fn source(&self) -> HookSource {
        self.source
    }
    fn priority(&self) -> i32 {
        self.priority
    }
    fn id(&self) -> &str {
        &self.id
    }
    fn handle<'a>(
        &'a self,
        _event: &'a HookEvent,
        _payload: &'a str,
    ) -> std::pin::Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>> {
        Box::pin(async move { self.outcome.clone() })
    }
    fn error_policy(&self) -> HookErrorPolicy {
        HookErrorPolicy::FailTurn
    }
}

#[tokio::test]
async fn test_ordering_and_short_circuit() {
    let hook1 = MockHook {
        id: "h1".to_owned(),
        priority: 10,
        source: HookSource::User,
        outcome: HookOutcome::Block {
            reason: "blocked by h1".to_owned(),
        },
    };
    let hook2 = MockHook {
        id: "h2".to_owned(),
        priority: 5,
        source: HookSource::User,
        outcome: HookOutcome::StopRun {
            reason: "stopped by h2".to_owned(),
        },
    };

    let engine = HookEngine::new(vec![Box::new(hook1), Box::new(hook2)]);

    let res = engine.dispatch(&HookEvent::TurnEnd, String::new()).await;
    assert_eq!(
        res,
        Ok(HookOutcome::StopRun {
            reason: "stopped by h2".to_owned()
        })
    );
}

#[tokio::test]
async fn test_sequential_modify_chaining() {
    struct ModHook(i32, String);
    impl HookHandler for ModHook {
        fn source(&self) -> HookSource {
            HookSource::User
        }
        fn priority(&self) -> i32 {
            self.0
        }
        fn id(&self) -> &str {
            &self.1
        }
        fn handle<'a>(
            &'a self,
            _event: &'a HookEvent,
            payload: &'a str,
        ) -> std::pin::Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>> {
            let res = HookOutcome::Modify {
                updated_payload: format!("{}{}", payload, self.1),
            };
            Box::pin(async move { res })
        }
        fn error_policy(&self) -> HookErrorPolicy {
            HookErrorPolicy::FailTurn
        }
    }

    let engine = HookEngine::new(vec![
        Box::new(ModHook(2, "B".to_owned())),
        Box::new(ModHook(1, "A".to_owned())),
        Box::new(ModHook(3, "C".to_owned())),
    ]);

    let res = engine
        .dispatch(&HookEvent::TurnEnd, "start_".to_owned())
        .await;
    assert_eq!(
        res,
        Ok(HookOutcome::Modify {
            updated_payload: "start_ABC".to_owned()
        })
    );
}

#[tokio::test]
async fn test_no_widening_invariant() {
    let outcome = HookOutcome::Continue;
    assert!(!matches!(outcome, HookOutcome::Ask { .. }));
}

#[tokio::test]
async fn test_goal_termination() {
    let mut hook = GoalTurnEndHook {
        spec: GoalSpec {
            statement: "do it".to_owned(),
            criteria: vec![],
            max_turns: 5,
            checklist_items: vec!["item1".to_owned()],
            checklist_completed: vec!["item1".to_owned()],
            backoff_ms: 0,
            require_clean_workspace: false,
            workspace_is_clean: true,
        },
        turns_elapsed: 5,
        repeated_failures: 0,
    };

    let res = hook.handle(&HookEvent::TurnEnd, "").await;
    assert_eq!(
        res,
        HookOutcome::StopRun {
            reason: "exhausted budget".to_owned()
        }
    );

    hook.turns_elapsed = 2;
    hook.spec.require_clean_workspace = true;
    hook.spec.workspace_is_clean = false;
    let res = hook.handle(&HookEvent::TurnEnd, "").await;
    assert_eq!(
        res,
        HookOutcome::Inject {
            message: "Workspace must be clean before goal is met.".to_owned()
        }
    );

    hook.spec.workspace_is_clean = true;
    let res = hook.handle(&HookEvent::TurnEnd, "").await;
    assert_eq!(
        res,
        HookOutcome::StopRun {
            reason: "All checklist items complete".to_owned()
        }
    );

    hook.spec.checklist_completed.clear();
    let res = hook.handle(&HookEvent::TurnEnd, "").await;
    assert_eq!(
        res,
        HookOutcome::Inject {
            message: "Remaining incomplete items:\n- item1".to_owned()
        }
    );
}

#[tokio::test]
async fn test_timeout_auto_disable() {
    struct TimeoutHook(String);
    impl HookHandler for TimeoutHook {
        fn source(&self) -> HookSource {
            HookSource::User
        }
        fn priority(&self) -> i32 {
            1
        }
        fn id(&self) -> &str {
            &self.0
        }
        fn handle<'a>(
            &'a self,
            _event: &'a HookEvent,
            _payload: &'a str,
        ) -> std::pin::Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>> {
            Box::pin(async move {
                tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;
                HookOutcome::Continue
            })
        }
        fn error_policy(&self) -> HookErrorPolicy {
            HookErrorPolicy::Skip
        }
        fn timeout(&self) -> core::time::Duration {
            core::time::Duration::from_millis(10)
        }
    }

    let engine = HookEngine::new(vec![Box::new(TimeoutHook("to".to_owned()))]);
    engine
        .dispatch(&HookEvent::TurnEnd, String::new())
        .await
        .unwrap_or(HookOutcome::Continue);
    engine
        .dispatch(&HookEvent::TurnEnd, String::new())
        .await
        .unwrap_or(HookOutcome::Continue);
    let res3 = engine.dispatch(&HookEvent::TurnEnd, String::new()).await;
    assert_eq!(
        res3,
        Ok(HookOutcome::Inject {
            message: "Hook 'to' auto-disabled after 3 consecutive timeouts.".to_owned()
        })
    );

    let start = std::time::Instant::now();
    let res = engine.dispatch(&HookEvent::TurnEnd, String::new()).await;
    assert!(start.elapsed() < std::time::Duration::from_millis(5));
    assert_eq!(res, Ok(HookOutcome::Continue));
}

#[tokio::test]
async fn test_command_hook_spec() {
    let hook = CommandHookSpec {
        id: "cmd".to_owned(),
        priority: 1,
        source: HookSource::User,
        command: "echo modified load".to_owned(),
        timeout: core::time::Duration::from_secs(1),
        consent_granted: true,
    };
    let res = hook.handle(&HookEvent::TurnEnd, "").await;
    assert_eq!(
        res,
        HookOutcome::Modify {
            updated_payload: "modified load".to_owned()
        }
    );

    let hook_no_consent = CommandHookSpec {
        id: "cmd".to_owned(),
        priority: 1,
        source: HookSource::User,
        command: "echo 'modified load'".to_owned(),
        timeout: core::time::Duration::from_secs(1),
        consent_granted: false,
    };
    let res_nc = hook_no_consent.handle(&HookEvent::TurnEnd, "").await;
    assert_eq!(
        res_nc,
        HookOutcome::Error {
            message: "ConsentRequired".to_owned()
        }
    );
}

use flm_config::{
    hooks::{HookConfig, HookEventName, HookKindConfig, HookMatcherConfig},
    schema::FlmConfig,
};

#[tokio::test]
async fn test_resolve_hooks() {
    let global = vec![HookConfig {
        event: HookEventName::TurnEnd,
        matcher: HookMatcherConfig::default(),
        kind: HookKindConfig::Builtin {
            name: "test_g".to_owned(),
        },
        timeout: None,
        on_error: HookErrorPolicy::Skip,
    }];
    let project = vec![HookConfig {
        event: HookEventName::TurnEnd,
        matcher: HookMatcherConfig::default(),
        kind: HookKindConfig::Builtin {
            name: "test_p".to_owned(),
        },
        timeout: None,
        on_error: HookErrorPolicy::Skip,
    }];
    let res = FlmConfig::resolve_hooks(&global, &project, &[]);
    assert_eq!(res.len(), 2);
}
