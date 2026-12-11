//! Workspace wiring shared by `AgentLoop` integration tests: the loop refuses to execute tools
//! without a configured workspace root (`L164.B.3`), so test registries are scoped to this crate's
//! integration-test temp directory.

use flm_agent::{SharedWorkspaceContext, WorkspaceContext, registry::ToolRegistry};

/// Returns `registry` with its workspace rooted at `CARGO_TARGET_TMPDIR`.
pub(crate) fn with_test_workspace(mut registry: ToolRegistry) -> ToolRegistry {
    let ctx = WorkspaceContext::new(env!("CARGO_TARGET_TMPDIR"))
        .expect("CARGO_TARGET_TMPDIR is a valid workspace root");
    registry.set_workspace_context(SharedWorkspaceContext::new(ctx));
    registry
}
