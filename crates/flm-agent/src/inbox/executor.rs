#![forbid(unsafe_code)]
//! Parallel Read-Only Tool Wave Execution (`ToolExecutor::partition_waves`, `SideEffectClass`, `L83.D.1`).
//!
//! Partitions a step's parsed tool calls into execution waves so consecutive
//! [`SideEffectClass::Pure`] and [`SideEffectClass::ReadOnly`] tool calls execute concurrently
//! via `futures::future::join_all` while [`SideEffectClass::Mutating`] and
//! [`SideEffectClass::ExternalIo`] calls execute in serial single-call waves after the preceding
//! read-only wave barrier.

use serde::{Deserialize, Serialize};

use crate::{
    parser::ParsedToolCall, permission::Permission, registry::ToolRegistry, types::ToolName,
};

impl crate::ownership::AsyncTaskKind {
    /// Canonical alias for [`Self::BackgroundJob`] used by backgrounded tool bridges.
    // NOLINT: PascalCase associated constant matching enum variant naming convention
    #[expect(
        non_upper_case_globals,
        reason = "PascalCase associated constant matching enum variant naming convention"
    )]
    pub const BackgroundTool: Self = Self::BackgroundJob;
}

/// Side-effect classification governing whether a tool call may run concurrently inside a
/// read-only wave or requires a serial barrier (`L83.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SideEffectClass {
    /// Deterministic computation with zero I/O or state mutation (`Permission::Pure`).
    Pure,
    /// Local read-only inspection (`Permission::ReadLocal`, e.g. `file_read`, `grep`, `glob`, `read_observation`).
    ReadOnly,
    /// Local workspace or configuration mutation (`Permission::WriteLocal`, `Permission::ConfigWrite`).
    Mutating,
    /// External network or subprocess side effect (`Permission::Network`, `Permission::Dangerous`).
    ExternalIo,
}

impl SideEffectClass {
    /// Returns `true` if calls of this class can execute concurrently inside a parallel read-only wave (`L83.D.1`).
    #[must_use]
    pub const fn is_parallel_safe(self) -> bool {
        matches!(self, Self::Pure | Self::ReadOnly)
    }
}

/// Classifies a [`ParsedToolCall`] into its [`SideEffectClass`] from `registry` (`L83.D.1`).
#[must_use]
pub fn classify_tool_side_effect(
    registry: &ToolRegistry,
    call: &ParsedToolCall,
) -> SideEffectClass {
    let Ok(tool_name) = ToolName::try_new(&call.name) else {
        return SideEffectClass::ExternalIo;
    };
    let Some(tool) = registry.get(&tool_name) else {
        return if registry.contains(&tool_name) {
            SideEffectClass::Pure
        } else {
            SideEffectClass::ExternalIo
        };
    };
    match tool.permission() {
        Permission::Pure => SideEffectClass::Pure,
        Permission::ReadLocal => SideEffectClass::ReadOnly,
        Permission::WriteLocal | Permission::ConfigWrite => SideEffectClass::Mutating,
        Permission::Network | Permission::Dangerous => SideEffectClass::ExternalIo,
    }
}

/// A contiguous wave of tool calls produced by [`ToolExecutor::partition_waves`] (`L83.D.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolExecutionWave {
    /// `true` when all calls in this wave are [`SideEffectClass::Pure`] or [`SideEffectClass::ReadOnly`]
    /// and may run concurrently; `false` for a serial barrier wave (`Mutating` or `ExternalIo`).
    pub is_parallel_read_only: bool,
    /// Ordered `(original_index, SideEffectClass, ParsedToolCall)` entries in this wave.
    pub calls: Vec<(usize, SideEffectClass, ParsedToolCall)>,
}

/// Wave-partitioning tool execution planner (`L83.D.1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ToolExecutor;

impl ToolExecutor {
    /// Partitions `calls` into consecutive parallel read-only waves (`Pure` / `ReadOnly`) and
    /// serial single-call barrier waves (`Mutating` / `ExternalIo`), preserving original call indices (`L83.D.1`).
    #[must_use]
    pub fn partition_waves(
        registry: &ToolRegistry,
        calls: &[ParsedToolCall],
    ) -> Vec<ToolExecutionWave> {
        let mut waves: Vec<ToolExecutionWave> = Vec::new();
        let mut current_readonly: Vec<(usize, SideEffectClass, ParsedToolCall)> = Vec::new();

        for (idx, call) in calls.iter().enumerate() {
            let class = classify_tool_side_effect(registry, call);
            if class.is_parallel_safe() {
                current_readonly.push((idx, class, call.clone()));
            } else {
                if !current_readonly.is_empty() {
                    waves.push(ToolExecutionWave {
                        is_parallel_read_only: true,
                        calls: std::mem::take(&mut current_readonly),
                    });
                }
                waves.push(ToolExecutionWave {
                    is_parallel_read_only: false,
                    calls: vec![(idx, class, call.clone())],
                });
            }
        }

        if !current_readonly.is_empty() {
            waves.push(ToolExecutionWave {
                is_parallel_read_only: true,
                calls: current_readonly,
            });
        }

        waves
    }
}
