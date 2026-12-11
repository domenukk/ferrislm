#![forbid(unsafe_code)]
//! User approval providers and authorization interfaces.

use std::{fmt, future::Future, pin::Pin};

use crate::{parser::ParsedToolCall, permission::Permission};

/// Boxed pinned future returned by an approval provider.
pub type ApprovalFuture<'a> = Pin<Box<dyn Future<Output = bool> + Send + 'a>>;

/// Trait for querying user approval on sensitive tool calls.
pub trait ApprovalProvider: Send + Sync {
    /// Requests approval for an individual tool call.
    fn request_approval<'a>(
        &'a self,
        tool_call: &'a ParsedToolCall,
        permission: Permission,
    ) -> ApprovalFuture<'a>;
}

/// An approval provider that automatically grants all requests.
#[derive(Debug, Clone, Copy, Default)]
pub struct AutoApprover;

impl ApprovalProvider for AutoApprover {
    fn request_approval<'a>(
        &'a self,
        _tool_call: &'a ParsedToolCall,
        _permission: Permission,
    ) -> ApprovalFuture<'a> {
        Box::pin(std::future::ready(true))
    }
}

/// Default headless approval provider used when no custom [`ApprovalProvider`] is attached (`SEC-11`).
///
/// Approves non-dangerous tools on untainted runs while refusing to auto-approve
/// [`Permission::Dangerous`] or [`Permission::ConfigWrite`] without an explicit user approver or `Yolo` mode.
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultHeadlessApprover;

impl ApprovalProvider for DefaultHeadlessApprover {
    fn request_approval<'a>(
        &'a self,
        _tool_call: &'a ParsedToolCall,
        permission: Permission,
    ) -> ApprovalFuture<'a> {
        let allowed = !matches!(permission, Permission::Dangerous | Permission::ConfigWrite);
        Box::pin(std::future::ready(allowed))
    }
}

/// An approval provider that automatically denies all requests.
#[derive(Debug, Clone, Copy, Default)]
pub struct AutoDenier;

impl ApprovalProvider for AutoDenier {
    fn request_approval<'a>(
        &'a self,
        _tool_call: &'a ParsedToolCall,
        _permission: Permission,
    ) -> ApprovalFuture<'a> {
        Box::pin(std::future::ready(false))
    }
}

/// A closure-backed synchronous approval provider.
pub struct FnApprovalProvider<F>
where
    F: Fn(&ParsedToolCall, Permission) -> bool + Send + Sync,
{
    handler: F,
}

impl<F> fmt::Debug for FnApprovalProvider<F>
where
    F: Fn(&ParsedToolCall, Permission) -> bool + Send + Sync,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FnApprovalProvider")
    }
}

impl<F> FnApprovalProvider<F>
where
    F: Fn(&ParsedToolCall, Permission) -> bool + Send + Sync,
{
    /// Creates a new closure-backed approval provider.
    #[must_use]
    pub const fn new(handler: F) -> Self {
        Self { handler }
    }
}

impl<F> ApprovalProvider for FnApprovalProvider<F>
where
    F: Fn(&ParsedToolCall, Permission) -> bool + Send + Sync,
{
    fn request_approval<'a>(
        &'a self,
        tool_call: &'a ParsedToolCall,
        permission: Permission,
    ) -> ApprovalFuture<'a> {
        let decision = (self.handler)(tool_call, permission);
        Box::pin(std::future::ready(decision))
    }
}
