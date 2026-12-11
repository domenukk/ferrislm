//! Security policy engine, permissions, taint lattice, sandbox, and output quarantine (`L113.B.1`).

/// Auto-mode AI safety classifier and permission broker (`Claude Code` Auto Mode parity).
pub mod auto_classifier;
/// Permission broker interfaces and authorization workflows.
pub mod broker;
/// Tool execution hardening, timeouts, size limits, and sanitization.
pub mod hardening;
/// Target platform capabilities and capability sets for platform tool gating (`L73.A.2`).
pub mod host_capabilities;
/// Permission taxonomy and authorization levels.
pub mod permission;
pub mod policy;
pub mod quarantine;
/// First-class WorkspaceContext and path containment (`L73.A.1`).
pub mod sandbox;
/// Dynamic turn taint join-semilattice and tainted headless approval gating (`L83.C.2`, `L83.D.4`).
pub mod taint;

pub use auto_classifier::*;
pub use hardening::*;
pub use permission::*;
pub use policy::*;
pub use sandbox::*;
pub use taint::*;
