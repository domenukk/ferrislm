#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub mod caps;
pub mod deadline;
pub mod device;
pub mod error;
pub mod manifest;
pub mod source;
pub mod ticket;
pub mod tier;

#[cfg(feature = "conformance")]
pub mod conformance;

#[cfg(feature = "conformance")]
pub use crate::conformance::run_oracle_conformance;
pub use crate::{
    caps::GraphCaps,
    deadline::{Deadline, DeadlineStatus},
    device::{GraphDevice, PreparedGraph},
    error::{GraphError, Result},
    manifest::{
        ArtifactDimensions, ArtifactManifest, ArtifactTolerance, ManifestEntry, RequantMeta,
        RequantScheme, load_manifest_and_resolve_sidecar,
    },
    source::GraphSource,
    ticket::{Ticket, TicketAllocator},
    tier::{BackendId, OracleTier, ParseBackendError, ParseTierError},
};
