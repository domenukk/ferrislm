//! CPU reference device and execution engine for Flm.

pub mod buffer;
pub mod device;
pub mod dispatch;
pub mod recorder;

pub use buffer::CpuBuffer;
pub use device::{CPU_DEVICE_CAPS, CpuDevice};
pub use dispatch::{ALL_CANONICAL_KERNELS, ALL_REGISTERED_KERNEL_IDS, CanonicalKernel, CpuKernel};
pub use recorder::{CpuCommandRecorder, CpuSubmission};
