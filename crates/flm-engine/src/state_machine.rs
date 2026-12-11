//! Explicit state machine decode loop and platform drivers (`docs/design/gpu_and_streaming.md` §21.3, L21.8, L67.2).

pub mod adapter;
pub mod drivers;
pub mod finalize;
pub mod generator;
pub mod machine;
pub mod record;
pub mod routing_history;
mod seeded_model;
pub mod slots;
pub mod step;
pub mod sync;

pub use adapter::{
    DEFAULT_YIELD_BUDGET_MS, DeviceAsyncCompletion, ERR_YIELD_BUDGET_ABORTED, GpuCompletion,
    NativePollCompletion, NativePoller, YieldBudget, YieldNow,
};
pub use drivers::{
    decode_step_async, decode_step_async_with_waiter, decode_step_native,
    prefill_intermediate_step_native,
};
pub use finalize::{
    DeviceNanGuardReadback, DeviceSampledTokenReadback, DeviceSamplingSeedPair,
    SUSTAINED_OVERFLOW_THRESHOLD,
};
pub use generator::AsyncTokenGenerator;
pub use machine::DecodeStateMachine;
pub use routing_history::{MAX_ROUTED_LAYERS, RoutedLayerSet};
pub use step::{DecodeStep, LogitsMut, StepOutput};
