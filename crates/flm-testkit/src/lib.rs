#![doc = include_str!("../README.md")]
#![recursion_limit = "256"]

pub mod budget;
pub mod chaos_proxy;
pub mod counting_alloc;
pub mod e2e_models;
pub mod golden;
pub mod gpu;
pub mod llama_cpp_oracle;
pub mod mem_guard;
#[cfg(feature = "serve")]
pub mod mock_backend;
pub mod rng;
pub mod smoke_matrix;
pub mod tiny;
pub mod tiny_model;
pub mod tiny_tokenizer;
pub mod tolerance;
pub mod vt100_screen_buffer;

pub use budget::{
    BUDGET_ACTIVATIONS_SCRATCH_BYTES, BUDGET_RESIDENT_WEIGHTS_BYTES, DEFAULT_EXPERT_LRU_SLOTS,
    DEFAULT_MAX_CONTEXT_LEN, EXPERT_BUNDLE_BYTES, HARD_CEILING_BYTES, MemoryBudget,
};
pub use chaos_proxy::{ChaosFaultRule, ChaosProxyTelemetry, ChaosTcpProxy};
pub use counting_alloc::CountingAllocator;
pub use golden::{GoldenError, GoldenFixture, GoldenVector, golden_dir};
pub use gpu::{
    DEVICE_NAME_CPU, DEVICE_NAME_VULKAN, DEVICE_NAME_WGPU, ENV_REQUIRE_GPU, ENV_TEST_REAL_WEIGHTS,
    SkippedTestDevice, real_weights_enabled, require_gpu_env, warn_gpu_skip, warn_no_gpu,
};
#[cfg(feature = "devices")]
pub use gpu::{TestDevice, devices_under_test, devices_under_test_with_skips};
pub use llama_cpp_oracle::*;
pub use mem_guard::MemoryGuard;
#[cfg(feature = "serve")]
pub use mock_backend::{
    DEFAULT_MODEL_NAME, EmitDirective, MOCK_DEFAULT_RESPONSE, MockBackend, MockDirective,
    MockScript, MockScriptBuilder, MockScriptError, REASON_END_OF_SEQUENCE, REASON_LENGTH,
    REASON_STOP, REASON_TOOL_CALLS, ScriptLoopMode, TAG_THINK_END, TAG_THINK_START,
    TAG_TOOL_CALL_END, TAG_TOOL_CALL_START,
};
pub use smoke_matrix::{
    DEFAULT_SMOKE_SEED, SMOKE_HIDDEN_SIZE, SMOKE_INTERMEDIATE_SIZE, SMOKE_NUM_LAYERS,
    SMOKE_VOCAB_SIZE, SmokeArchFamily, SmokeCheckpointSpec, SmokeMatrixError, SmokeMatrixRegistry,
    write_random_synthetic_checkpoint,
};
pub use tiny::*;
pub use tiny_model::{
    MAX_TEST_BUFFER_BYTES, MAX_TEST_COLS, MAX_TEST_ROWS, TinyModelSpec, is_within_test_bounds,
};
pub use tolerance::{
    TOL_CPU_GPU_F16, TOL_CPU_GPU_F32, TOL_DEQUANT_REAL_EXPERT_MAX_ABS, TOL_GREEDY_TOKENS_MIN_64,
    TOL_MLX_FORWARD_LOGITS, TOL_MLX_OP_BF16, TOL_STREAMING_EQUIVALENCE, assert_max_abs,
    assert_rel_l2, assert_rel_l2_f16, is_within_tolerance, max_abs_diff, rel_l2, rel_l2_f16,
};
pub use vt100_screen_buffer::{
    VT100_STANDARD_COLS, VT100_STANDARD_ROWS, VT100_WIDE_COLS, VT100_WIDE_ROWS,
    Vt100BoxDrawingKind, Vt100Cell, Vt100CursorPosition, Vt100RgbColor, Vt100ScreenBuffer,
    Vt100ScreenDimensions, Vt100ScrollRegion,
};
