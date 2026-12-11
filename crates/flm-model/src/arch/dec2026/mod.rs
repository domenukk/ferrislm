//! Late-2026 and `L198.C` architecture adapters (`Track L208.C`):
//! - `AionArch` (`aion_instruct` / `aion` — per-layer mixed `rope_parameters`)
//! - `InfixArch` (`infix_v1` / `infix` — heterogeneous per-layer SWA / `head_dim` / `kv_heads`)
//! - `KolibriArch` (`kolibri1_1` / `kolibri` — sparse `indexed_attention`)
//! - `OlmicroArch` (`olmicro` — negative-eigenvalue split-conv GDN `linear_allow_neg_eigval`)
//! - `FlungArch` (`black-forest-labs/flung-8b` — continuous `TextDiT` flow-map denoiser)
//! - `NeoChatArch` (`sensenova/SenseNova-U1.6-8B-MoT` — `llm_config` Qwen3 backbone)
//! - `Qwen3TtsArch` (`Qwen/Qwen3-TTS-12Hz` — `talker_config` + 15-codebook `code_predictor`)
//! - `UltravoxArch` (`salesforce-sovereign-intelligence/SOV-Omni-1-Mini` — `text_config` + audio stacking)
//! - `VarloopArch` (`Ouro` / `Huginn` / generic `varloop` — end-to-end `GenericLoopedSchedule` runtime)

pub mod l198_gaps;
pub mod models_2026;
pub mod varloop;

pub use l198_gaps::{AionArch, InfixArch, KolibriArch, OlmicroArch};
pub use models_2026::{FlungArch, NeoChatArch, Qwen3TtsArch, UltravoxArch};
pub use varloop::VarloopArch;
