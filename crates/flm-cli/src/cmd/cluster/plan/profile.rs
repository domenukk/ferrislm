//! Model profiling (Strata pack, primary GGUF with exact bpw measurement, `SafeTensors`, presets)
//! and output formatting (TOML bundle, aligned terminal table) for `flm cluster plan`.

#![forbid(unsafe_code)]

use std::{fmt::Write as _, fs::File, io::BufReader, path::Path};

use flm_common::{Error, Result};
use flm_model::strata::{
    config::{
        StrataModelJson, parse_native_experts_txt, parse_pack_index_txt, parse_skeleton_geometry,
    },
    gguf_header::parse_gguf_v3_header,
    session::StrataEngine,
};
use flm_runtime::cluster_planner::{
    BITS_PER_WEIGHT_Q4_K, BYTES_PER_GIB, BYTES_PER_MIB_U64, LayerCostProfile, LayerStateKind,
    ModelShardingProfile, PRESET_DEEPSEEK_V3_671B, PRESET_QWEN3_5_397B_A17B,
    PRESET_QWEN3_8_FLASH_NEXT, PRESET_QWEN3_NEXT_80B_A3B, PlannedNodeRole, PlannedPhoneAssignment,
    QWEN4EXP_PLE_TABLE_Q4_0_BYTES,
};
use flm_safetensors::gguf::GgufMappedStore;

use super::ClusterPlanCommandReport;

const BYTES_PER_KIB: u64 = 1024;
const F32_BYTES: u64 = 4;
const MAX_INLINE_SHARD_PREVIEW: usize = 2;
const BITS_PER_BYTE_F64: f64 = 8.0;
const GGUF_MIN_BPW: f64 = 0.5;
const GGUF_MAX_BPW: f64 = 32.0;

const STRATA_FILE_MODEL_JSON: &str = "model.json";
const STRATA_FILE_SKELETON_GGUF: &str = "model-skeleton.gguf";
const STRATA_FILE_EXPERTS_TXT: &str = "native_experts.txt";
const STRATA_FILE_INDEX_TXT: &str = "index.txt";
const STRATA_FILE_DENSE_BIN: &str = "dense.bin";
const STRATA_FILE_EXPERTS_BIN: &str = "experts.bin";
const STRATA_FILE_LATENT_DENSE_Q4_BIN: &str = "latent_dense_q4.bin";
const STRATA_DEFAULT_BPW: f64 = 3.5;

pub(super) fn format_role_label(role: &PlannedNodeRole) -> String {
    match role {
        PlannedNodeRole::HeadAndPrimary { stage_index } => format!("head+stage{stage_index}"),
        PlannedNodeRole::HeadCoordinator => "coordinator".to_owned(),
        PlannedNodeRole::PrimaryWorker { stage_index } => format!("worker[{stage_index}]"),
        PlannedNodeRole::StandbyReplica { primary_name } => format!("standby({primary_name})"),
        PlannedNodeRole::Spare => "spare".to_owned(),
    }
}

pub(super) fn u64_to_f64_approx(val: u64) -> f64 {
    const U32_MODULUS_F64: f64 = 4_294_967_296.0;
    let [b0, b1, b2, b3, b4, b5, b6, b7] = val.to_le_bytes();
    let low = u32::from_le_bytes([b0, b1, b2, b3]);
    let high = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(high).mul_add(U32_MODULUS_F64, f64::from(low))
}

pub(super) fn format_bytes_compact(bytes: u64) -> String {
    let bytes_f64 = u64_to_f64_approx(bytes);
    if bytes >= BYTES_PER_GIB {
        format!("{:.2} GiB", bytes_f64 / u64_to_f64_approx(BYTES_PER_GIB))
    } else if bytes >= BYTES_PER_MIB_U64 {
        format!(
            "{:.1} MiB",
            bytes_f64 / u64_to_f64_approx(BYTES_PER_MIB_U64)
        )
    } else if bytes >= BYTES_PER_KIB {
        format!("{:.1} KiB", bytes_f64 / u64_to_f64_approx(BYTES_PER_KIB))
    } else {
        format!("{bytes} B")
    }
}

fn profile_strata_pack_dir(dir: &Path, bits_override: Option<f64>) -> Result<ModelShardingProfile> {
    let skeleton_path = dir.join(STRATA_FILE_SKELETON_GGUF);
    let skel_file = File::open(&skeleton_path).map_err(|err| {
        Error::Config(format!(
            "failed opening Strata skeleton '{}': {err}",
            skeleton_path.display()
        ))
    })?;
    let skel_len = skel_file.metadata()?.len();
    let mut reader = BufReader::new(skel_file);
    let hdr = parse_gguf_v3_header(&mut reader, skel_len, STRATA_FILE_SKELETON_GGUF)?;
    let geom = parse_skeleton_geometry(&hdr)?;

    let experts_txt_path = dir.join(STRATA_FILE_EXPERTS_TXT);
    let experts_txt = std::fs::read_to_string(&experts_txt_path)?;
    let experts = parse_native_experts_txt(&experts_txt, &geom)?;

    let index_txt_path = dir.join(STRATA_FILE_INDEX_TXT);
    let index_txt = std::fs::read_to_string(&index_txt_path)?;
    let index_summary = parse_pack_index_txt(&index_txt)?;

    let model_json_path = dir.join(STRATA_FILE_MODEL_JSON);
    let fallback_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("strata-model")
        .to_owned();
    let model_name = if model_json_path.is_file() {
        let bytes = std::fs::read(&model_json_path)?;
        let meta: StrataModelJson = serde_json::from_slice(&bytes).map_err(|err| {
            Error::Config(format!(
                "failed parsing Strata '{}': {err}",
                model_json_path.display()
            ))
        })?;
        if !meta.model_name.trim().is_empty() {
            meta.model_name
        } else if !meta.display_name.trim().is_empty() {
            meta.display_name
        } else {
            fallback_name
        }
    } else {
        fallback_name
    };

    let effective_bpw = bits_override.unwrap_or(STRATA_DEFAULT_BPW);
    let scale_num_bpw = bits_override.map(|target| target / STRATA_DEFAULT_BPW);
    let scale_bytes = |base: u64| -> u64 {
        match scale_num_bpw {
            Some(ratio) => {
                let scaled = (u64_to_f64_approx(base) * ratio).ceil();
                if scaled.is_finite() && scaled > 0.0 {
                    format!("{scaled:.0}").parse::<u64>().unwrap_or(base)
                } else {
                    base
                }
            }
            None => base,
        }
    };

    let embed_est =
        scale_bytes(((geom.n_vocab as u64).saturating_mul(geom.n_embd as u64)).div_euclid(2))
            .min(index_summary.pool_bytes.div_euclid(3));
    let head_est = embed_est.saturating_add((geom.n_embd as u64).saturating_mul(F32_BYTES));
    let remaining_dense =
        scale_bytes(index_summary.pool_bytes).saturating_sub(embed_est.saturating_add(head_est));
    let per_layer_dense = remaining_dense.div_ceil(geom.n_layers.max(1) as u64);

    let gdn_fixed_state = (geom.ssm_v_heads as u64)
        .saturating_mul(geom.ssm_state_size as u64)
        .saturating_mul(geom.ssm_state_size as u64)
        .saturating_mul(F32_BYTES)
        .saturating_add(
            (geom.ssm_conv_channels as u64)
                .saturating_mul(geom.ssm_d_conv.saturating_sub(1) as u64)
                .saturating_mul(F32_BYTES),
        );

    let has_latent_dense_q4 = dir.join(STRATA_FILE_LATENT_DENSE_Q4_BIN).is_file();
    let mut layer_shards = vec![
        STRATA_FILE_DENSE_BIN.to_owned(),
        STRATA_FILE_EXPERTS_BIN.to_owned(),
    ];
    if has_latent_dense_q4 {
        layer_shards.push(STRATA_FILE_LATENT_DENSE_Q4_BIN.to_owned());
    }

    let mut layers = Vec::with_capacity(geom.n_layers);
    for (layer_idx, exp_spec) in experts.layers.iter().enumerate() {
        let attention_kind = if geom.is_qsa_layer(layer_idx) {
            LayerStateKind::KvAttention {
                kv_heads: geom.n_head_kv,
                head_dim: geom.head_dim,
                sliding_window: None,
            }
        } else {
            LayerStateKind::LinearRecurrent {
                fixed_state_bytes: gdn_fixed_state,
            }
        };
        let one_blob = scale_bytes(exp_spec.blob_bytes as u64);
        let all_routed = one_blob.saturating_mul(geom.n_expert as u64);
        let active_routed = one_blob.saturating_mul(geom.n_expert_used as u64);
        layers.push(LayerCostProfile {
            layer_index: layer_idx,
            attention_kind,
            is_moe: true,
            total_experts: geom.n_expert,
            active_experts: geom.n_expert_used,
            resident_weight_bytes: per_layer_dense.saturating_add(all_routed),
            active_weight_bytes_per_token: per_layer_dense.saturating_add(active_routed),
            shard_files: layer_shards.clone(),
        });
    }

    let ple_file = dir.join(flm_get::STRATA_FILE_PLE_FP8_GGUF);
    let ple_disk_bytes = match std::fs::metadata(&ple_file) {
        Ok(meta) => meta.len(),
        Err(_missing) => {
            if geom.ple.layers.is_empty() {
                0
            } else {
                QWEN4EXP_PLE_TABLE_Q4_0_BYTES
            }
        }
    };
    let ple_shards = if ple_file.is_file() {
        vec![flm_get::STRATA_FILE_PLE_FP8_GGUF.to_owned()]
    } else {
        Vec::new()
    };
    let mut head_shards = vec![
        STRATA_FILE_DENSE_BIN.to_owned(),
        STRATA_FILE_SKELETON_GGUF.to_owned(),
    ];
    if has_latent_dense_q4 {
        head_shards.push(STRATA_FILE_LATENT_DENSE_Q4_BIN.to_owned());
    }
    Ok(ModelShardingProfile {
        model_name,
        architecture: flm_model::strata::config::STRATA_ARCH_QWEN4EXP.to_owned(),
        bits_per_weight: effective_bpw,
        hidden_size: geom.n_embd,
        hc_count: geom.hc_count.max(1),
        vocab_size: geom.n_vocab,
        max_position_embeddings: geom.trained_context_len,
        tie_word_embeddings: false,
        embed_weight_bytes: embed_est,
        head_weight_bytes: head_est,
        mtp_layers: 0,
        mtp_bytes: 0,
        ple_layers: geom.ple.layers,
        ple_table_bytes: ple_disk_bytes,
        embed_shard_files: head_shards.clone(),
        head_shard_files: head_shards,
        mtp_shard_files: Vec::new(),
        ple_shard_files: ple_shards,
        layers,
    })
}

fn compute_gguf_effective_bpw(gguf_path: &Path) -> Option<f64> {
    let store = match GgufMappedStore::open(gguf_path) {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(path = %gguf_path.display(), error = %err, "Failed opening GGUF to measure effective bpw");
            return None;
        }
    };
    let mut total_bytes = 0u64;
    let mut total_elems = 0u64;
    for desc in store.tensors().values() {
        total_bytes = total_bytes.saturating_add(desc.byte_len as u64);
        let mut elems = 1u64;
        for &dim in &desc.dimensions {
            elems = elems.saturating_mul(dim);
        }
        total_elems = total_elems.saturating_add(elems);
    }
    if total_bytes == 0 || total_elems == 0 {
        return None;
    }
    let bpw = (u64_to_f64_approx(total_bytes) * BITS_PER_BYTE_F64) / u64_to_f64_approx(total_elems);
    (bpw.is_finite() && bpw > 0.0).then(|| bpw.clamp(GGUF_MIN_BPW, GGUF_MAX_BPW))
}

pub(super) fn resolve_model_profile(
    model_arg: &str,
    arch_hint: Option<&str>,
    bits_override: Option<f64>,
) -> Result<ModelShardingProfile> {
    let trimmed = model_arg.trim();
    if trimmed.is_empty() {
        return Err(Error::Config(
            "`flm cluster plan --model` cannot be empty".to_owned(),
        ));
    }
    let raw_path = Path::new(trimmed);
    let resolved_path = if raw_path.exists() {
        Some(raw_path.to_path_buf())
    } else {
        let candidate = crate::backend::resolve_model_dir(raw_path);
        candidate.exists().then_some(candidate)
    };
    if let Some(path) = resolved_path {
        if path.is_dir() && StrataEngine::is_strata_pack_dir(&path) {
            return profile_strata_pack_dir(&path, bits_override);
        }
        // Prefer primary `.gguf` when the directory contains a GGUF checkpoint and no `.safetensors`
        // weights (e.g. `gpt-oss-20b-q4km` with a HuggingFace BF16 `config.json`, or `qwen3.5-9b-q4km`
        // with a sibling lazy `mmproj-BF16.gguf`).
        if let Some(gguf_path) = crate::backend::gguf::resolve_gguf_entry(&path) {
            let mut profile =
                ModelShardingProfile::from_model_dir(&gguf_path, arch_hint, bits_override)?;
            if path.is_dir()
                && let Some(dir_name) = path.file_name().and_then(|os| os.to_str())
                && !dir_name.trim().is_empty()
            {
                dir_name.clone_into(&mut profile.model_name);
            }
            if bits_override.is_none()
                && let Some(measured_bpw) = compute_gguf_effective_bpw(&gguf_path)
            {
                profile.bits_per_weight = measured_bpw;
            }
            return Ok(profile);
        }
        return ModelShardingProfile::from_model_dir(&path, arch_hint, bits_override);
    }

    let looks_like_fs_path = trimmed.contains('/')
        || trimmed.contains('\\')
        || raw_path.extension().is_some_and(|ext| {
            ext.eq_ignore_ascii_case("gguf")
                || ext.eq_ignore_ascii_case("safetensors")
                || ext.eq_ignore_ascii_case("json")
        });
    if looks_like_fs_path {
        return Err(Error::Config(format!(
            "model path '{trimmed}' does not exist; pass a local model directory or preset (`{PRESET_DEEPSEEK_V3_671B}`, `{PRESET_QWEN3_NEXT_80B_A3B}`, `{PRESET_QWEN3_5_397B_A17B}`, `{PRESET_QWEN3_8_FLASH_NEXT}`)"
        )));
    }
    ModelShardingProfile::from_preset(trimmed, bits_override.unwrap_or(BITS_PER_WEIGHT_Q4_K))
}

fn format_shards_cell(node: &PlannedPhoneAssignment) -> String {
    if node.shard_files.is_empty() {
        return "-".to_owned();
    }
    if node.shard_files.len() <= MAX_INLINE_SHARD_PREVIEW {
        return node.shard_files.join(", ");
    }
    let head_names: Vec<&str> = node
        .shard_files
        .iter()
        .take(MAX_INLINE_SHARD_PREVIEW)
        .map(String::as_str)
        .collect();
    format!(
        "{} files ({}, ...)",
        node.shard_files.len(),
        head_names.join(", ")
    )
}

fn append_line(buf: &mut String, args: std::fmt::Arguments<'_>) {
    if let Err(err) = buf.write_fmt(args).and_then(|()| buf.write_char('\n')) {
        tracing::trace!(%err, "String formatting failed in cluster plan table");
    }
}

/// Formats ready-to-save head `agent.toml` plus TOML-commented per-phone bootstrap commands.
///
/// The entire returned string is valid TOML that parses directly via [`flm_config::FlmConfig::from_toml`].
#[must_use]
pub fn format_cluster_plan_toml_bundle(report: &ClusterPlanCommandReport) -> String {
    let mut out = report.head_placement_toml.clone();
    if !out.ends_with('\n') {
        out.push('\n');
    }
    append_line(
        &mut out,
        format_args!(
            "\n# Per-phone selective pull & sparse serve commands ({} phones):",
            report.bootstrap_commands.len()
        ),
    );
    for cmd in &report.bootstrap_commands {
        append_line(&mut out, format_args!("# [{} · {}]", cmd.name, cmd.role));
        if !cmd.shard_files.is_empty() {
            append_line(
                &mut out,
                format_args!("#   shards: {}", cmd.shard_files.join(", ")),
            );
        }
        append_line(&mut out, format_args!("#   {}", cmd.pull_command));
        append_line(&mut out, format_args!("#   {}", cmd.serve_command));
    }
    out
}

/// Formats a solved [`ClusterPlanCommandReport`] as a concise aligned terminal table.
#[must_use]
pub fn format_cluster_plan_table(report: &ClusterPlanCommandReport) -> String {
    let p = &report.plan;
    let perf = &p.perf;
    let mut out = String::new();
    append_line(
        &mut out,
        format_args!(
            "Cluster Plan: {} ({}) | {} layers @ {:.2} bpw | Context: {} tok | Phones: {} (head: {})",
            p.model_name,
            p.architecture,
            p.num_layers,
            p.bits_per_weight,
            p.options.context_len,
            p.assignments.len(),
            p.head_node_name
        ),
    );
    if p.mtp_enabled_on_head {
        append_line(
            &mut out,
            format_args!(
                "Native MTP: enabled on {} ({:.1}x zero-hop head draft -> {:.2} tok/s)",
                p.head_node_name, perf.native_mtp_speedup_x, perf.estimated_native_mtp_tok_per_s
            ),
        );
    }
    append_line(
        &mut out,
        format_args!(
            "{:<10} {:<18} {:<10} {:<11} {:<11} {:<22} {:<24}",
            "Node", "Role", "Layers", "Weights", "KV/State", "RAM Used / Budget", "Shards"
        ),
    );
    for node in &p.assignments {
        let role = format_role_label(&node.role);
        let layers = match (&node.role, node.layers) {
            (PlannedNodeRole::HeadCoordinator, None) => "0..0".to_owned(),
            (_, Some(spec)) => spec.to_string(),
            (_, None) => "-".to_owned(),
        };
        let used_budget = format!(
            "{} / {}",
            format_bytes_compact(node.total_used_bytes),
            format_bytes_compact(node.usable_ram_bytes)
        );
        append_line(
            &mut out,
            format_args!(
                "{:<10} {:<18} {:<10} {:<11} {:<11} {:<22} {:<24}",
                node.name,
                role,
                layers,
                format_bytes_compact(node.resident_weight_bytes),
                format_bytes_compact(node.state_bytes),
                used_budget,
                format_shards_cell(node)
            ),
        );
    }

    append_line(
        &mut out,
        format_args!(
            "\nTransport: Wire DType={} | Topology={} | Hop Payload={} (decode), {} (microbatch={} tok) | Standby Replicas={}",
            perf.resolved_activation_dtype,
            p.options.topology,
            format_bytes_compact(perf.decode_wire_bytes_per_hop),
            format_bytes_compact(perf.prefill_microbatch_wire_bytes_per_hop),
            p.options.prefill_microbatch_tokens,
            perf.standby_replica_count
        ),
    );
    append_line(
        &mut out,
        format_args!(
            "Throughput: Prefill TTFT ({} tok)={:.0} ms pipelined vs {:.0} ms seq ({:.2}x) | Decode={:.2} tok/s | Speculative (K={})={:.2} tok/s",
            p.options.prompt_tokens_estimate,
            perf.estimated_prefill_ttft_pipelined_ms,
            perf.estimated_prefill_ttft_sequential_ms,
            perf.prefill_pipeline_speedup_x,
            perf.estimated_decode_tok_per_s,
            p.options.speculative_draft_k,
            perf.estimated_speculative_tok_per_s
        ),
    );

    if let Some(sample_worker) = report
        .bootstrap_commands
        .iter()
        .find(|c| c.role.starts_with("worker["))
        .or_else(|| report.bootstrap_commands.first())
    {
        append_line(
            &mut out,
            format_args!(
                "Bootstrap ({}): `{}` && `{}` (pass `--emit-toml` or `--emit-bootstrap` for all phones)",
                sample_worker.name, sample_worker.pull_command, sample_worker.serve_command
            ),
        );
    }
    for note in &p.advisories {
        append_line(&mut out, format_args!("Note: {note}"));
    }
    out.trim_end_matches('\n').to_owned()
}
