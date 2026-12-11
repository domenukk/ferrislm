//! Header-only zero-mmap inspection and [`StrataFitPlan`] solver for `flm inspect [--plan]` (`L189.B`).

#![forbid(unsafe_code)]

use std::{fs::File, path::Path};

use flm_common::{Error, Result, memory_budget::StrataFitPlan};
use flm_model::strata::{
    StrataExpertFormat, StrataModelJson,
    config::{
        StrataPackByteTotals, build_pack_sizing, parse_native_experts_txt, parse_skeleton_geometry,
    },
    gguf_header::{parse_gguf_v3_header, parse_gguf_v3_header_from_byte_source},
    layout::resolve_trunk_layout,
    ple::validate_ple_header,
    session::probe_strata_device_profile,
    storage::LatentDenseSpec,
};
use flm_safetensors::ByteSource;
use serde::Serialize;

use super::{
    BYTES_PER_GIB, BYTES_PER_MIB, FILE_DU_Q4, FILE_DU_Q8, FILE_MODEL_JSON, FILE_NATIVE_EXPERTS,
    FILE_PLE_GGUF, FILE_SKELETON_GGUF, HEADER_DIVIDER, build_strata_load_options, u64_to_f64,
    usize_to_u64,
};
use crate::cmd::InspectArgs;

fn file_len_opt(path: &Path) -> u64 {
    match std::fs::metadata(path) {
        Ok(m) if m.is_file() => m.len(),
        Ok(_) => 0,
        Err(err) => {
            tracing::trace!(path = %path.display(), error = %err, "optional strata archive absent");
            0
        }
    }
}

#[derive(Debug, Serialize)]
struct StrataInspectPlanJson {
    status: String,
    residency: String,
    du_format: String,
    pin_latent_dense_mmap: bool,
    context_len: usize,
    prefill_chunk: usize,
    ple_cache_bytes: u64,
    keep_lm_head_resident: bool,
    estimated_rss_anon_bytes: u64,
    estimated_peak_rss_bytes: u64,
    effective_budget_bytes: u64,
}

#[derive(Debug, Serialize)]
struct StrataInspectReportJson<'a> {
    model_dir: &'a Path,
    model_name: String,
    architecture: &'static str,
    pack_format: String,
    n_layers: usize,
    gdn_layers: usize,
    qsa_layers: usize,
    ple_layers: Vec<usize>,
    n_embd: usize,
    n_vocab: usize,
    n_expert: usize,
    n_expert_used: usize,
    latent_dim: usize,
    num_groups: usize,
    expert_format: String,
    ple_format: String,
    ple_bytes_per_token: usize,
    ple_table_bytes: u64,
    skeleton_bytes: u64,
    max_packed_layer_bytes: usize,
    experts_bytes: u64,
    latent_dense_q8_bytes: u64,
    latent_dense_q4_bytes: u64,
    plan: Option<StrataInspectPlanJson>,
}

struct ProbedStrataPackHeaders {
    model_json: StrataModelJson,
    skel_bytes: u64,
    geom: flm_model::strata::config::StrataGeometry,
    layout: flm_model::strata::layout::TrunkLayout,
    experts: flm_model::strata::config::StrataExpertsManifest,
    du_probe: LatentDenseSpec,
    q8_bytes: u64,
    q4_bytes: u64,
    ple_bytes: u64,
    ple_meta: flm_model::strata::ple::PleTableMeta,
}

fn probe_remote_strata_headers(base_url: &str) -> Result<ProbedStrataPackHeaders> {
    let (sources, _handles) =
        super::super::strata_remote::open_remote_http_strata_sources(base_url)?;
    let model_json = match sources.model_json.as_deref() {
        Some(raw) => serde_json::from_slice::<StrataModelJson>(raw)
            .map_err(|e| Error::Config(format!("invalid remote {FILE_MODEL_JSON}: {e}")))?,
        None => StrataModelJson::default(),
    };
    let skel_bytes = sources.skeleton_gguf.len();
    let skel_hdr = parse_gguf_v3_header_from_byte_source(
        sources.skeleton_gguf.as_ref(),
        &format!("{base_url}/{FILE_SKELETON_GGUF}"),
    )?;
    let geom = parse_skeleton_geometry(&skel_hdr)?;
    let layout = resolve_trunk_layout(&skel_hdr, &geom)?;
    let native_text = std::str::from_utf8(&sources.native_experts_txt).map_err(|e| {
        Error::Config(format!(
            "remote {FILE_NATIVE_EXPERTS} is not valid UTF-8: {e}"
        ))
    })?;
    let experts = parse_native_experts_txt(native_text, &geom)?;
    let du_is_q4 = matches!(
        sources.latent_dense_format,
        flm_engine::strata_exec::StrataLatentDenseFormat::Q4_0
    );
    let du_len = sources.latent_dense.len();
    let (q8_bytes, q4_bytes) = if du_is_q4 { (0, du_len) } else { (du_len, 0) };
    let du_label = if du_is_q4 { FILE_DU_Q4 } else { FILE_DU_Q8 };
    let du_probe = LatentDenseSpec::from_byte_len(
        du_len,
        geom.n_layers,
        geom.n_embd,
        experts.latent_dim,
        du_is_q4,
        &format!("{base_url}/{du_label}"),
    )?;
    let ple_src = sources.ple_gguf.as_ref().ok_or_else(|| {
        Error::Config(format!(
            "Remote StrataPack '{base_url}' missing {FILE_PLE_GGUF}"
        ))
    })?;
    let ple_bytes = ple_src.len();
    let ple_hdr = parse_gguf_v3_header_from_byte_source(
        ple_src.as_ref(),
        &format!("{base_url}/{FILE_PLE_GGUF}"),
    )?;
    let ple_meta = validate_ple_header(&ple_hdr, &geom.ple)?;
    Ok(ProbedStrataPackHeaders {
        model_json,
        skel_bytes,
        geom,
        layout,
        experts,
        du_probe,
        q8_bytes,
        q4_bytes,
        ple_bytes,
        ple_meta,
    })
}

fn probe_local_strata_headers(dir: &Path) -> Result<ProbedStrataPackHeaders> {
    let model_json_path = dir.join(FILE_MODEL_JSON);
    let model_json = if model_json_path.is_file() {
        let raw = std::fs::read(&model_json_path).map_err(Error::Io)?;
        serde_json::from_slice::<StrataModelJson>(&raw)
            .map_err(|e| Error::Config(format!("invalid {}: {e}", model_json_path.display())))?
    } else {
        StrataModelJson::default()
    };

    let skel_path = dir.join(FILE_SKELETON_GGUF);
    let skel_file = File::open(&skel_path).map_err(Error::Io)?;
    let skel_bytes = skel_file.metadata().map_err(Error::Io)?.len();
    let skel_hdr = parse_gguf_v3_header(&skel_file, skel_bytes, &skel_path.display().to_string())?;
    drop(skel_file);
    let geom = parse_skeleton_geometry(&skel_hdr)?;
    let layout = resolve_trunk_layout(&skel_hdr, &geom)?;

    let native_text = std::fs::read_to_string(dir.join(FILE_NATIVE_EXPERTS)).map_err(Error::Io)?;
    let experts = parse_native_experts_txt(&native_text, &geom)?;

    let q8_path = dir.join(FILE_DU_Q8);
    let q4_path = dir.join(FILE_DU_Q4);
    let q8_bytes = file_len_opt(&q8_path);
    let q4_bytes = file_len_opt(&q4_path);
    let du_probe = if q8_bytes > 0 {
        LatentDenseSpec::from_file_size(
            q8_bytes,
            geom.n_layers,
            geom.n_embd,
            experts.latent_dim,
            false,
            &q8_path,
        )?
    } else {
        LatentDenseSpec::from_file_size(
            q4_bytes,
            geom.n_layers,
            geom.n_embd,
            experts.latent_dim,
            true,
            &q4_path,
        )?
    };

    let ple_path = dir.join(FILE_PLE_GGUF);
    let ple_file = File::open(&ple_path).map_err(Error::Io)?;
    let ple_bytes = ple_file.metadata().map_err(Error::Io)?.len();
    let ple_hdr = parse_gguf_v3_header(&ple_file, ple_bytes, &ple_path.display().to_string())?;
    drop(ple_file);
    let ple_meta = validate_ple_header(&ple_hdr, &geom.ple)?;
    Ok(ProbedStrataPackHeaders {
        model_json,
        skel_bytes,
        geom,
        layout,
        experts,
        du_probe,
        q8_bytes,
        q4_bytes,
        ple_bytes,
        ple_meta,
    })
}

/// Inspect a local or remote HTTP `Range` Strata pack without mapping full weight archives.
///
/// # Errors
/// Returns an error if any required strata pack header or manifest is missing or malformed.
pub fn run_strata_inspect(args: &InspectArgs<'_>) -> Result<()> {
    let is_remote = super::super::strata_remote::is_http_pack_url(args.model_dir);
    let resolved = if is_remote {
        args.model_dir.to_path_buf()
    } else {
        crate::backend::resolve_model_dir(args.model_dir)
    };
    let dir = resolved.as_path();

    let ProbedStrataPackHeaders {
        model_json,
        skel_bytes,
        geom,
        layout,
        experts,
        du_probe,
        q8_bytes,
        q4_bytes,
        ple_bytes,
        ple_meta,
    } = if is_remote {
        probe_remote_strata_headers(&args.model_dir.to_string_lossy())?
    } else {
        probe_local_strata_headers(dir)?
    };
    let ple_bytes_per_token = geom.ple.total_heads * ple_meta.row_bytes;

    let sizing = build_pack_sizing(
        &geom,
        &experts,
        du_probe.num_groups,
        StrataPackByteTotals {
            skeleton_bytes: skel_bytes,
            max_layer_skeleton_bytes: usize_to_u64(layout.max_packed_layer_bytes),
            lm_head_bytes: usize_to_u64(layout.output_weight.byte_len),
            latent_dense_q8_bytes: q8_bytes,
            latent_dense_q4_bytes: q4_bytes,
            ple_table_bytes: ple_bytes,
        },
    );
    let load_opts = build_strata_load_options(args.backend)?;
    let profile = load_opts
        .device_profile
        .unwrap_or_else(|| probe_strata_device_profile(load_opts.gpu_device.as_deref()));
    let fit_plan = StrataFitPlan::solve_with_env_gpu_budget_override(
        &profile,
        &sizing,
        load_opts.max_context_len,
        load_opts.residency_mode,
        load_opts.du_choice,
        load_opts.memory_budget_bytes,
    )
    .map_err(Error::Config)?;

    let model_name = if model_json.model_name.trim().is_empty() {
        dir.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("strata-pack")
            .to_owned()
    } else {
        model_json.model_name.clone()
    };
    let expert_fmt_label = match experts.format {
        StrataExpertFormat::Q3kIq4Nl => "Q3_K / IQ4_NL",
        StrataExpertFormat::Nvfp4 => "NVFP4",
    };
    let du_label = if fit_plan.use_q4_latent_dense {
        "Q4_0"
    } else {
        "Q8_0"
    };

    if crate::output::is_json() {
        let plan_json = args.plan.then(|| StrataInspectPlanJson {
            status: format!("{:?}", fit_plan.status),
            residency: format!("{:?}", fit_plan.residency),
            du_format: du_label.to_owned(),
            pin_latent_dense_mmap: fit_plan.pin_latent_dense_mmap,
            context_len: fit_plan.context_len,
            prefill_chunk: fit_plan.prefill_chunk,
            ple_cache_bytes: fit_plan.ple_cache_bytes,
            keep_lm_head_resident: fit_plan.keep_lm_head_resident,
            estimated_rss_anon_bytes: fit_plan.estimated_rss_anon_bytes,
            estimated_peak_rss_bytes: fit_plan.estimated_peak_rss_bytes,
            effective_budget_bytes: fit_plan.effective_budget_bytes,
        });
        crate::out_json!(&StrataInspectReportJson {
            model_dir: dir,
            model_name,
            architecture: "qwen4exp",
            pack_format: model_json.pack_format,
            n_layers: geom.n_layers,
            gdn_layers: geom.num_gdn_layers(),
            qsa_layers: geom.num_qsa_layers(),
            ple_layers: geom.ple.layers,
            n_embd: geom.n_embd,
            n_vocab: geom.n_vocab,
            n_expert: geom.n_expert,
            n_expert_used: geom.n_expert_used,
            latent_dim: experts.latent_dim,
            num_groups: du_probe.num_groups,
            expert_format: expert_fmt_label.to_owned(),
            ple_format: ple_meta.format.as_str().to_owned(),
            ple_bytes_per_token,
            ple_table_bytes: ple_bytes,
            skeleton_bytes: skel_bytes,
            max_packed_layer_bytes: layout.max_packed_layer_bytes,
            experts_bytes: experts.total_bytes,
            latent_dense_q8_bytes: q8_bytes,
            latent_dense_q4_bytes: q4_bytes,
            plan: plan_json,
        });
        return Ok(());
    }

    crate::out_println!("{HEADER_DIVIDER}");
    crate::out_println!("Flm Strata Pack Inspection: {}", dir.display());
    crate::out_println!("{HEADER_DIVIDER}");
    crate::out_println!("  Model:          {model_name}");
    crate::out_println!("  Architecture:   qwen4exp (Latent Sparse MoE + 4-stream HC + PLE)");
    crate::out_println!(
        "  Layers:         {} total ({} GDN recurrent + {} QSA indexed, PLE layers {:?})",
        geom.n_layers,
        geom.num_gdn_layers(),
        geom.num_qsa_layers(),
        geom.ple.layers
    );
    crate::out_println!(
        "  Dimensions:     H={}, ELL={}, FF={}, E={} (top-{}), groups={}",
        geom.n_embd,
        experts.latent_dim,
        experts.expert_ff,
        geom.n_expert,
        geom.n_expert_used,
        du_probe.num_groups
    );
    crate::out_println!("  Expert Format:  {expert_fmt_label}");
    crate::out_println!(
        "  PLE Streaming:  {} pure-pread ({} B/tok across {} heads, {:.2} GiB archive — never mmap'd)",
        ple_meta.format.as_str(),
        ple_bytes_per_token,
        geom.ple.total_heads,
        u64_to_f64(ple_bytes) / BYTES_PER_GIB
    );
    crate::out_println!(
        "  Archives:       skeleton={:.2} GiB (max packed layer {:.1} MiB), experts={:.2} GiB, D/U q8={:.2} GiB / q4={:.2} GiB",
        u64_to_f64(skel_bytes) / BYTES_PER_GIB,
        u64_to_f64(usize_to_u64(layout.max_packed_layer_bytes)) / BYTES_PER_MIB,
        u64_to_f64(experts.total_bytes) / BYTES_PER_GIB,
        u64_to_f64(q8_bytes) / BYTES_PER_GIB,
        u64_to_f64(q4_bytes) / BYTES_PER_GIB
    );
    if args.plan {
        crate::out_println!("{HEADER_DIVIDER}");
        crate::out_println!("StrataFitPlan (Live Host/Device Budget):");
        crate::out_println!("  Status:         {:?}", fit_plan.status);
        crate::out_println!("  Residency:      {:?}", fit_plan.residency);
        crate::out_println!(
            "  Latent D/U:     {du_label} (pinned_mmap={})",
            fit_plan.pin_latent_dense_mmap
        );
        crate::out_println!(
            "  Context/Chunk:  context_len={}, prefill_chunk={}",
            fit_plan.context_len,
            fit_plan.prefill_chunk
        );
        crate::out_println!(
            "  PLE LRU Cache:  {:.1} MiB",
            u64_to_f64(fit_plan.ple_cache_bytes) / BYTES_PER_MIB
        );
        crate::out_println!(
            "  Est. RssAnon:   {:.2} GiB",
            u64_to_f64(fit_plan.estimated_rss_anon_bytes) / BYTES_PER_GIB
        );
        crate::out_println!(
            "  Est. Peak RSS:  {:.2} GiB (budget {:.2} GiB)",
            u64_to_f64(fit_plan.estimated_peak_rss_bytes) / BYTES_PER_GIB,
            u64_to_f64(fit_plan.effective_budget_bytes) / BYTES_PER_GIB
        );
    }
    crate::out_println!("{HEADER_DIVIDER}");
    Ok(())
}
