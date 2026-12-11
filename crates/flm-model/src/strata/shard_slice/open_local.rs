//! Unified local `StrataPack` opener supporting both full packs and sliced `strata_shard.json` shards.

use std::{
    collections::HashMap,
    fs::{self, File},
    path::{Path, PathBuf},
};

use flm_common::{
    Error, Result,
    memory_budget::{
        FitStatus, ResolvedStrataResidency, StrataDuChoice, StrataFitPlan, StrataPackSizing,
    },
};
use serde::Deserialize;

use super::{
    DIR_TOKENIZER, FILE_DENSE_BIN, FILE_DU_Q4, FILE_DU_Q8, FILE_INDEX_TXT, FILE_LABELS_BIN,
    FILE_MODEL_JSON, FILE_NATIVE_EXPERTS, FILE_PLE_GGUF, FILE_SKELETON_GGUF,
    FILE_STRATA_SHARD_MANIFEST, FILE_TOKENIZER_JSON, FILE_VOCAB_JSON, StrataShardManifest,
    build_pack_sizing_for_shard,
};
use crate::strata::{
    config::{
        StrataExpertsManifest, StrataGeometry, StrataModelJson, load_colscale_inverses,
        parse_expert_labels, parse_native_experts_txt, parse_native_experts_txt_for_range,
        parse_pack_index_txt, parse_skeleton_geometry, parse_skeleton_geometry_for_shard,
    },
    forward::StrataModelOpenOptions,
    gguf_header::{StrataGgufHeader, parse_gguf_v3_header},
    layout::{TrunkLayout, resolve_trunk_layout, resolve_trunk_layout_for_shard},
    ops_qsa::StrataRopeFreqs,
    ple::PleTableReader,
    storage::LatentDenseSpec,
    tokenizer::StrataTokenizer,
};

#[derive(Deserialize)]
struct TokenizerVocabHint {
    #[serde(default)]
    vocab_size: Option<usize>,
}

fn probe_tokenizer_vocab_size(pack_dir: &Path) -> Option<usize> {
    let tok_dir = pack_dir.join(DIR_TOKENIZER);
    let tok_json = if tok_dir.join(FILE_TOKENIZER_JSON).is_file() {
        tok_dir.join(FILE_TOKENIZER_JSON)
    } else if pack_dir.join(FILE_TOKENIZER_JSON).is_file() {
        pack_dir.join(FILE_TOKENIZER_JSON)
    } else {
        return None;
    };
    match fs::read(&tok_json) {
        Ok(bytes) => match serde_json::from_slice::<TokenizerVocabHint>(&bytes) {
            Ok(hint) if hint.vocab_size.is_some_and(|n| n > 0) => return hint.vocab_size,
            Ok(_) => {}
            Err(err) => {
                tracing::debug!(path = %tok_json.display(), error = %err, "tokenizer vocab_size hint parse failed");
            }
        },
        Err(err) => {
            tracing::debug!(path = %tok_json.display(), error = %err, "tokenizer vocab_size hint read failed");
        }
    }
    let vocab_path = tok_dir.join(FILE_VOCAB_JSON);
    if vocab_path.is_file() {
        match fs::read(&vocab_path) {
            Ok(bytes) => match serde_json::from_slice::<HashMap<String, u32>>(&bytes) {
                Ok(map) if !map.is_empty() => return Some(map.len()),
                Ok(_) => {}
                Err(err) => {
                    tracing::debug!(path = %vocab_path.display(), error = %err, "vocab.json count probe failed");
                }
            },
            Err(err) => {
                tracing::debug!(path = %vocab_path.display(), error = %err, "vocab.json read failed");
            }
        }
    }
    None
}

pub(crate) fn file_len_opt(path: &Path) -> u64 {
    match fs::metadata(path) {
        Ok(m) if m.is_file() => m.len(),
        Ok(_) => 0,
        Err(err) => {
            tracing::trace!(path = %path.display(), error = %err, "optional strata pack file absent");
            0
        }
    }
}

pub(crate) fn read_pack_json_and_validate_index(dir: &Path) -> Result<StrataModelJson> {
    let model_json_path = dir.join(FILE_MODEL_JSON);
    let model_json = if model_json_path.is_file() {
        let bytes = fs::read(&model_json_path).map_err(Error::Io)?;
        let parsed: StrataModelJson = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Config(format!("invalid {}: {e}", model_json_path.display())))?;
        if let Some(fv) = parsed.format_version {
            return Err(Error::Config(format!(
                "{} declares native format_version={fv}, not a strata pack",
                model_json_path.display()
            )));
        }
        parsed
    } else {
        StrataModelJson::default()
    };
    let index_path = dir.join(FILE_INDEX_TXT);
    if index_path.is_file() {
        let idx_text = fs::read_to_string(&index_path).map_err(Error::Io)?;
        let idx_summary = parse_pack_index_txt(&idx_text)?;
        let dense_path = dir.join(FILE_DENSE_BIN);
        if dense_path.is_file() {
            let actual = fs::metadata(&dense_path).map_err(Error::Io)?.len();
            if actual != idx_summary.pool_bytes {
                return Err(Error::Config(format!(
                    "{}: truncated or corrupt {FILE_DENSE_BIN} ({actual} B != {FILE_INDEX_TXT} pool {} B)",
                    dense_path.display(),
                    idx_summary.pool_bytes
                )));
            }
        }
    }
    Ok(model_json)
}

pub(crate) fn open_ple_and_tokenizer(
    dir: &Path,
    ple_path: &Path,
    has_ple_file: bool,
    geom: &StrataGeometry,
    fit_plan: &StrataFitPlan,
) -> Result<(Option<PleTableReader>, StrataTokenizer, StrataRopeFreqs)> {
    let drop_ple_pages = fit_plan.residency == ResolvedStrataResidency::LowRamStream;
    let ple_reader = if has_ple_file {
        Some(PleTableReader::open(
            ple_path,
            &geom.ple,
            fit_plan.ple_cache_bytes,
            drop_ple_pages,
        )?)
    } else {
        None
    };
    let tokenizer = StrataTokenizer::load_from_pack_dir(
        dir,
        geom.eos_token_id,
        geom.pad_token_id,
        geom.n_vocab,
    )?;
    let rope = StrataRopeFreqs::new(geom.n_rot, geom.rope_freq_base);
    Ok((ple_reader, tokenizer, rope))
}

/// Validated metadata, layout, experts, latent dense spec, and fit plan opened from a local
/// full or layer-sliced `StrataPack` directory.
pub(crate) struct OpenedLocalPackMeta {
    pub(crate) model_json: StrataModelJson,
    pub(crate) skel_path: PathBuf,
    pub(crate) skel_hdr: StrataGgufHeader,
    pub(crate) geom: StrataGeometry,
    pub(crate) layout: TrunkLayout,
    pub(crate) experts: StrataExpertsManifest,
    pub(crate) inv_colscales: Option<Vec<f32>>,
    pub(crate) du_spec: LatentDenseSpec,
    pub(crate) selected_du_path: PathBuf,
    pub(crate) labels: Vec<u8>,
    pub(crate) ple_path: PathBuf,
    pub(crate) has_ple_file: bool,
    pub(crate) sizing: StrataPackSizing,
    pub(crate) fit_plan: StrataFitPlan,
}

fn resolve_local_du_selection(
    dir: &Path,
    geom: &StrataGeometry,
    experts: &StrataExpertsManifest,
    shard: Option<&StrataShardManifest>,
    du_choice: StrataDuChoice,
) -> Result<(PathBuf, PathBuf, u64, u64, LatentDenseSpec)> {
    let q8_path = dir.join(FILE_DU_Q8);
    let q4_path = dir.join(FILE_DU_Q4);
    if let Some(manifest) = shard {
        let is_q4 = manifest.du_file == FILE_DU_Q4;
        if du_choice == StrataDuChoice::Q8 && is_q4 {
            return Err(Error::Config(format!(
                "requested du=q8 but sliced shard {} ships {}",
                dir.display(),
                manifest.du_file
            )));
        }
        if du_choice == StrataDuChoice::Q4 && !is_q4 {
            return Err(Error::Config(format!(
                "requested du=q4 but sliced shard {} ships {}",
                dir.display(),
                manifest.du_file
            )));
        }
        let du_path = dir.join(&manifest.du_file);
        if !du_path.is_file() {
            return Err(Error::Config(format!(
                "sliced shard missing declared {}",
                du_path.display()
            )));
        }
        let actual_bytes = fs::metadata(&du_path).map_err(Error::Io)?.len();
        if actual_bytes != manifest.du_bytes {
            return Err(Error::Config(format!(
                "sliced shard {} size {actual_bytes} B != {FILE_STRATA_SHARD_MANIFEST} du_bytes {} B",
                du_path.display(),
                manifest.du_bytes
            )));
        }
        let spec = LatentDenseSpec::from_file_size_for_range(
            actual_bytes,
            manifest.layer_range(),
            geom.n_embd,
            experts.latent_dim,
            is_q4,
            Some(manifest.du_num_groups),
            &du_path,
        )?;
        let (q8_bytes, q4_bytes) = if is_q4 {
            (0, actual_bytes)
        } else {
            (actual_bytes, 0)
        };
        return Ok((q8_path, q4_path, q8_bytes, q4_bytes, spec));
    }

    let q8_bytes = file_len_opt(&q8_path);
    let q4_bytes = file_len_opt(&q4_path);
    if q8_bytes == 0 && q4_bytes == 0 {
        return Err(Error::Config(format!(
            "strata pack {} contains neither {FILE_DU_Q8} nor {FILE_DU_Q4}",
            dir.display()
        )));
    }
    if du_choice == StrataDuChoice::Q8 && q8_bytes == 0 {
        return Err(Error::Config(format!(
            "requested du=q8 but {} is missing",
            q8_path.display()
        )));
    }
    if du_choice == StrataDuChoice::Q4 && q4_bytes == 0 {
        return Err(Error::Config(format!(
            "requested du=q4 but {} is missing",
            q4_path.display()
        )));
    }
    let probe_spec = if q8_bytes > 0 {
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
    Ok((q8_path, q4_path, q8_bytes, q4_bytes, probe_spec))
}

pub(crate) fn open_local_strata_pack_meta(
    dir: &Path,
    opts: &StrataModelOpenOptions,
) -> Result<OpenedLocalPackMeta> {
    if !dir.is_dir() {
        return Err(Error::Config(format!(
            "strata pack directory does not exist: {}",
            dir.display()
        )));
    }
    let model_json = read_pack_json_and_validate_index(dir)?;
    let shard = StrataShardManifest::read_optional(dir)?;

    let skel_path = dir.join(FILE_SKELETON_GGUF);
    let skel_file = File::open(&skel_path)
        .map_err(|e| Error::Config(format!("cannot open {}: {e}", skel_path.display())))?;
    let skel_bytes = skel_file.metadata().map_err(Error::Io)?.len();
    let skel_hdr = parse_gguf_v3_header(&skel_file, skel_bytes, &skel_path.display().to_string())?;
    drop(skel_file);

    let (geom, layout, active_range, require_ple) = if let Some(ref manifest) = shard {
        let vocab_hint = (!manifest.include_head_io)
            .then(|| probe_tokenizer_vocab_size(dir))
            .flatten();
        let g = parse_skeleton_geometry_for_shard(&skel_hdr, manifest.include_head_io, vocab_hint)?;
        if manifest.total_layers != g.n_layers {
            return Err(Error::Config(format!(
                "{FILE_STRATA_SHARD_MANIFEST} total_layers ({}) != skeleton block_count ({})",
                manifest.total_layers, g.n_layers
            )));
        }
        let lyt = resolve_trunk_layout_for_shard(
            &skel_hdr,
            &g,
            manifest.layer_range(),
            manifest.include_head_io,
        )?;
        let need_ple =
            !g.ple.layers.is_empty() && (manifest.include_head_io || manifest.include_ple);
        (g, lyt, manifest.layer_range(), need_ple)
    } else {
        let g = parse_skeleton_geometry(&skel_hdr)?;
        let lyt = resolve_trunk_layout(&skel_hdr, &g)?;
        let need_ple = !g.ple.layers.is_empty();
        let n_layers = g.n_layers;
        (g, lyt, 0..n_layers, need_ple)
    };

    let native_path = dir.join(FILE_NATIVE_EXPERTS);
    let native_text = fs::read_to_string(&native_path)
        .map_err(|e| Error::Config(format!("cannot open {}: {e}", native_path.display())))?;
    let experts = match shard {
        Some(ref manifest) => {
            let parsed = parse_native_experts_txt_for_range(
                &native_text,
                &geom,
                Some(manifest.layer_range()),
            )?;
            if parsed.total_bytes != manifest.experts_bytes {
                return Err(Error::Config(format!(
                    "{FILE_STRATA_SHARD_MANIFEST} experts_bytes ({}) != sliced native_experts.txt sum ({})",
                    manifest.experts_bytes, parsed.total_bytes
                )));
            }
            parsed
        }
        None => parse_native_experts_txt(&native_text, &geom)?,
    };
    if let Some(declared_ell) = model_json.latent_dim
        && declared_ell != experts.latent_dim
    {
        return Err(Error::Config(format!(
            "model.json latent_dim ({declared_ell}) != native_experts.txt expert_embd ({})",
            experts.latent_dim
        )));
    }
    let inv_colscales = if active_range.is_empty() {
        None
    } else {
        load_colscale_inverses(dir, &experts)?
    };

    let (q8_path, q4_path, q8_bytes, q4_bytes, probe_spec) =
        resolve_local_du_selection(dir, &geom, &experts, shard.as_ref(), opts.du_choice)?;
    let labels_path = dir.join(FILE_LABELS_BIN);
    let labels_raw = fs::read(&labels_path)
        .map_err(|e| Error::Config(format!("cannot read {}: {e}", labels_path.display())))?;
    let labels = parse_expert_labels(
        &labels_raw,
        geom.n_layers,
        geom.n_expert,
        probe_spec.num_groups,
    )?;

    let ple_path = dir.join(FILE_PLE_GGUF);
    let ple_bytes = if ple_path.is_file() {
        fs::metadata(&ple_path).map_err(Error::Io)?.len()
    } else if require_ple {
        return Err(Error::Config(format!(
            "cannot open required PLE sidecar {}",
            ple_path.display()
        )));
    } else {
        0
    };
    let sizing = build_pack_sizing_for_shard(
        &geom,
        &experts,
        &active_range,
        probe_spec.num_groups,
        super::super::config::StrataPackByteTotals {
            skeleton_bytes: skel_bytes,
            max_layer_skeleton_bytes: layout.max_packed_layer_bytes as u64,
            lm_head_bytes: layout.output_weight.byte_len as u64,
            latent_dense_q8_bytes: q8_bytes,
            latent_dense_q4_bytes: q4_bytes,
            ple_table_bytes: ple_bytes,
        },
    );
    let fit_plan = StrataFitPlan::solve_with_env_gpu_budget_override(
        &opts.device_profile,
        &sizing,
        opts.requested_context_len,
        opts.residency_mode,
        opts.du_choice,
        opts.explicit_memory_budget_bytes,
    )
    .map_err(Error::Config)?;
    if let FitStatus::DoesNotFit {
        shortfall_bytes,
        required_bytes,
        available_bytes,
    } = fit_plan.status
    {
        return Err(Error::Config(format!(
            "strata pack does not fit in memory budget: requires {required_bytes} B, budget {available_bytes} B (shortfall {shortfall_bytes} B)"
        )));
    }

    let (selected_du_path, du_spec) = if let Some(ref manifest) = shard {
        (dir.join(&manifest.du_file), probe_spec)
    } else {
        let (chosen_du_path, chosen_du_bytes, is_q4) = if fit_plan.use_q4_latent_dense {
            (q4_path, q4_bytes, true)
        } else {
            (q8_path, q8_bytes, false)
        };
        let spec = LatentDenseSpec::from_file_size(
            chosen_du_bytes,
            geom.n_layers,
            geom.n_embd,
            experts.latent_dim,
            is_q4,
            &chosen_du_path,
        )?;
        if spec.num_groups != probe_spec.num_groups {
            return Err(Error::InvalidShape(format!(
                "latent_dense group count mismatch between q8 ({}) and q4 ({})",
                probe_spec.num_groups, spec.num_groups
            )));
        }
        (chosen_du_path, spec)
    };

    Ok(OpenedLocalPackMeta {
        model_json,
        skel_path,
        skel_hdr,
        geom,
        layout,
        experts,
        inv_colscales,
        du_spec,
        selected_du_path,
        labels,
        ple_path,
        has_ple_file: ple_bytes > 0,
        sizing,
        fit_plan,
    })
}
