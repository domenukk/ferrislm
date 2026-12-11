// verification-level: V5
//! Integration tests for `Track L120.E.1`: In-Tree `flm train-head --mode dspark|mtp` Sidecar
//! Distillation & Hugging Face `DFlash` / `DSpark` / `MTP` Companion Auto-Discovery.
#![cfg(test)]

use std::{collections::BTreeMap, path::Path};

use flm_common::{DType, Shape};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor, SafeTensors};
use flm_train::dspark_distil::{
    DEFAULT_TOP_K_TEACHER, SPARSE_TEACHER_LOGIT_BYTES_PER_POS, SpeculativeHeadTrainConfig,
    SpeculativeHeadTrainMode, TENSOR_DFLASH_DW_FC1_WEIGHT, TENSOR_DFLASH_DW_FC2_WEIGHT,
    TENSOR_DFLASH_FC_WEIGHT, TENSOR_DFLASH_OUTPUT_NORM_ENC_WEIGHT,
    TENSOR_DFLASH_SELECTOR_WK_WEIGHT, TENSOR_DFLASH_SELECTOR_WQ_WEIGHT, TENSOR_MTP_EH_PROJ_WEIGHT,
    TENSOR_MTP_ENORM_WEIGHT, TENSOR_MTP_HNORM_WEIGHT, TENSOR_MTP_SHARED_HEAD_NORM_WEIGHT,
    train_speculative_head, train_speculative_head_with_cached_blocks,
};

fn write_teacher_checkpoint_fixture(dir: &Path, vocab_rows: usize, hidden_size: usize) {
    let ckpt_path = dir.join("model.safetensors");
    let total_elems = vocab_rows * hidden_size;
    let vals: Vec<f32> = (0..total_elems)
        .map(|idx| {
            (f32::from(match u16::try_from(idx % 19).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) - 9.0)
                * 0.08
                + 0.03
        })
        .collect();
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let declared = vec![
        DeclaredTensor::new(
            "model.embed_tokens.weight".to_owned(),
            DType::F32,
            Shape::from([vocab_rows, hidden_size]),
        )
        .expect("declare embed_tokens"),
    ];
    let mut writer = AtomicFileSafeTensorsWriter::create(&ckpt_path, declared, BTreeMap::new())
        .expect("create teacher checkpoint");
    writer
        .write_tensor("model.embed_tokens.weight", &bytes)
        .expect("write embed_tokens");
    writer.finish().expect("finish teacher checkpoint");
}

#[test]
fn test_l120_train_head_dspark_kl_decrease_and_safetensors_export() {
    let tmp_dir = tempfile::tempdir().expect("create tempdir");
    write_teacher_checkpoint_fixture(tmp_dir.path(), DEFAULT_TOP_K_TEACHER, 24);
    let out_path = tmp_dir.path().join("dspark_sidecar.safetensors");

    let cfg = SpeculativeHeadTrainConfig {
        mode: SpeculativeHeadTrainMode::DSpark,
        num_layers: 2,
        hidden_size: 24,
        target_hidden_size: 16,
        block_size: 7,
        selector_rank: 8,
        top_k_teacher: DEFAULT_TOP_K_TEACHER,
        steps: 12,
        learning_rate: 0.15,
        seed: 2026_0120,
    };

    let receipt = train_speculative_head(&cfg, &out_path).expect("train DSpark speculative head");
    assert_eq!(receipt.mode, SpeculativeHeadTrainMode::DSpark);
    assert_eq!(receipt.steps_completed, 12);
    assert!(receipt.shared_vocab_zero_copy);
    assert!(
        receipt.final_kl_loss < receipt.initial_kl_loss,
        "expected DSpark final_kl_loss ({:.6}) < initial_kl_loss ({:.6})",
        receipt.final_kl_loss,
        receipt.initial_kl_loss
    );
    assert!(receipt.bytes_written > 0);
    assert!(out_path.exists());

    let st = SafeTensors::open(&out_path).expect("open exported DSpark safetensors");
    for expected_tensor in [
        TENSOR_DFLASH_FC_WEIGHT,
        TENSOR_DFLASH_OUTPUT_NORM_ENC_WEIGHT,
        TENSOR_DFLASH_SELECTOR_WQ_WEIGHT,
        TENSOR_DFLASH_SELECTOR_WK_WEIGHT,
        TENSOR_DFLASH_DW_FC1_WEIGHT,
        TENSOR_DFLASH_DW_FC2_WEIGHT,
    ] {
        let info = st
            .header()
            .tensors
            .get(expected_tensor)
            .unwrap_or_else(|| panic!("missing expected DSpark tensor '{expected_tensor}'"));
        let bytes = st.tensor_bytes(expected_tensor).expect("read tensor bytes");
        assert!(!bytes.is_empty());
        assert_eq!(info.shape.iter().product::<usize>() * 2, bytes.len());
    }
    assert_eq!(
        st.header()
            .metadata
            .get("sparse_teacher_bytes_per_pos")
            .map(String::as_str),
        Some("772")
    );
    assert_eq!(SPARSE_TEACHER_LOGIT_BYTES_PER_POS, 772);
}

#[test]
fn test_l120_train_head_mtp_kl_decrease_and_safetensors_export() {
    let tmp_dir = tempfile::tempdir().expect("create tempdir");
    write_teacher_checkpoint_fixture(tmp_dir.path(), DEFAULT_TOP_K_TEACHER, 24);
    let out_path = tmp_dir.path().join("mtp_sidecar.safetensors");

    let cfg = SpeculativeHeadTrainConfig {
        mode: SpeculativeHeadTrainMode::Mtp,
        num_layers: 1,
        hidden_size: 24,
        target_hidden_size: 24,
        block_size: 2,
        selector_rank: 8,
        top_k_teacher: DEFAULT_TOP_K_TEACHER,
        steps: 12,
        learning_rate: 0.15,
        seed: 2026_0121,
    };

    let receipt = train_speculative_head(&cfg, &out_path).expect("train MTP speculative head");
    assert_eq!(receipt.mode, SpeculativeHeadTrainMode::Mtp);
    assert_eq!(receipt.steps_completed, 12);
    assert!(receipt.shared_vocab_zero_copy);
    assert!(
        receipt.final_kl_loss < receipt.initial_kl_loss,
        "expected MTP final_kl_loss ({:.6}) < initial_kl_loss ({:.6})",
        receipt.final_kl_loss,
        receipt.initial_kl_loss
    );
    assert!(receipt.bytes_written > 0);
    assert!(out_path.exists());

    let st = SafeTensors::open(&out_path).expect("open exported MTP safetensors");
    for expected_tensor in [
        TENSOR_MTP_EH_PROJ_WEIGHT,
        TENSOR_MTP_ENORM_WEIGHT,
        TENSOR_MTP_HNORM_WEIGHT,
        TENSOR_MTP_SHARED_HEAD_NORM_WEIGHT,
    ] {
        let info = st
            .header()
            .tensors
            .get(expected_tensor)
            .unwrap_or_else(|| panic!("missing expected MTP tensor '{expected_tensor}'"));
        let bytes = st.tensor_bytes(expected_tensor).expect("read tensor bytes");
        assert!(!bytes.is_empty());
        assert_eq!(info.shape.iter().product::<usize>() * 2, bytes.len());
    }
}

#[test]
fn test_l120_companion_sidecar_autodiscovery() {
    use flm_get::companion_sidecars::{
        SpeculativeCompanionKind, discover_companion_sidecars_for_model,
    };

    let qwen4b = discover_companion_sidecars_for_model("Qwen3-4B");
    assert_eq!(qwen4b.len(), 3);
    assert!(qwen4b.iter().any(|d| {
        d.companion_repo_id == "z-lab/Qwen3-4B-DFlash"
            && d.kind == SpeculativeCompanionKind::DFlash
            && d.default_block_size == 8
    }));
    assert!(qwen4b.iter().any(|d| {
        d.companion_repo_id == "deepseek-ai/dspark_qwen3_4b_block7"
            && d.kind == SpeculativeCompanionKind::DSpark
            && d.default_block_size == 7
    }));
    assert!(qwen4b.iter().any(|d| {
        d.companion_repo_id == "Victoryang00/dspark_qwen3_4b_block7"
            && d.kind == SpeculativeCompanionKind::DSpark
            && d.default_block_size == 7
    }));

    let qwen8b = discover_companion_sidecars_for_model("Qwen3-8B");
    assert_eq!(qwen8b.len(), 1);
    assert_eq!(qwen8b[0].companion_repo_id, "z-lab/Qwen3-8B-DFlash");
    assert_eq!(qwen8b[0].kind, SpeculativeCompanionKind::DFlash);

    let gemma31b = discover_companion_sidecars_for_model("gemma-4-31B");
    assert_eq!(gemma31b.len(), 1);
    assert_eq!(
        gemma31b[0].companion_repo_id,
        "RedHatAI/gemma-4-31B-it-speculator.dspark"
    );
    assert_eq!(gemma31b[0].kind, SpeculativeCompanionKind::DSpark);

    let edge35b = discover_companion_sidecars_for_model("edge0-35b");
    assert_eq!(edge35b.len(), 1);
    assert_eq!(edge35b[0].companion_repo_id, "edge0-35b-dspark");
    assert_eq!(edge35b[0].kind, SpeculativeCompanionKind::DSpark);

    let tmp_dir = tempfile::tempdir().expect("create tempdir");
    write_teacher_checkpoint_fixture(tmp_dir.path(), DEFAULT_TOP_K_TEACHER, 24);
    let custom_out = tmp_dir.path().join("custom_dspark.safetensors");
    let cfg = SpeculativeHeadTrainConfig {
        mode: SpeculativeHeadTrainMode::DSpark,
        num_layers: 2,
        hidden_size: 24,
        target_hidden_size: 16,
        block_size: 4,
        selector_rank: 8,
        top_k_teacher: DEFAULT_TOP_K_TEACHER,
        steps: 4,
        learning_rate: 0.08,
        seed: 0x1234_5678,
    };
    let receipt = train_speculative_head_with_cached_blocks(&cfg, None, &custom_out)
        .expect("train_speculative_head_with_cached_blocks");
    assert!(receipt.final_kl_loss < receipt.initial_kl_loss);
}
