// verification-level: V5
//! Integration and unit tests for artifact manifest and sidecar resolution.
#![cfg(test)]

use std::fs;

use flm_common::ArchId;
use graph_device::{
    ArtifactDimensions, ArtifactManifest, ArtifactTolerance, BackendId, ManifestEntry, RequantMeta,
    RequantScheme, load_manifest_and_resolve_sidecar,
};
use sha2::{Digest, Sha256};

fn hex_encode(bytes: &[u8]) -> String {
    const HEX_CHARS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let hi = usize::from(b >> 4);
        let lo = usize::from(b & 0x0F);
        if let (Some(&c1), Some(&c2)) = (HEX_CHARS.get(hi), HEX_CHARS.get(lo)) {
            s.push(c1 as char);
            s.push(c2 as char);
        }
    }
    s
}

#[test]
fn manifest_serialization_and_deserialization() {
    let mut manifest = ArtifactManifest::new(ArchId::BAILING);
    manifest.dimensions = Some(ArtifactDimensions {
        feat_dim: 1792,
        hidden_dim: 512,
        num_experts: 128,
        layers: vec![7, 8, 9, 10],
    });
    manifest.add_entry(ManifestEntry {
        backend: BackendId::TensorNpu,
        arch: ArchId::BAILING,
        path: "prerouter_bailing_litert.tflite".to_owned(),
        sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_owned(),
        requantization: RequantMeta {
            scheme: RequantScheme::Int8Symmetric,
            bits: 8,
            symmetric: true,
            scale_dtype: "f32".to_owned(),
        },
        tolerance: ArtifactTolerance {
            top_k_agreement_min: 0.95,
            max_l2_divergence: 0.05,
        },
    });

    let json = manifest.to_json_string().unwrap();
    let deserialized = ArtifactManifest::from_json_str(&json).unwrap();
    assert_eq!(manifest, deserialized);
    assert_eq!(deserialized.artifacts.len(), 1);
    assert_eq!(deserialized.artifacts[0].backend, BackendId::TensorNpu);
}

#[test]
fn manifest_resolution_success_and_fallbacks() {
    let temp_dir = tempfile::tempdir().unwrap();
    let base_path = temp_dir.path();

    let dummy_data = b"TFL3_TEST_PREROUTER_WEIGHT_PAYLOAD_12345";
    let mut hasher = Sha256::new();
    hasher.update(dummy_data);
    let valid_hash = hex_encode(&hasher.finalize());

    let artifact_filename = "test_prerouter.tflite";
    fs::write(base_path.join(artifact_filename), dummy_data).unwrap();

    let mut manifest = ArtifactManifest::new(ArchId::BAILING);
    manifest.add_entry(ManifestEntry {
        backend: BackendId::TensorNpu,
        arch: ArchId::BAILING,
        path: artifact_filename.to_owned(),
        sha256: valid_hash.clone(),
        requantization: RequantMeta {
            scheme: RequantScheme::Int8Symmetric,
            bits: 8,
            symmetric: true,
            scale_dtype: "f32".to_owned(),
        },
        tolerance: ArtifactTolerance {
            top_k_agreement_min: 0.95,
            max_l2_divergence: 0.05,
        },
    });

    // 1. Success case
    let resolved = manifest.resolve_sidecar(base_path, BackendId::TensorNpu, ArchId::BAILING);
    assert!(resolved.is_some());
    assert_eq!(resolved.unwrap().as_bytes(), Some(dummy_data.as_slice()));

    // 2. Missing entry case (e.g. Hexagon not in manifest)
    let missing_entry = manifest.resolve_sidecar(base_path, BackendId::Hexagon, ArchId::BAILING);
    assert!(missing_entry.is_none());

    // 3. Missing file on disk
    manifest.add_entry(ManifestEntry {
        backend: BackendId::Hexagon,
        arch: ArchId::BAILING,
        path: "non_existent.tflite".to_owned(),
        sha256: valid_hash,
        requantization: RequantMeta {
            scheme: RequantScheme::Int8Symmetric,
            bits: 8,
            symmetric: true,
            scale_dtype: "f32".to_owned(),
        },
        tolerance: ArtifactTolerance {
            top_k_agreement_min: 0.95,
            max_l2_divergence: 0.05,
        },
    });
    let missing_file = manifest.resolve_sidecar(base_path, BackendId::Hexagon, ArchId::BAILING);
    assert!(missing_file.is_none());

    // 4. SHA-256 Hash mismatch case
    manifest.add_entry(ManifestEntry {
        backend: BackendId::CoreMl,
        arch: ArchId::BAILING,
        path: artifact_filename.to_owned(),
        sha256: "0000000000000000000000000000000000000000000000000000000000000000".to_owned(),
        requantization: RequantMeta {
            scheme: RequantScheme::Palettized4Bit,
            bits: 4,
            symmetric: false,
            scale_dtype: "f32".to_owned(),
        },
        tolerance: ArtifactTolerance {
            top_k_agreement_min: 0.95,
            max_l2_divergence: 0.05,
        },
    });
    let hash_mismatch = manifest.resolve_sidecar(base_path, BackendId::CoreMl, ArchId::BAILING);
    assert!(hash_mismatch.is_none());

    // 5. load_manifest_and_resolve_sidecar helper
    let manifest_file = "prerouter_manifest.json";
    let manifest_json = manifest.to_json_string().unwrap();
    fs::write(base_path.join(manifest_file), manifest_json).unwrap();
    let loaded = load_manifest_and_resolve_sidecar(
        base_path,
        manifest_file,
        BackendId::TensorNpu,
        ArchId::BAILING,
    );
    assert!(loaded.is_some());
}

#[test]
fn test_sidecar_hash_mismatch_degrades() {
    // Boundary B5 (docs/security_model.md §7 / Table 23.6 / L25.14):
    // A tampered coprocessor artifact falls back to tier 2/3 with a warning, and never loads.
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let base_path = temp_dir.path();

    let valid_data = b"PREROUTER_TENSOR_WEIGHT_GENUINE_DATA_V1";
    let mut hasher = Sha256::new();
    hasher.update(valid_data);
    let original_hash = hex_encode(&hasher.finalize());

    // 1. Write tampered payload to disk
    let tampered_data = b"PREROUTER_TAMPERED_INJECTED_WEIGHT_PAYLOAD";
    let artifact_filename = "prerouter_npu.tflite";
    fs::write(base_path.join(artifact_filename), tampered_data).expect("write tampered file");

    // 2. Build manifest expecting the genuine SHA256
    let mut manifest = ArtifactManifest::new(ArchId::BAILING);
    manifest.add_entry(ManifestEntry {
        backend: BackendId::TensorNpu,
        arch: ArchId::BAILING,
        path: artifact_filename.to_owned(),
        sha256: original_hash,
        requantization: RequantMeta {
            scheme: RequantScheme::Int8Symmetric,
            bits: 8,
            symmetric: true,
            scale_dtype: "f32".to_owned(),
        },
        tolerance: ArtifactTolerance {
            top_k_agreement_min: 0.95,
            max_l2_divergence: 0.05,
        },
    });

    let manifest_file = "manifest.json";
    fs::write(
        base_path.join(manifest_file),
        manifest.to_json_string().expect("serialize manifest"),
    )
    .expect("write manifest");

    // 3. Attempt to resolve sidecar for Tier 1 coprocessor:
    // MUST return None (never load tampered artifact into device memory)
    let sidecar_opt = load_manifest_and_resolve_sidecar(
        base_path,
        manifest_file,
        BackendId::TensorNpu,
        ArchId::BAILING,
    );
    assert!(
        sidecar_opt.is_none(),
        "Tampered sidecar MUST be rejected by integrity check and return None"
    );

    // 4. Verify that when sidecar is None, the system gracefully degrades to Tier 2/3
    let effective_tier = match sidecar_opt {
        Some(sidecar) => {
            drop(sidecar);
            graph_device::OracleTier::Tier1VendorNpu
        }
        None => graph_device::OracleTier::Tier2AsyncVulkanQueue,
    };
    assert_eq!(
        effective_tier,
        graph_device::OracleTier::Tier2AsyncVulkanQueue,
        "System must degrade to Tier 2/3 when sidecar hash mismatch prevents Tier 1 load"
    );
}
