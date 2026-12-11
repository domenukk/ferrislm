// verification-level: V5
//! Gate R tests for `L164.E.4`: token-verified prefix cache lookup, no placeholder compatibility key
//! or shared temp directory, and mandatory `.flmprefix` payload checksum verification.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::collections::BTreeMap;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::cache::PrefixCompatibilityKey;
use flm_model::ModelConfig;
use flm_runtime::{
    PrefixCacheError, PrefixHash, RuntimeError,
    prefix_cache::{
        BoundPrefixCompatibilityKey, OPFS_REUSABLE_CHUNK_BYTES, PrefixCache, PrefixIoBackend,
        default_prefix_compatibility_key,
        io::{
            MmapPrefixEntry, PrefixSafetensorsHeader, PrefixSafetensorsMetadata, PrefixTensorEntry,
            load_prefix_mmap, load_prefix_std,
        },
        reload_prefix_into_device_slice, save_prefix_safetensors,
    },
};
use tempfile::tempdir;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const SEED: u64 = 0x0164_0E04;
const PAYLOAD_LEN: usize = 4_096;
const TEST_CHECKPOINT_ID: &str = "l164-e4-checkpoint";
const PREFIX_TOKENS: [u32; 6] = [11, 22, 33, 44, 55, 66];
const COLLIDING_TOKENS: [u32; 6] = [11, 22, 33, 44, 55, 67];
const TAMPERED_BYTE_OFFSET_FROM_END: u64 = 3;
const TAMPER_XOR_MASK: u8 = 0x5A;
const FLOAT_SCALE: f32 = 1.0 / 65_536.0;
const RAND_SHIFT: u32 = 48;
const TINY_HIDDEN_SIZE: usize = 64;
const TINY_ALT_HIDDEN_SIZE: usize = 128;
const TINY_CONTEXT: usize = 2_048;

fn seeded_payload(seed: u64) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    std::iter::repeat_with(|| {
        let bits = match u16::try_from(rng.next() >> RAND_SHIFT).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u16::MAX,
        };
        f32::from(bits).mul_add(FLOAT_SCALE, FLOAT_SCALE)
    })
    .take(PAYLOAD_LEN)
    .collect()
}

fn bound_key() -> Result<BoundPrefixCompatibilityKey, PrefixCacheError> {
    BoundPrefixCompatibilityKey::new(PrefixCompatibilityKey {
        checkpoint_id: TEST_CHECKPOINT_ID.to_owned(),
        ..PrefixCompatibilityKey::default()
    })
}

fn tiny_config(hidden_size: usize) -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size,
        intermediate_size: hidden_size * 2,
        group_size: 64,
        vocab_size: 1024,
    };
    Ok(ModelConfig::from_json_str(&spec.config_json_string())?)
}

fn tamper_last_payload_byte(path: &std::path::Path) -> TestResult {
    let mut bytes = std::fs::read(path)?;
    let len = u64::try_from(bytes.len())?;
    let idx = usize::try_from(len - TAMPERED_BYTE_OFFSET_FROM_END)?;
    let byte = bytes.get_mut(idx).ok_or("tamper offset out of range")?;
    *byte ^= TAMPER_XOR_MASK;
    std::fs::write(path, bytes)?;
    Ok(())
}

#[test]
fn test_get_rejects_hash_hit_with_different_tokens() -> TestResult {
    let payload = seeded_payload(SEED);
    let mut cache = PrefixCache::host_only();
    let hash = PrefixHash::from_tokens(&PREFIX_TOKENS);
    cache.insert_host_ram(
        hash,
        PREFIX_TOKENS.to_vec(),
        vec![PAYLOAD_LEN],
        payload.clone(),
    )?;

    // Same 64-bit key, different token sequence: a collision must never be served.
    assert!(cache.get(hash, &COLLIDING_TOKENS).is_none());
    assert!(
        cache
            .get_zero_copy_slice(hash, &COLLIDING_TOKENS)?
            .is_none()
    );

    let entry = cache
        .get(hash, &PREFIX_TOKENS)
        .ok_or("verified hit missing")?;
    assert_eq!(entry.as_f32_slice()?, payload.as_slice());
    Ok(())
}

#[test]
fn test_insert_rejects_empty_token_sequence() {
    let mut cache = PrefixCache::host_only();
    let result = cache.insert_host_ram(
        PrefixHash::from_tokens(&[]),
        Vec::new(),
        vec![PAYLOAD_LEN],
        seeded_payload(SEED),
    );
    assert_eq!(result, Err(PrefixCacheError::EmptyTokenSequence));
    assert!(cache.is_empty());
}

#[test]
fn test_placeholder_and_unbound_keys_are_rejected() -> TestResult {
    assert_eq!(
        BoundPrefixCompatibilityKey::new(default_prefix_compatibility_key()),
        Err(PrefixCacheError::UnboundCompatibilityKey)
    );
    assert_eq!(
        BoundPrefixCompatibilityKey::new(PrefixCompatibilityKey::default()),
        Err(PrefixCacheError::UnboundCompatibilityKey)
    );
    let bound = bound_key()?;
    assert_eq!(bound.as_key().checkpoint_id, TEST_CHECKPOINT_ID);
    Ok(())
}

#[test]
fn test_model_derived_key_tracks_model_configuration() -> TestResult {
    let config = tiny_config(TINY_HIDDEN_SIZE)?;
    let alt_config = tiny_config(TINY_ALT_HIDDEN_SIZE)?;
    let key = BoundPrefixCompatibilityKey::for_model(&config, TINY_CONTEXT);
    assert_ne!(key.as_key().checkpoint_id, "");
    assert_ne!(key.as_key(), &default_prefix_compatibility_key());
    assert_eq!(
        key,
        BoundPrefixCompatibilityKey::for_model(&config, TINY_CONTEXT)
    );
    assert_ne!(
        key,
        BoundPrefixCompatibilityKey::for_model(&alt_config, TINY_CONTEXT)
    );
    assert_ne!(
        key,
        BoundPrefixCompatibilityKey::for_model(&config, TINY_CONTEXT * 2)
    );
    Ok(())
}

#[test]
fn test_host_only_cache_refuses_disk_operations() -> TestResult {
    let mut cache = PrefixCache::host_only();
    assert!(cache.cache_dir().is_none());
    assert!(cache.compatibility_key().is_none());
    assert_eq!(
        cache.set_zero_anon_mode(true),
        Err(PrefixCacheError::SpillDirectoryUnconfigured)
    );
    let hash = PrefixHash::from_tokens(&PREFIX_TOKENS);
    let expected = RuntimeError::PrefixCache(PrefixCacheError::SpillDirectoryUnconfigured);
    assert_eq!(
        cache.insert_mmap(
            hash,
            PREFIX_TOKENS.to_vec(),
            vec![PAYLOAD_LEN],
            &seeded_payload(SEED)
        ),
        Err(expected.clone())
    );
    cache.insert_host_ram(
        hash,
        PREFIX_TOKENS.to_vec(),
        vec![PAYLOAD_LEN],
        seeded_payload(SEED),
    )?;
    assert_eq!(cache.spill_all_to_mmap(), Err(expected.clone()));
    assert_eq!(cache.spill_to_mmap(hash), Err(expected));

    // A memory trim without a disk tier frees host RAM instead of inventing a temp directory.
    assert_eq!(cache.evict_host_ram_entries(), 1);
    assert!(cache.is_empty());
    assert_eq!(cache.host_anon_bytes_used(), 0);
    Ok(())
}

#[test]
fn test_disk_cache_writes_only_under_configured_directory() -> TestResult {
    let dir = tempdir()?;
    let cache_dir = dir.path().join("configured");
    let payload = seeded_payload(SEED);
    let mut cache = PrefixCache::new_zero_anon(cache_dir.clone(), bound_key()?);
    let hash = PrefixHash::from_tokens(&PREFIX_TOKENS);
    let path = cache.insert_mmap(hash, PREFIX_TOKENS.to_vec(), vec![PAYLOAD_LEN], &payload)?;
    assert!(path.starts_with(&cache_dir));
    let files: Vec<_> = std::fs::read_dir(&cache_dir)?.collect::<Result<_, _>>()?;
    assert_eq!(files.len(), 1, "staging files must be published or removed");
    assert_eq!(
        cache.get_zero_copy_slice(hash, &PREFIX_TOKENS)?,
        Some(payload.as_slice())
    );
    Ok(())
}

#[test]
fn test_mapped_entry_survives_concurrent_republish_of_same_path() -> TestResult {
    let dir = tempdir()?;
    let bound = bound_key()?;
    let key = bound.as_key().clone();
    let payload = seeded_payload(SEED);
    let mut cache = PrefixCache::new_zero_anon(dir.path().to_path_buf(), bound);
    let hash = PrefixHash::from_tokens(&PREFIX_TOKENS);
    let path = cache.insert_mmap(hash, PREFIX_TOKENS.to_vec(), vec![PAYLOAD_LEN], &payload)?;

    // Another writer (e.g. a second process sharing the spill dir) republishes the same file name.
    let foreign = seeded_payload(SEED.wrapping_add(1));
    save_prefix_safetensors(&path, &key, &[PAYLOAD_LEN], &foreign)?;

    assert_eq!(
        cache.get_zero_copy_slice(hash, &PREFIX_TOKENS)?,
        Some(payload.as_slice()),
        "a live mapping must keep serving the bytes it verified"
    );
    assert_eq!(load_prefix_std(&path, &key)?, foreign);
    Ok(())
}

#[test]
fn test_tampered_payload_is_rejected_by_every_reader() -> TestResult {
    let dir = tempdir()?;
    let key = bound_key()?.into_key();
    let path = dir.path().join("tampered.flmprefix");
    let payload = seeded_payload(SEED);
    save_prefix_safetensors(&path, &key, &[PAYLOAD_LEN], &payload)?;
    assert_eq!(load_prefix_mmap(&path, &key)?, payload);
    tamper_last_payload_byte(&path)?;

    assert!(matches!(
        MmapPrefixEntry::open(&path, &key),
        Err(RuntimeError::CorruptedPrefix(_))
    ));
    assert!(matches!(
        load_prefix_std(&path, &key),
        Err(RuntimeError::CorruptedPrefix(_))
    ));
    let mut staging = vec![0u8; OPFS_REUSABLE_CHUNK_BYTES];
    let mut device_out = vec![0.0f32; PAYLOAD_LEN];
    assert!(matches!(
        reload_prefix_into_device_slice(
            &path,
            &key,
            PrefixIoBackend::Opfs,
            &mut staging,
            &mut device_out,
        ),
        Err(RuntimeError::CorruptedPrefix(_))
    ));
    Ok(())
}

#[test]
fn test_missing_payload_checksum_is_rejected() -> TestResult {
    let dir = tempdir()?;
    let key = bound_key()?.into_key();
    let path = dir.path().join("unchecksummed.flmprefix");
    let payload = seeded_payload(SEED);
    let payload_bytes: &[u8] = bytemuck::cast_slice(&payload);
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "prefix_state".to_owned(),
        PrefixTensorEntry {
            dtype: "F32".to_owned(),
            shape: vec![PAYLOAD_LEN],
            data_offsets: [0, u64::try_from(payload_bytes.len())?],
        },
    );
    let header = PrefixSafetensorsHeader {
        metadata: PrefixSafetensorsMetadata {
            compatibility_key: serde_json::to_string(&key)?,
            payload_xxh3: None,
            committed_seq_len: None,
            slot_idx: None,
            checkpoint_layout: None,
        },
        tensors,
    }
    .to_padded_json_string()?;
    let mut file = Vec::new();
    file.extend_from_slice(&u64::try_from(header.len())?.to_le_bytes());
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(payload_bytes);
    std::fs::write(&path, file)?;

    assert!(matches!(
        MmapPrefixEntry::open(&path, &key),
        Err(RuntimeError::CorruptedPrefix(_))
    ));
    assert!(matches!(
        load_prefix_std(&path, &key),
        Err(RuntimeError::CorruptedPrefix(_))
    ));
    Ok(())
}
