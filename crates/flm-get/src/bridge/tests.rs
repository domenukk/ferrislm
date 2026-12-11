use std::{
    collections::BTreeMap,
    sync::{Arc, RwLock},
};

use super::*;

#[derive(Debug, Default, Clone)]
struct MockMemoryStorageBackend {
    quota_bytes: u64,
    persisted: bool,
    files: Arc<RwLock<BTreeMap<String, Vec<u8>>>>,
    etags: Arc<RwLock<BTreeMap<String, String>>>,
}

impl StorageBackend for MockMemoryStorageBackend {
    fn estimate_and_persist(&self, _required_bytes: u64) -> Result<StorageQuotaReport> {
        let used: u64 = self
            .files
            .read()
            .map_err(|poison_err| HubError::Io {
                path: std::path::PathBuf::from("opfs"),
                source: std::io::Error::other(format!("lock poisoned: {poison_err}")),
            })?
            .values()
            .map(|v| v.len() as u64)
            .sum();
        Ok(StorageQuotaReport::new(
            self.quota_bytes,
            used,
            self.persisted,
        ))
    }

    fn file_size(&self, relative_path: &str) -> Result<u64> {
        let guard = self.files.read().map_err(|poison_err| HubError::Io {
            path: std::path::PathBuf::from(relative_path),
            source: std::io::Error::other(format!("lock poisoned: {poison_err}")),
        })?;
        Ok(guard.get(relative_path).map_or(0, |v| v.len() as u64))
    }

    fn read_at(&self, relative_path: &str, offset: u64, buf: &mut [u8]) -> Result<usize> {
        let file_clone = self
            .files
            .read()
            .map_err(|poison_err| HubError::Io {
                path: std::path::PathBuf::from(relative_path),
                source: std::io::Error::other(format!("lock poisoned: {poison_err}")),
            })?
            .get(relative_path)
            .cloned();
        let Some(file) = file_clone else {
            return Ok(0);
        };
        let start = match usize::try_from(offset) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(offset, error = %err, "offset exceeds usize::MAX in mock reader; clamping to EOF");
                file.len()
            }
        };
        if start >= file.len() {
            return Ok(0);
        }
        let avail = (file.len() - start).min(buf.len());
        buf[..avail].copy_from_slice(&file[start..start + avail]);
        Ok(avail)
    }

    fn write_at(&self, relative_path: &str, offset: u64, data: &[u8]) -> Result<usize> {
        let mut guard = self.files.write().map_err(|poison_err| HubError::Io {
            path: std::path::PathBuf::from(relative_path),
            source: std::io::Error::other(format!("lock poisoned: {poison_err}")),
        })?;
        let current_used: u64 = guard.values().map(|v| v.len() as u64).sum();
        if current_used.saturating_add(data.len() as u64) > self.quota_bytes {
            return Err(HubError::QuotaExceeded {
                path: relative_path.to_owned(),
            });
        }
        let file = guard.entry(relative_path.to_owned()).or_default();
        let start = usize::try_from(offset).expect("test offset fits in usize");
        let end = start + data.len();
        if file.len() < end {
            file.resize(end, 0);
        }
        file[start..end].copy_from_slice(data);
        drop(guard);
        Ok(data.len())
    }

    fn truncate(&self, relative_path: &str, size: u64) -> Result<()> {
        let mut guard = self.files.write().map_err(|poison_err| HubError::Io {
            path: std::path::PathBuf::from(relative_path),
            source: std::io::Error::other(format!("lock poisoned: {poison_err}")),
        })?;
        if let Some(file) = guard.get_mut(relative_path) {
            file.truncate(usize::try_from(size).expect("test truncate size fits in usize"));
        }
        drop(guard);
        Ok(())
    }

    fn flush(&self, _relative_path: &str) -> Result<()> {
        Ok(())
    }

    fn read_etag(&self, relative_path: &str) -> Result<Option<String>> {
        let guard = self.etags.read().map_err(|poison_err| HubError::Io {
            path: std::path::PathBuf::from(relative_path),
            source: std::io::Error::other(format!("lock poisoned: {poison_err}")),
        })?;
        Ok(guard.get(relative_path).cloned())
    }

    fn write_etag(&self, relative_path: &str, etag: &str) -> Result<()> {
        self.etags
            .write()
            .map_err(|poison_err| HubError::Io {
                path: std::path::PathBuf::from(relative_path),
                source: std::io::Error::other(format!("lock poisoned: {poison_err}")),
            })?
            .insert(relative_path.to_owned(), etag.to_owned());
        Ok(())
    }

    fn rename(&self, from_path: &str, to_path: &str) -> Result<()> {
        {
            let mut guard = self.files.write().map_err(|poison_err| HubError::Io {
                path: std::path::PathBuf::from(from_path),
                source: std::io::Error::other(format!("lock poisoned: {poison_err}")),
            })?;
            if let Some(bytes) = guard.remove(from_path) {
                guard.insert(to_path.to_owned(), bytes);
            }
        }
        Ok(())
    }

    fn remove(&self, relative_path: &str) -> Result<()> {
        self.files
            .write()
            .map_err(|poison_err| HubError::Io {
                path: std::path::PathBuf::from(relative_path),
                source: std::io::Error::other(format!("lock poisoned: {poison_err}")),
            })?
            .remove(relative_path);
        Ok(())
    }
}

#[test]
fn test_l44_4_browser_download_bridge_mid_shard_interruption_if_range_resume_and_sha256()
-> Result<()> {
    let storage = MockMemoryStorageBackend {
        quota_bytes: 10 * 1024 * 1024 * 1024,
        persisted: true,
        ..Default::default()
    };
    let bridge = BrowserDownloadBridge::new(storage.clone()).with_rolling_chunk_bytes(1024);

    // 1. Pre-flight quota check (estimate + persist, 1.05x headroom)
    let quota_report = bridge.preflight_quota(4096)?;
    assert!(quota_report.persisted);
    assert!(quota_report.available_bytes >= StorageQuotaReport::required_with_headroom(4096));

    // Build deterministic 4096-byte shard payload and expected SHA-256
    let full_payload: Vec<u8> = (0..4096u32).map(|i| ((i * 31 + 7) % 251) as u8).collect();
    let expected_sha256 = hex::encode(Sha256::digest(&full_payload));
    let shard_name = "model-00001-of-00002.safetensors";
    let etag = "\"etag-shard-00001-v1\"";

    // 3. First attempt: stream first half (0..2048), then simulate network interruption mid-shard
    let init_headers = bridge.prepare_resume_headers(shard_name, 4096)?;
    assert_eq!(init_headers.start_offset, 0);
    assert_eq!(init_headers.range, None);

    let (partial_written, partial_digests) = bridge.ingest_ranged_stream(
        shard_name,
        ExpectedRangedArtefact {
            total_bytes: 4096,
            sha256: &expected_sha256,
        },
        &init_headers,
        HTTP_STATUS_OK,
        Some(etag),
        |sink| {
            sink(&full_payload[0..1024])?;
            sink(&full_payload[1024..2048])
        },
    )?;
    assert_eq!(partial_written, 2048);
    assert!(
        partial_digests.is_empty(),
        "Not yet at 100%, verification deferred"
    );
    // Verify short file is NOT exposed at shard_name while interrupted (.part + .downloading exist instead)
    assert_eq!(storage.file_size(shard_name)?, 0);
    assert_eq!(storage.file_size(&part_file_path(shard_name))?, 2048);
    assert!(storage.file_size(FILE_DOWNLOADING_MARKER)? > 0);

    // 4. Resume after network interruption: verify Range: bytes=2048- and If-Range: "etag-shard-00001-v1"
    let resume_headers = bridge.prepare_resume_headers(shard_name, 4096)?;
    assert_eq!(resume_headers.start_offset, 2048);
    assert_eq!(resume_headers.range.as_deref(), Some("bytes=2048-"));
    assert_eq!(resume_headers.if_range.as_deref(), Some(etag));

    // 5. Server responds 206 Partial Content for bytes 2048..4096; bridge completes to 100%, verifies SHA-256, and renames .part -> shard_name
    let (final_written, rolling_digests) = bridge.ingest_ranged_stream(
        shard_name,
        ExpectedRangedArtefact {
            total_bytes: 4096,
            sha256: &expected_sha256,
        },
        &resume_headers,
        HTTP_STATUS_PARTIAL_CONTENT,
        Some(etag),
        |sink| {
            sink(&full_payload[2048..3072])?;
            sink(&full_payload[3072..4096])
        },
    )?;
    assert_eq!(final_written, 4096);
    assert_eq!(rolling_digests.len(), 4);
    assert_eq!(storage.file_size(shard_name)?, 4096);
    assert_eq!(storage.file_size(&part_file_path(shard_name))?, 0);
    assert_eq!(storage.file_size(FILE_DOWNLOADING_MARKER)?, 0);

    Ok(())
}

#[test]
fn test_quota_headroom_105_percent_and_quota_exceeded_preserves_resume_state() -> Result<()> {
    let storage = MockMemoryStorageBackend {
        quota_bytes: 1000,
        persisted: true,
        ..Default::default()
    };
    let bridge = BrowserDownloadBridge::new(storage.clone());

    // 960 * 1.05 = 1008 > 1000 -> must fail preflight with both numbers
    let err = bridge
        .preflight_quota(960)
        .expect_err("must refuse when available < required * 1.05");
    assert!(matches!(
        err,
        HubError::InsufficientDiskSpace {
            required_bytes: 1008,
            available_bytes: 1000
        }
    ));

    // Simulate mid-transfer QuotaExceeded at byte 1000 of a 2048-byte file
    let init_headers = bridge.prepare_resume_headers("weights.safetensors", 2048)?;
    let res = bridge.ingest_ranged_stream(
        "weights.safetensors",
        ExpectedRangedArtefact {
            total_bytes: 2048,
            // FIXTURE-DIGEST: mock test sha256 for range quota test
            sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        },
        &init_headers,
        HTTP_STATUS_OK,
        Some("\"etag-1\""),
        |sink| {
            sink(&vec![0xAB; 512])?;
            sink(&vec![0xCD; 600])
        },
    );
    assert!(matches!(res, Err(HubError::QuotaExceeded { .. })));
    // Verify .downloading and .part are preserved for resumption
    assert!(storage.file_size(FILE_DOWNLOADING_MARKER)? > 0);
    assert_eq!(storage.file_size("weights.safetensors.part")?, 512);
    assert_eq!(storage.file_size("weights.safetensors")?, 0);
    Ok(())
}
