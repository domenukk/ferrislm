//! Storage quota estimation and persistence precondition checks (L21.14, `docs/design/gpu_and_streaming.md` §21.4).

use crate::error::{Result, WebError};

/// Storage persistence permission status returned by the browser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PersistenceStatus {
    /// Persistent storage was granted by the user or browser heuristics.
    Granted,
    /// Persistent storage was refused; checkpoint risks eviction.
    Refused,
}

impl PersistenceStatus {
    /// Returns `true` if persistence was granted.
    #[must_use]
    pub const fn is_granted(self) -> bool {
        matches!(self, Self::Granted)
    }
}

/// Storage quota allocation details queried from the origin storage manager.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StorageQuotaInfo {
    /// Total quota granted to this origin in bytes.
    pub quota_bytes: u64,
    /// Storage currently used by this origin in bytes.
    pub usage_bytes: u64,
    /// Available headroom for model checkpoint download in bytes.
    pub available_bytes: u64,
}

impl StorageQuotaInfo {
    /// Compute quota info from quota and usage figures.
    #[must_use]
    pub const fn new(quota_bytes: u64, usage_bytes: u64) -> Self {
        let available_bytes = quota_bytes.saturating_sub(usage_bytes);
        Self {
            quota_bytes,
            usage_bytes,
            available_bytes,
        }
    }

    /// Check if the required byte size fits within available quota headroom.
    #[must_use]
    pub const fn has_capacity(&self, required_bytes: u64) -> bool {
        self.available_bytes >= required_bytes
    }
}

/// Quota evaluation outcome against a specific required download size.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum QuotaCheckStatus {
    /// Sufficient quota is available for download.
    Available(StorageQuotaInfo),
    /// Insufficient quota available to store checkpoint.
    Insufficient {
        /// Storage info for origin.
        info: StorageQuotaInfo,
        /// Required model size in bytes.
        required_bytes: u64,
    },
}

/// Manages storage quota estimation and persistence verification.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StorageQuotaManager {
    #[cfg(any(test, not(target_arch = "wasm32")))]
    mock_quota: Option<StorageQuotaInfo>,
    #[cfg(any(test, not(target_arch = "wasm32")))]
    mock_persist: Option<PersistenceStatus>,
}

impl StorageQuotaManager {
    /// Create a standard storage quota manager.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(any(test, not(target_arch = "wasm32")))]
    /// Set mock quota values for testing.
    #[must_use]
    pub const fn with_mock_quota(mut self, quota: StorageQuotaInfo) -> Self {
        self.mock_quota = Some(quota);
        self
    }

    #[cfg(any(test, not(target_arch = "wasm32")))]
    /// Set mock persistence status for testing.
    #[must_use]
    pub const fn with_mock_persistence(mut self, persist: PersistenceStatus) -> Self {
        self.mock_persist = Some(persist);
        self
    }

    /// Query the current storage estimate from `navigator.storage.estimate`.
    ///
    /// # Errors
    /// Returns `WebError::Opfs` or `WebError::Capability` if querying storage fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and web_sys DOM APIs are inherently !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn query_estimate(&self) -> Result<StorageQuotaInfo> {
        #[cfg(target_arch = "wasm32")]
        {
            let storage = get_storage_manager()?;
            let promise = storage.estimate().map_err(|e| {
                WebError::Capability(format!("navigator.storage.estimate call failed: {e:?}"))
            })?;
            let val = wasm_bindgen_futures::JsFuture::from(promise)
                .await
                .map_err(|e| WebError::Capability(format!("estimate promise rejected: {e:?}")))?;
            let quota = js_sys::Reflect::get(&val, &wasm_bindgen::JsValue::from_str("quota"))
                .map_or(0, |v| {
                    v.as_f64().map_or(0, |f| {
                        const MAX_U64_F64: f64 = 9_007_199_254_740_991.0;
                        if f.is_finite() && f > 0.0 {
                            // NOLINT: Storage quota in bytes is non-negative double float
                            #[expect(
                                clippy::cast_possible_truncation,
                                clippy::cast_sign_loss,
                                reason = "validated finite positive quota clamped to u64::MAX"
                            )]
                            {
                                f.min(MAX_U64_F64) as u64
                            }
                        } else {
                            0
                        }
                    })
                });
            let usage = js_sys::Reflect::get(&val, &wasm_bindgen::JsValue::from_str("usage"))
                .map_or(0, |v| {
                    v.as_f64().map_or(0, |f| {
                        const MAX_U64_F64: f64 = 9_007_199_254_740_991.0;
                        if f.is_finite() && f > 0.0 {
                            // NOLINT: Storage usage in bytes is non-negative double float
                            #[expect(
                                clippy::cast_possible_truncation,
                                clippy::cast_sign_loss,
                                reason = "validated finite positive usage clamped to u64::MAX"
                            )]
                            {
                                f.min(MAX_U64_F64) as u64
                            }
                        } else {
                            0
                        }
                    })
                });
            Ok(StorageQuotaInfo::new(quota, usage))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            core::future::ready(()).await;
            if let Some(mock) = self.mock_quota {
                Ok(mock)
            } else {
                // Default 10 GB quota, 1 GB usage for tests
                Ok(StorageQuotaInfo::new(
                    10 * 1024 * 1024 * 1024,
                    1024 * 1024 * 1024,
                ))
            }
        }
    }

    /// Request persistent storage via `navigator.storage.persist`.
    ///
    /// # Errors
    /// Returns [`WebError::Capability`] if browser storage API fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and web_sys DOM APIs are inherently !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn request_persistence(&self) -> Result<PersistenceStatus> {
        #[cfg(target_arch = "wasm32")]
        {
            let storage = get_storage_manager()?;
            let persist_fn =
                js_sys::Reflect::get(&storage, &wasm_bindgen::JsValue::from_str("persist"))
                    .map_err(|e| {
                        WebError::Capability(format!("Failed to query persist property: {e:?}"))
                    })?;

            if persist_fn.is_function() {
                let promise = storage.persist().map_err(|e| {
                    WebError::Capability(format!("navigator.storage.persist call failed: {e:?}"))
                })?;
                let val = wasm_bindgen_futures::JsFuture::from(promise)
                    .await
                    .map_err(|e| {
                        WebError::Capability(format!("persist promise rejected: {e:?}"))
                    })?;
                return Ok(if val.as_bool() == Some(true) {
                    PersistenceStatus::Granted
                } else {
                    PersistenceStatus::Refused
                });
            }

            let persisted_fn =
                js_sys::Reflect::get(&storage, &wasm_bindgen::JsValue::from_str("persisted"))
                    .map_err(|e| {
                        WebError::Capability(format!("Failed to query persisted property: {e:?}"))
                    })?;
            if persisted_fn.is_function() {
                let promise = storage.persisted().map_err(|e| {
                    WebError::Capability(format!("navigator.storage.persisted call failed: {e:?}"))
                })?;
                let val = wasm_bindgen_futures::JsFuture::from(promise)
                    .await
                    .map_err(|e| {
                        WebError::Capability(format!("persisted promise rejected: {e:?}"))
                    })?;
                return Ok(if val.as_bool() == Some(true) {
                    PersistenceStatus::Granted
                } else {
                    PersistenceStatus::Refused
                });
            }

            Ok(PersistenceStatus::Refused)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            core::future::ready(()).await;
            Ok(self.mock_persist.unwrap_or(PersistenceStatus::Granted))
        }
    }

    /// Strict precondition gate with explicit persistence acknowledgement (`L67.4.7`).
    ///
    /// Checks that persistent storage is granted (or `allow_unpersisted` was acknowledged)
    /// and that available quota >= `ceil(required_bytes * 1.05)`.
    ///
    /// # Errors
    /// Returns [`WebError::PersistenceRefused`] if persistent storage is refused and unacknowledged.
    /// Returns [`WebError::QuotaExceeded`] if available quota is below `ceil(required_bytes * 1.05)`.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and web_sys DOM APIs are inherently !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn verify_preconditions_with_ack(
        &self,
        required_bytes: u64,
        allow_unpersisted: bool,
    ) -> Result<StorageQuotaInfo> {
        let persist = self.request_persistence().await?;
        if !persist.is_granted() && !allow_unpersisted {
            return Err(WebError::PersistenceRefused);
        }

        let info = self.query_estimate().await?;
        let needed = flm_get::StorageQuotaReport::required_with_headroom(required_bytes);
        if !info.has_capacity(needed) {
            return Err(WebError::QuotaExceeded {
                required_bytes: needed,
                available_bytes: info.available_bytes,
            });
        }

        Ok(info)
    }

    /// Strict precondition gate: verify persistence is granted and quota is sufficient with 1.05 headroom (`L67.4.7`).
    ///
    /// # Errors
    /// Returns [`WebError::PersistenceRefused`] if `persist` was refused.
    /// Returns [`WebError::QuotaExceeded`] if quota is insufficient.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture and web_sys DOM APIs are inherently !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn verify_preconditions(&self, required_bytes: u64) -> Result<StorageQuotaInfo> {
        self.verify_preconditions_with_ack(required_bytes, false)
            .await
    }
}

#[cfg(target_arch = "wasm32")]
fn get_storage_manager() -> Result<web_sys::StorageManager> {
    use wasm_bindgen::JsCast;

    let storage = if let Some(window) = web_sys::window() {
        window.navigator().storage()
    } else {
        let global = js_sys::global();
        match global.dyn_into::<web_sys::WorkerGlobalScope>() {
            Ok(worker) => worker.navigator().storage(),
            Err(err) => {
                return Err(WebError::Capability(format!(
                    "Neither Window nor WorkerGlobalScope available for StorageManager: {err:?}"
                )));
            }
        }
    };
    if storage.is_undefined() || storage.is_null() {
        return Err(WebError::Capability(
            "navigator.storage is unavailable in non-secure HTTP contexts (requires HTTPS or localhost)".to_owned(),
        ));
    }
    Ok(storage)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_verify_preconditions_with_ack_enforces_persistence_and_headroom() {
        let quota_1gb = StorageQuotaInfo::new(1_000_000_000, 100_000_000);
        assert_eq!(quota_1gb.available_bytes, 900_000_000);

        // 1. Persistence refused without acknowledgement -> Err(WebError::PersistenceRefused)
        let refused_mgr = StorageQuotaManager::new()
            .with_mock_quota(quota_1gb)
            .with_mock_persistence(PersistenceStatus::Refused);
        let refused_res = refused_mgr
            .verify_preconditions_with_ack(500_000_000, false)
            .await;
        assert!(matches!(refused_res, Err(WebError::PersistenceRefused)));

        // 2. Persistence refused WITH acknowledgement (`allow_unpersisted = true`) -> succeeds
        let ack_res = refused_mgr
            .verify_preconditions_with_ack(500_000_000, true)
            .await;
        assert_eq!(
            ack_res.expect("acknowledged unpersisted succeeds"),
            quota_1gb
        );

        // 3. Persistence granted, quota sufficient with 1.05x headroom (800 MB * 1.05 = 840 MB <= 900 MB)
        let granted_mgr = StorageQuotaManager::new()
            .with_mock_quota(quota_1gb)
            .with_mock_persistence(PersistenceStatus::Granted);
        let ok_res = granted_mgr.verify_preconditions(800_000_000).await;
        assert_eq!(
            ok_res.expect("800 MB fits within 900 MB with 1.05x headroom"),
            quota_1gb
        );

        // 4. Quota exceeded when 1.05x headroom exceeds available (880 MB * 1.05 = 924 MB > 900 MB)
        let exceeded_res = granted_mgr.verify_preconditions(880_000_000).await;
        assert!(matches!(
            exceeded_res,
            Err(WebError::QuotaExceeded {
                required_bytes: 924_000_000,
                available_bytes: 900_000_000,
            })
        ));
    }
}
