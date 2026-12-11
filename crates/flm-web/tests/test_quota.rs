// verification-level: V5
//! Integration tests for [`StorageQuotaManager`] in flm-web.
#![cfg(test)]
#![cfg(not(target_arch = "wasm32"))]

use flm_web::{PersistenceStatus, StorageQuotaInfo, StorageQuotaManager, WebError};

#[tokio::test]
async fn test_quota_info_calculations() {
    let quota = StorageQuotaInfo::new(1000, 400);
    assert_eq!(quota.quota_bytes, 1000);
    assert_eq!(quota.usage_bytes, 400);
    assert_eq!(quota.available_bytes, 600);
    assert!(quota.has_capacity(500));
    assert!(quota.has_capacity(600));
    assert!(!quota.has_capacity(601));

    let overflow_usage = StorageQuotaInfo::new(100, 200);
    assert_eq!(overflow_usage.available_bytes, 0);
    assert!(!overflow_usage.has_capacity(1));
}

#[tokio::test]
async fn test_storage_quota_manager_granted_and_sufficient() {
    let mock_info = StorageQuotaInfo::new(10 * 1024 * 1024 * 1024, 2 * 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(mock_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    let estimate = manager.query_estimate().await.expect("query_estimate");
    assert_eq!(estimate.available_bytes, 8 * 1024 * 1024 * 1024);

    let persistence = manager
        .request_persistence()
        .await
        .expect("request_persistence");
    assert!(persistence.is_granted());

    // 4.63 GB model requirement fits in 8 GB headroom
    let required_model_bytes = 4_971_442_176u64; // ~4.63 GB
    let result = manager.verify_preconditions(required_model_bytes).await;
    assert!(result.is_ok());
    assert_eq!(result.expect("verify_preconditions"), mock_info);
}

#[tokio::test]
async fn test_storage_quota_manager_persistence_refused() {
    let mock_info = StorageQuotaInfo::new(10 * 1024 * 1024 * 1024, 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(mock_info)
        .with_mock_persistence(PersistenceStatus::Refused);

    let err = manager
        .verify_preconditions(1000)
        .await
        .expect_err("Persistence refused must fail");

    assert!(matches!(err, WebError::PersistenceRefused));
}

#[tokio::test]
async fn test_storage_quota_manager_quota_exceeded() {
    let mock_info = StorageQuotaInfo::new(5 * 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024);
    let manager = StorageQuotaManager::new()
        .with_mock_quota(mock_info)
        .with_mock_persistence(PersistenceStatus::Granted);

    // Available is 1 GB, required is 4.63 GB (headroom is ceil(4.63 GB * 1.05))
    let required_model_bytes = 4_971_442_176u64;
    let expected_needed = flm_get::StorageQuotaReport::required_with_headroom(required_model_bytes);
    let err = manager
        .verify_preconditions(required_model_bytes)
        .await
        .expect_err("Insufficient quota must fail");

    assert!(matches!(
        err,
        WebError::QuotaExceeded {
            required_bytes,
            available_bytes
        } if required_bytes == expected_needed && available_bytes == 1024 * 1024 * 1024
    ));
}
