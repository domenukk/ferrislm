// verification-level: V0
//! Disk usage of side-loaded (symlinked) model directories.
#![cfg(unix)]

use flm_chat::catalogue::calculate_dir_disk_usage;

const WEIGHTS_FILE: &str = "model.safetensors";
const CONFIG_FILE: &str = "config.json";
const WEIGHTS_BYTES: usize = 4096;
const CONFIG_BYTES: usize = 128;

#[tokio::test]
async fn symlinked_model_dir_is_measured_by_target() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let target = tmp.path().join("external").join("edge0-8b");
    std::fs::create_dir_all(&target).expect("target dir");
    std::fs::write(target.join(WEIGHTS_FILE), vec![0_u8; WEIGHTS_BYTES]).expect("weights");
    std::fs::write(target.join(CONFIG_FILE), vec![b' '; CONFIG_BYTES]).expect("config");

    let models = tmp.path().join("models");
    std::fs::create_dir_all(&models).expect("models dir");
    let link = models.join("edge0-8b");
    std::os::unix::fs::symlink(&target, &link).expect("symlink");

    let expected = u64::try_from(WEIGHTS_BYTES + CONFIG_BYTES).expect("fits");
    assert_eq!(
        calculate_dir_disk_usage(&link).await.expect("usage"),
        expected
    );
    assert_eq!(
        calculate_dir_disk_usage(&target).await.expect("usage"),
        expected
    );
}

#[tokio::test]
async fn nested_symlinks_are_not_followed() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let model = tmp.path().join("model");
    std::fs::create_dir_all(&model).expect("model dir");
    std::fs::write(model.join(WEIGHTS_FILE), vec![0_u8; WEIGHTS_BYTES]).expect("weights");
    std::os::unix::fs::symlink(&model, model.join("loop")).expect("nested symlink");

    let expected = u64::try_from(WEIGHTS_BYTES).expect("fits");
    assert_eq!(
        calculate_dir_disk_usage(&model).await.expect("usage"),
        expected
    );
}
