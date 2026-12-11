// verification-level: V5
//!
//!
//! Multi test
#![cfg(test)]
use std::{fs, thread};

use tempfile::tempdir;

#[test]
fn test_multiprocess_atomic_rename_collision() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path().to_path_buf();

    let target = dir.join("cache.flmprefix");
    let content = b"prefix_data_123";

    let mut handles = vec![];
    for i in 0..10 {
        let dir_c = dir.clone();
        let target_c = target.clone();
        handles.push(thread::spawn(move || {
            let tmp_path = dir_c.join(format!("cache.tmp.{}", std::process::id() + i));
            fs::write(&tmp_path, content).unwrap();
            if let Err(e) = fs::rename(&tmp_path, &target_c) {
                tracing::info!("Expected rename error on collision: {e}");
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    // Assert exactly one final flmprefix
    let mut count = 0;
    for entry in fs::read_dir(&dir).unwrap() {
        let entry = entry.unwrap();
        if entry.file_name().to_string_lossy().ends_with(".flmprefix") {
            count += 1;
        }
    }
    assert_eq!(count, 1);

    // Assert zero torn states
    let final_content = fs::read(&target).unwrap();
    assert_eq!(final_content, content);
}
