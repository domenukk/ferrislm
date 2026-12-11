// verification-level: V5
//! Test to ensure async path does not contain blocking wait.
#![cfg(test)]

#[test]
fn test_async_path_contains_no_blocking_wait() {
    let source = std::fs::read_to_string("src/state_machine/sync.rs").unwrap();
    let mut in_async = false;
    for (i, line) in source.lines().enumerate() {
        if line.contains("async fn") {
            in_async = true;
        } else if line.contains("fn ") && !line.contains("async") {
            in_async = false;
        }
        assert!(
            !(in_async && line.contains("cmd.wait()")),
            "blocking cmd.wait() found in async function at line {}: {}",
            i + 1,
            line.trim()
        );
    }
}
