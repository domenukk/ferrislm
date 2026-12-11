// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L78.E.1`: Model-Driven `/review [scope] [--fix]` & `/security-review [base_ref]`.
#![cfg(test)]

use std::collections::HashMap;

use flm_chat::{
    FindingSeverity, ReviewCategory, ReviewCommandArgs, ReviewFinding, ReviewScope,
    SecurityFinding, SecurityVulnerabilityClass, apply_review_fixes_to_disk,
    run_model_driven_review, run_security_review,
};

#[test]
fn test_review_scopes_structured_findings_and_fix_application() {
    let args = ReviewCommandArgs::parse("branch:feature/auth --fix --ultra");
    assert_eq!(args.scope, ReviewScope::Branch("feature/auth".to_owned()));
    assert!(args.fix);
    assert!(args.ultra);

    let staged_args = ReviewCommandArgs::parse("staged");
    assert_eq!(staged_args.scope, ReviewScope::Staged);
    assert!(!staged_args.fix);

    let commit_args = ReviewCommandArgs::parse("commit:abc1234 --fix");
    assert_eq!(commit_args.scope, ReviewScope::Commit("abc1234".to_owned()));
    assert!(commit_args.fix);

    let diff = "\
diff --git a/src/auth.rs b/src/auth.rs
--- a/src/auth.rs
+++ b/src/auth.rs
@@ -1,4 +1,5 @@
 pub fn parse_header(raw: Option<&str>) -> Result<String, &'static str> {
-    Ok(String::new())
+    let val = raw.unwrap();
+    Ok(val.trim().to_owned())
 }
";

    let mut workspace_files = HashMap::new();
    workspace_files.insert(
        "src/auth.rs".to_owned(),
        "pub fn parse_header(raw: Option<&str>) -> Result<String, &'static str> {\n    let val = raw.unwrap();\n    Ok(val.trim().to_owned())\n}\n".to_owned(),
    );

    let llm_critique = serde_json::to_string(&vec![ReviewFinding {
        file: "src/auth.rs".to_owned(),
        start_line: 2,
        end_line: 2,
        severity: FindingSeverity::High,
        category: ReviewCategory::EdgeCase,
        message: "Unwrapping `raw` panics on missing Authorization header.".to_owned(),
        suggested_replacement: Some("    let val = raw.ok_or(\"missing header\")?;".to_owned()),
    }])
    .expect("serialize ReviewFinding");

    let report = run_model_driven_review(&args, diff, Some(&llm_critique), &mut workspace_files);

    assert_eq!(report.scope, ReviewScope::Branch("feature/auth".to_owned()));
    assert!(report.fix_requested);
    assert!(report.ultra_mode);
    assert!(report.prompt_rendered.contains("<diff>"));
    assert_eq!(report.findings.len(), 1);
    assert_eq!(report.findings[0].file_line_anchor(), "src/auth.rs:2");
    assert_eq!(report.applied_fixes.len(), 1);
    assert_eq!(report.applied_fixes[0].file, "src/auth.rs");
    assert_eq!(report.applied_fixes[0].start_line, 2);

    let updated = workspace_files.get("src/auth.rs").expect("updated file");
    assert!(updated.contains("let val = raw.ok_or(\"missing header\")?;"));
    assert!(!updated.contains("raw.unwrap()"));

    // Also verify on-disk patch application via apply_review_fixes_to_disk
    let temp = tempfile::tempdir().expect("tempdir");
    let src_dir = temp.path().join("src");
    std::fs::create_dir_all(&src_dir).expect("create src");
    let disk_file = src_dir.join("auth.rs");
    std::fs::write(
        &disk_file,
        "pub fn parse_header(raw: Option<&str>) -> Result<String, &'static str> {\n    let val = raw.unwrap();\n    Ok(val.trim().to_owned())\n}\n",
    )
    .expect("write initial auth.rs");

    let disk_fixes =
        apply_review_fixes_to_disk(temp.path(), &report.findings).expect("apply disk fixes");
    assert_eq!(disk_fixes.len(), 1);
    let disk_content = std::fs::read_to_string(&disk_file).expect("read patched auth.rs");
    assert!(disk_content.contains("let val = raw.ok_or(\"missing header\")?;"));
}

#[test]
fn test_security_review_audits_unsafe_injection_traversal_and_credentials() {
    let diff = "\
diff --git a/src/exec.rs b/src/exec.rs
--- a/src/exec.rs
+++ b/src/exec.rs
@@ -10,2 +10,6 @@
 pub fn run_handler(user_arg: &str) {
+    unsafe { std::ptr::write_volatile(0x0 as *mut u8, 1); }
+    let status = std::process::Command::new(\"sh\").arg(\"-c\").arg(format!(\"echo {}\", user_arg)).status();
+    let traversal_path = format!(\"/var/data/../../etc/{}\", user_arg);
+    let api_key = \"sk-live-secret-token-12345\";
 }
";

    let llm_findings = serde_json::to_string(&vec![SecurityFinding {
        file: "src/exec.rs".to_owned(),
        start_line: 11,
        end_line: 11,
        severity: FindingSeverity::Critical,
        vulnerability_class: SecurityVulnerabilityClass::UnsafeInvariant,
        description: "Null pointer volatile write inside unsafe block.".to_owned(),
        remediation: Some("Remove unsafe pointer write.".to_owned()),
    }])
    .expect("serialize SecurityFinding");

    let report = run_security_review(Some("origin/main"), diff, Some(&llm_findings));
    assert_eq!(report.base_ref, "origin/main");
    assert!(report.prompt_rendered.contains("origin/main"));
    assert!(report.findings.len() >= 4);

    let anchors: Vec<String> = report
        .findings
        .iter()
        .map(SecurityFinding::file_line_anchor)
        .collect();
    assert!(anchors.contains(&"src/exec.rs:11".to_owned()));
    assert!(anchors.contains(&"src/exec.rs:12".to_owned()));
    assert!(anchors.contains(&"src/exec.rs:13".to_owned()));
    assert!(anchors.contains(&"src/exec.rs:14".to_owned()));

    let classes: Vec<SecurityVulnerabilityClass> = report
        .findings
        .iter()
        .map(|f| f.vulnerability_class)
        .collect();
    assert!(classes.contains(&SecurityVulnerabilityClass::UnsafeInvariant));
    assert!(classes.contains(&SecurityVulnerabilityClass::CommandInjection));
    assert!(classes.contains(&SecurityVulnerabilityClass::PathTraversal));
    assert!(classes.contains(&SecurityVulnerabilityClass::CredentialExposure));
}
