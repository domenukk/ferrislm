// verification-level: V5
#![forbid(unsafe_code)]
//! Tests for [`ScriptScheduler::next_due_at_ms`], the value platform wake-ups are armed against.
#![cfg(test)]

use std::error::Error;

use flm_chat::scripts::{
    RunScriptRequest, ScheduleScriptRequest, ScheduleSpec, ScriptRunner, ScriptScheduler,
};
use tempfile::TempDir;

const BASE_NOW_MS: u64 = 1_700_000_000_000;
const MS_PER_SECOND: u64 = 1_000;
const ONE_HOUR_SECS: u64 = 3_600;
const ONE_DAY_SECS: u64 = 86_400;

fn schedule_request(seconds: u64, label: &str) -> ScheduleScriptRequest {
    ScheduleScriptRequest {
        script: RunScriptRequest {
            root_id: "sandbox".to_owned(),
            rel_path: "noop.py".to_owned(),
            runner: ScriptRunner::EmbeddedPython,
            args: Vec::new(),
        },
        spec: ScheduleSpec::DelaySeconds { seconds },
        label: label.to_owned(),
    }
}

#[test]
fn empty_ledger_has_no_due_instant() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new()?;
    let scheduler = ScriptScheduler::open(temp_dir.path())?;
    assert_eq!(scheduler.next_due_at_ms(), None);
    Ok(())
}

#[test]
fn next_due_is_the_earliest_armed_task_and_ignores_cancelled_ones() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new()?;
    let scheduler = ScriptScheduler::open(temp_dir.path())?;

    let soon = scheduler.schedule(schedule_request(ONE_HOUR_SECS, "soon"), BASE_NOW_MS)?;
    let later = scheduler.schedule(schedule_request(ONE_DAY_SECS, "later"), BASE_NOW_MS)?;
    assert_eq!(
        scheduler.next_due_at_ms(),
        Some(BASE_NOW_MS + ONE_HOUR_SECS * MS_PER_SECOND)
    );

    assert!(scheduler.cancel(&soon.task_id, BASE_NOW_MS + 1)?);
    assert_eq!(
        scheduler.next_due_at_ms(),
        Some(BASE_NOW_MS + ONE_DAY_SECS * MS_PER_SECOND)
    );

    scheduler.remove(&later.task_id, BASE_NOW_MS + 2)?;
    assert_eq!(scheduler.next_due_at_ms(), None);
    Ok(())
}

#[test]
fn next_due_survives_reopen_from_ledger() -> Result<(), Box<dyn Error>> {
    let temp_dir = TempDir::new()?;
    {
        let scheduler = ScriptScheduler::open(temp_dir.path())?;
        scheduler.schedule(schedule_request(ONE_DAY_SECS, "nightly"), BASE_NOW_MS)?;
    }
    let reopened = ScriptScheduler::open(temp_dir.path())?;
    assert_eq!(
        reopened.next_due_at_ms(),
        Some(BASE_NOW_MS + ONE_DAY_SECS * MS_PER_SECOND)
    );
    Ok(())
}
