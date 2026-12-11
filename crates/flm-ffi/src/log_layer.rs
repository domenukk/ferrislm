#![forbid(unsafe_code)]
//! Tracing subscriber layer bridging log events into Dart `log_stream`.

use std::{
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
};

use tracing::{Event, Level, Subscriber};
use tracing_subscriber::{Layer, layer::Context};

use crate::{
    api::dto::LogRecord,
    frb_generated::StreamSink,
    names::{
        LEVEL_DEBUG, LEVEL_ERROR, LEVEL_INFO, LEVEL_TRACE, LEVEL_WARN, MAX_LOG_QUEUE_SIZE,
        TARGET_FLM_LOG,
    },
};

type SinkList = Vec<StreamSink<LogRecord>>;

const FLM_RUST_LOG_FILE_NAME: &str = "flm_rust.log";
const MAX_RUST_LOG_FILE_BYTES: u64 = 2 * 1024 * 1024;
const TRUNCATED_RUST_LOG_KEEP_BYTES: u64 = 512 * 1024;

struct LogFileState {
    path: PathBuf,
    file: Option<std::fs::File>,
    approx_bytes: u64,
}

static ACTIVE_LOG_SINKS: OnceLock<Arc<Mutex<SinkList>>> = OnceLock::new();
static LOG_FILE_STATE: OnceLock<Mutex<Option<LogFileState>>> = OnceLock::new();

fn get_log_sinks() -> &'static Arc<Mutex<SinkList>> {
    ACTIVE_LOG_SINKS.get_or_init(|| Arc::new(Mutex::new(Vec::new())))
}

fn get_log_file_slot() -> &'static Mutex<Option<LogFileState>> {
    LOG_FILE_STATE.get_or_init(|| Mutex::new(None))
}

fn open_append_log_file(path: &std::path::Path) -> Option<std::fs::File> {
    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        Ok(file) => Some(file),
        Err(err) => {
            tracing::warn!(target: TARGET_FLM_LOG, "failed opening {}: {err}", path.display());
            None
        }
    }
}

fn rotate_bounded_log_tail(path: &std::path::Path) -> u64 {
    use std::io::{Read as _, Seek as _, SeekFrom};

    let mut src = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(err) => {
            tracing::warn!(target: TARGET_FLM_LOG, "failed opening {} for rotation: {err}", path.display());
            return 0;
        }
    };
    let len = match src.metadata() {
        Ok(meta) => meta.len(),
        Err(err) => {
            tracing::warn!(target: TARGET_FLM_LOG, "failed reading {} metadata: {err}", path.display());
            return 0;
        }
    };
    let seek_offset = len.saturating_sub(TRUNCATED_RUST_LOG_KEEP_BYTES);
    let tail_span = len.saturating_sub(seek_offset);
    let Ok(tail_len) = usize::try_from(tail_span) else {
        return 0;
    };
    if let Err(err) = src.seek(SeekFrom::Start(seek_offset)) {
        tracing::warn!(target: TARGET_FLM_LOG, "failed seeking {} for rotation: {err}", path.display());
        return 0;
    }
    let mut tail = vec![0_u8; tail_len];
    if let Err(err) = src.read_exact(&mut tail) {
        tracing::warn!(target: TARGET_FLM_LOG, "failed reading tail of {}: {err}", path.display());
        return 0;
    }
    drop(src);
    let aligned = if seek_offset > 0 {
        match tail
            .iter()
            .position(|&b| b == b'\n')
            .and_then(|nl| tail.get(nl.saturating_add(1)..))
        {
            Some(slice) => slice,
            None => tail.as_slice(),
        }
    } else {
        tail.as_slice()
    };
    match std::fs::write(path, aligned) {
        Ok(()) => aligned.len() as u64,
        Err(err) => {
            tracing::warn!(target: TARGET_FLM_LOG, "failed rewriting rotated {}: {err}", path.display());
            0
        }
    }
}

/// Configures the bounded on-disk diagnostic log file inside `store_dir` (`< 2 MiB`).
pub fn set_log_store_dir(store_dir: &std::path::Path) {
    let path = store_dir.join(FLM_RUST_LOG_FILE_NAME);
    let approx_bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
    let file = open_append_log_file(&path);
    let mut guard = match get_log_file_slot().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    *guard = Some(LogFileState {
        path,
        file,
        approx_bytes,
    });
}

fn append_to_bounded_log_file(record: &LogRecord) {
    use std::io::Write as _;
    let line = format!(
        "[{}] {} {}: {}\n",
        record.timestamp_millis, record.level, record.target, record.message
    );
    let mut guard = match get_log_file_slot().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(ref mut state) = *guard {
        if state.approx_bytes >= MAX_RUST_LOG_FILE_BYTES {
            state.file = None;
            state.approx_bytes = rotate_bounded_log_tail(&state.path);
        }
        if state.file.is_none() {
            state.file = open_append_log_file(&state.path);
        }
        if let Some(ref mut file) = state.file
            && file.write_all(line.as_bytes()).is_ok()
        {
            state.approx_bytes = state.approx_bytes.saturating_add(line.len() as u64);
        }
    }
    drop(guard);
}

/// Registers a new Dart log stream sink to receive real-time structured logging.
pub fn register_log_sink(sink: StreamSink<LogRecord>) {
    init_ffi_tracing();
    let sinks = get_log_sinks();
    let mut guard = match sinks.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if guard.len() >= MAX_LOG_QUEUE_SIZE {
        guard.remove(0);
    }
    guard.push(sink);
}

const fn level_to_str(level: Level) -> &'static str {
    match level {
        Level::TRACE => LEVEL_TRACE,
        Level::DEBUG => LEVEL_DEBUG,
        Level::INFO => LEVEL_INFO,
        Level::WARN => LEVEL_WARN,
        Level::ERROR => LEVEL_ERROR,
    }
}

struct LogMessageVisitor {
    message: String,
}

impl tracing::field::Visit for LogMessageVisitor {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        use std::fmt::Write as _;
        if field.name() == "message" {
            self.message = format!("{value:?}");
        } else if self.message.is_empty() {
            self.message = format!("{}={value:?}", field.name());
        } else {
            let res = write!(self.message, " {}={value:?}", field.name());
            if let Err(err) = res {
                tracing::trace!("formatting debug field failed: {err:?}");
            }
        }
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        use std::fmt::Write as _;
        if field.name() == "message" {
            value.clone_into(&mut self.message);
        } else if self.message.is_empty() {
            self.message = format!("{}={value}", field.name());
        } else {
            let res = write!(self.message, " {}={value}", field.name());
            if let Err(err) = res {
                tracing::trace!("formatting str field failed: {err:?}");
            }
        }
    }
}

/// Tracing subscriber layer that broadcasts formatted log records to Dart sinks.
#[derive(Debug, Default, Clone, Copy)]
pub struct FfiTracingLayer;

impl<S: Subscriber> Layer<S> for FfiTracingLayer {
    fn enabled(&self, metadata: &tracing::Metadata<'_>, _ctx: Context<'_, S>) -> bool {
        *metadata.level() <= Level::INFO && metadata.target() != TARGET_FLM_LOG
    }

    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        let meta = event.metadata();
        if *meta.level() > Level::INFO {
            return;
        }
        let target = meta.target();
        if target == TARGET_FLM_LOG {
            return;
        }

        let mut visitor = LogMessageVisitor {
            message: String::new(),
        };
        event.record(&mut visitor);

        let record = LogRecord {
            level: level_to_str(*meta.level()).to_owned(),
            target: target.to_owned(),
            message: visitor.message,
            timestamp_millis: flm_chat::types::current_timestamp_millis(),
        };

        append_to_bounded_log_file(&record);
        broadcast_log_record(&record);
    }
}

fn broadcast_log_record(record: &LogRecord) {
    let sinks = get_log_sinks();
    let mut guard = match sinks.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };

    let mut failed_indices = Vec::new();
    for (idx, sink) in guard.iter().enumerate() {
        if let Err(err) = sink.add(record.clone()) {
            failed_indices.push(idx);
            tracing::trace!(target: TARGET_FLM_LOG, "log sink disconnected: {err:?}");
        }
    }

    for idx in failed_indices.into_iter().rev() {
        if idx < guard.len() {
            guard.remove(idx);
        }
    }
}

static TRACING_INITIALIZED: OnceLock<()> = OnceLock::new();

/// Initializes the global `tracing` subscriber with [`FfiTracingLayer`] if not already initialized.
pub fn init_ffi_tracing() {
    TRACING_INITIALIZED.get_or_init(|| {
        use tracing_subscriber::layer::SubscriberExt as _;
        let subscriber = tracing_subscriber::registry().with(FfiTracingLayer);
        if let Err(err) = tracing::subscriber::set_global_default(subscriber) {
            tracing::trace!(target: TARGET_FLM_LOG, "global tracing subscriber already set: {err}");
        }
    });
}
