#![forbid(unsafe_code)]
//! Structured tracing log streaming to Flutter UI isolate.

use crate::{api::dto::LogRecord, frb_generated::StreamSink, log_layer::register_log_sink};

/// Subscribes to real-time structured application logs.
pub fn log_stream(sink: StreamSink<LogRecord>) {
    register_log_sink(sink);
}
