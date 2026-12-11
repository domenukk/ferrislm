//! Command-line classification shared by this crate's `harness = false` Criterion benches.
//!
//! `cargo test --all-targets -- --test-threads=1` forwards libtest-only flags to every bench
//! binary. Criterion 0.5 declares `--test` and `--nocapture` but no libtest thread flags, so its
//! parser aborts with `error: unexpected argument found` and fails the whole test run. Each bench
//! therefore classifies its own command line and, when libtest flags are present, executes its
//! benchmark bodies once with assertions instead of handing the line to Criterion.

/// Libtest flags that Criterion 0.5's argument parser does not declare.
const LIBTEST_ONLY_FLAGS: [&str; 5] = [
    "--test-threads",
    "--format",
    "--logfile",
    "--show-output",
    "--report-time",
];

/// Separator between a long flag and an inline value (`--test-threads=1`).
const FLAG_VALUE_SEPARATOR: char = '=';

/// How a benchmark binary was invoked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BenchInvocation {
    /// `cargo bench`: Criterion parses the command line and takes measurements.
    Measure,
    /// `cargo test`: run every benchmark body once and assert the result it produced.
    SelfTest,
}

impl BenchInvocation {
    /// Classify this process' command line.
    #[must_use]
    pub(crate) fn from_env() -> Self {
        Self::classify(std::env::args().skip(1))
    }

    /// Classify `args`, the command line without `argv[0]`.
    fn classify(args: impl Iterator<Item = String>) -> Self {
        for arg in args {
            let flag = match arg.split_once(FLAG_VALUE_SEPARATOR) {
                Some((flag, _value)) => flag.to_owned(),
                None => arg,
            };
            if LIBTEST_ONLY_FLAGS.contains(&flag.as_str()) {
                return Self::SelfTest;
            }
        }
        Self::Measure
    }
}
