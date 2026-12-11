#![forbid(unsafe_code)]
//! Standard library module shims and sandboxed Rust host functions for the embedded `monty` Python VM.
//!
//! Provides `os.path.*` (`join`, `basename`, `dirname`, `splitext`, `getsize`, `abspath`),
//! `os.walk`, `os.rename`/`os.replace`, `os.getenv`, `glob.glob`, `hashlib` (`sha256`, `md5`, `sha1`),
//! `csv` (`reader`, `writer`, `DictReader`, `DictWriter`), `time` (`time`, `monotonic`, `sleep`, `strftime`),
//! `random` (`randint`, `random`, `uniform`, `choice`, `sample`, `shuffle`, `seed`),
//! `shutil` (`copy`, `copyfile`, `copy2`, `move`, `rmtree`), `statistics` (`mean`, `median`, `stdev`, `pstdev`, `variance`),
//! and `uuid` (`uuid4`).

use std::str::FromStr;

use flm_config::DEFAULT_MAX_TRAVERSAL_ENTRIES;
use monty_types::{ExcType, ExtFunctionResult, MontyException, MontyObject};

use crate::tools::python_vfs::extract_monty_str;

pub mod local_imports;
pub use local_imports::*;
mod pure_helpers;
pub mod python_http_handler;
pub use python_http_handler::*;
pub mod python_stdlib_fs;
pub use python_stdlib_fs::*;
pub mod python_stdlib_http;
pub use python_stdlib_http::*;

pub(crate) const PYTHON_STDLIB_RUNTIME_SOURCE: &str = concat!(
    include_str!("python_stdlib_runtime.py"),
    "\n",
    include_str!("python_stdlib_builtins_runtime.py"),
    "\n",
    include_str!("python_stdlib_http_runtime.py"),
);

const DOT_EXTENSION_CHAR: char = '.';
const DEFAULT_GLOB_STAR_PATTERN: &str = "*";
const DEFAULT_STRFTIME_ISO8601_FMT: &str = "%Y-%m-%dT%H:%M:%SZ";
const ENV_KEY_PWD: &str = "PWD";
const ENV_KEY_HOME: &str = "HOME";
const PYTHON_STATEMENT_PASS: &str = "pass";
const PYTHON_STATEMENT_IMPORT_PREFIX: &str = "import ";
const PYTHON_STATEMENT_FROM_PREFIX: &str = "from ";
const PYTHON_IMPORT_SPLITTER: &str = " import ";
const PYTHON_AS_SPLITTER: &str = " as ";
const PYTHON_STAR_IMPORT: &str = "*";
const PYTHON_STMT_SEPARATOR: &str = "; ";
const PYTHON_ASSIGN_OP: &str = " = ";
const TRIPLE_DOUBLE_QUOTE: &str = "\"\"\"";
const TRIPLE_SINGLE_QUOTE: &str = "'''";

const MAX_SLEEP_DURATION_SECS: f64 = 2.0;
const MIN_SLEEP_DURATION_SECS: f64 = 0.0;

const FN_OS_PATH_JOIN: &str = "__os_path_join";
const FN_OS_PATH_BASENAME: &str = "__os_path_basename";
const FN_OS_PATH_DIRNAME: &str = "__os_path_dirname";
const FN_OS_PATH_SPLITEXT: &str = "__os_path_splitext";
const FN_OS_PATH_GETSIZE: &str = "__os_path_getsize";
const FN_OS_PATH_ABSPATH: &str = "__os_path_abspath";
const FN_OS_PATH_EXISTS: &str = "__os_path_exists";
const FN_OS_PATH_ISFILE: &str = "__os_path_isfile";
const FN_OS_PATH_ISDIR: &str = "__os_path_isdir";
const FN_OS_WALK: &str = "__os_walk";
const FN_OS_RENAME: &str = "__os_rename";
const FN_OS_GETENV: &str = "__os_getenv";
const FN_OS_GETCWD: &str = "__os_getcwd";
const FN_OS_CHDIR: &str = "__os_chdir";
const FN_OS_LISTDIR: &str = "__os_listdir";
const FN_OS_REMOVE: &str = "__os_remove";
const FN_OS_MKDIR: &str = "__os_mkdir";
const FN_GLOB_GLOB: &str = "__glob_glob";
const FN_SHUTIL_COPY: &str = "__shutil_copy";
const FN_SHUTIL_RMTREE: &str = "__shutil_rmtree";
const FN_HASHLIB_SHA256_HEX: &str = "__hashlib_sha256_hex";
const FN_HASHLIB_SHA1_HEX: &str = "__hashlib_sha1_hex";
const FN_HASHLIB_MD5_HEX: &str = "__hashlib_md5_hex";
const FN_TIME_TIME: &str = "__time_time";
const FN_TIME_SLEEP: &str = "__time_sleep";
const FN_TIME_STRFTIME: &str = "__time_strftime";
const FN_TIME_PARSE_ISO: &str = "__time_parse_iso";
const FN_UUID_UUID4: &str = "__uuid_uuid4";
const FN_BUILTIN_DIR: &str = "dir";
const FN_BUILTIN_VARS: &str = "vars";
const FN_BUILTIN_CALLABLE: &str = "callable";

/// Strongly-typed identifier for host functions exposed to the embedded `monty` Python runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StdlibHostFunction {
    /// `os.path.join(*parts)`
    OsPathJoin,
    /// `os.path.basename(path)`
    OsPathBasename,
    /// `os.path.dirname(path)`
    OsPathDirname,
    /// `os.path.splitext(path)`
    OsPathSplitext,
    /// `os.path.getsize(path)`
    OsPathGetsize,
    /// `os.path.abspath(path)` / `os.path.normpath(path)`
    OsPathAbspath,
    /// `os.walk(top)`
    OsWalk,
    /// `os.rename(src, dst)` / `os.replace(src, dst)` / `shutil.move(src, dst)`
    OsRename,
    /// `os.getenv(key, default=None)`
    OsGetenv,
    /// `glob.glob(pattern)`
    GlobGlob,
    /// `shutil.copy(src, dst)` / `shutil.copyfile(src, dst)` / `shutil.copy2(src, dst)`
    ShutilCopy,
    /// `shutil.rmtree(path)`
    ShutilRmtree,
    /// `__hashlib_sha256_hex(data)`
    HashlibSha256Hex,
    /// `__hashlib_sha1_hex(data)`
    HashlibSha1Hex,
    /// `__hashlib_md5_hex(data)`
    HashlibMd5Hex,
    /// `time.time()` / `time.monotonic()` / `time.perf_counter()`
    TimeTime,
    /// `time.sleep(secs)`
    TimeSleep,
    /// `time.strftime(fmt[, epoch_secs])`
    TimeStrftime,
    /// `__time_parse_iso(iso_string)`
    TimeParseIso,
    /// `uuid.uuid4()`
    UuidUuid4,
    /// Builtin `dir([object])`
    BuiltinDir,
    /// Builtin `vars(object)`
    BuiltinVars,
    /// Builtin `callable(object)`
    BuiltinCallable,
    /// `__flm_http_server_start(host, port, directory)`
    HttpServerStart,
    /// `__flm_http_server_stop(server_id)`
    HttpServerStop,
}

impl StdlibHostFunction {
    /// Returns the canonical host function identifier string registered in `monty`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OsPathJoin => FN_OS_PATH_JOIN,
            Self::OsPathBasename => FN_OS_PATH_BASENAME,
            Self::OsPathDirname => FN_OS_PATH_DIRNAME,
            Self::OsPathSplitext => FN_OS_PATH_SPLITEXT,
            Self::OsPathGetsize => FN_OS_PATH_GETSIZE,
            Self::OsPathAbspath => FN_OS_PATH_ABSPATH,
            Self::OsWalk => FN_OS_WALK,
            Self::OsRename => FN_OS_RENAME,
            Self::OsGetenv => FN_OS_GETENV,
            Self::GlobGlob => FN_GLOB_GLOB,
            Self::ShutilCopy => FN_SHUTIL_COPY,
            Self::ShutilRmtree => FN_SHUTIL_RMTREE,
            Self::HashlibSha256Hex => FN_HASHLIB_SHA256_HEX,
            Self::HashlibSha1Hex => FN_HASHLIB_SHA1_HEX,
            Self::HashlibMd5Hex => FN_HASHLIB_MD5_HEX,
            Self::TimeTime => FN_TIME_TIME,
            Self::TimeSleep => FN_TIME_SLEEP,
            Self::TimeStrftime => FN_TIME_STRFTIME,
            Self::TimeParseIso => FN_TIME_PARSE_ISO,
            Self::UuidUuid4 => FN_UUID_UUID4,
            Self::BuiltinDir => FN_BUILTIN_DIR,
            Self::BuiltinVars => FN_BUILTIN_VARS,
            Self::BuiltinCallable => FN_BUILTIN_CALLABLE,
            Self::HttpServerStart => FN_HTTP_SERVER_START,
            Self::HttpServerStop => FN_HTTP_SERVER_STOP,
        }
    }

    /// Returns `true` if this host function accesses the host filesystem and requires `enable_vfs`.
    #[must_use]
    pub const fn requires_vfs(self) -> bool {
        matches!(
            self,
            Self::OsPathGetsize
                | Self::OsWalk
                | Self::OsRename
                | Self::GlobGlob
                | Self::ShutilCopy
                | Self::ShutilRmtree
                | Self::HttpServerStart
        )
    }
}

impl FromStr for StdlibHostFunction {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            FN_OS_PATH_JOIN => Ok(Self::OsPathJoin),
            FN_OS_PATH_BASENAME => Ok(Self::OsPathBasename),
            FN_OS_PATH_DIRNAME => Ok(Self::OsPathDirname),
            FN_OS_PATH_SPLITEXT => Ok(Self::OsPathSplitext),
            FN_OS_PATH_GETSIZE => Ok(Self::OsPathGetsize),
            FN_OS_PATH_ABSPATH => Ok(Self::OsPathAbspath),
            FN_OS_WALK => Ok(Self::OsWalk),
            FN_OS_RENAME => Ok(Self::OsRename),
            FN_OS_GETENV => Ok(Self::OsGetenv),
            FN_GLOB_GLOB => Ok(Self::GlobGlob),
            FN_SHUTIL_COPY => Ok(Self::ShutilCopy),
            FN_SHUTIL_RMTREE => Ok(Self::ShutilRmtree),
            FN_HASHLIB_SHA256_HEX => Ok(Self::HashlibSha256Hex),
            FN_HASHLIB_SHA1_HEX => Ok(Self::HashlibSha1Hex),
            FN_HASHLIB_MD5_HEX => Ok(Self::HashlibMd5Hex),
            FN_TIME_TIME => Ok(Self::TimeTime),
            FN_TIME_SLEEP => Ok(Self::TimeSleep),
            FN_TIME_STRFTIME => Ok(Self::TimeStrftime),
            FN_TIME_PARSE_ISO => Ok(Self::TimeParseIso),
            FN_UUID_UUID4 => Ok(Self::UuidUuid4),
            FN_BUILTIN_DIR => Ok(Self::BuiltinDir),
            FN_BUILTIN_VARS => Ok(Self::BuiltinVars),
            FN_BUILTIN_CALLABLE => Ok(Self::BuiltinCallable),
            FN_HTTP_SERVER_START => Ok(Self::HttpServerStart),
            FN_HTTP_SERVER_STOP => Ok(Self::HttpServerStop),
            _ => Err(()),
        }
    }
}

/// Host function names registered in `resolve_monty_name_lookup` for stdlib calls.
pub const STDLIB_HOST_FUNCTIONS: &[&str] = &[
    FN_OS_PATH_JOIN,
    FN_OS_PATH_BASENAME,
    FN_OS_PATH_DIRNAME,
    FN_OS_PATH_SPLITEXT,
    FN_OS_PATH_GETSIZE,
    FN_OS_PATH_ABSPATH,
    FN_OS_WALK,
    FN_OS_RENAME,
    FN_OS_GETENV,
    FN_GLOB_GLOB,
    FN_SHUTIL_COPY,
    FN_SHUTIL_RMTREE,
    FN_HASHLIB_SHA256_HEX,
    FN_HASHLIB_SHA1_HEX,
    FN_HASHLIB_MD5_HEX,
    FN_TIME_TIME,
    FN_TIME_SLEEP,
    FN_TIME_STRFTIME,
    FN_TIME_PARSE_ISO,
    FN_UUID_UUID4,
    FN_BUILTIN_DIR,
    FN_BUILTIN_VARS,
    FN_BUILTIN_CALLABLE,
    FN_HTTP_SERVER_START,
    FN_HTTP_SERVER_STOP,
];

/// Returns `true` if `name` is one of [`STDLIB_HOST_FUNCTIONS`].
#[must_use]
pub fn is_stdlib_host_function(name: &str) -> bool {
    StdlibHostFunction::from_str(name).is_ok()
}

/// Returns `true` if `name` is a stdlib host function that reads or mutates the virtual filesystem.
#[must_use]
pub fn is_filesystem_stdlib_host_function(name: &str) -> bool {
    StdlibHostFunction::from_str(name).is_ok_and(StdlibHostFunction::requires_vfs)
}

/// Token replacement pairs mapping `os.path.*`, `os.*`, `glob.*`, `shutil.*`, `time.*`, and `uuid.*`
/// to their underlying host functions.
pub const STDLIB_TOKEN_REPLACEMENTS: &[(&str, &str)] = &[
    ("os.path.join", FN_OS_PATH_JOIN),
    ("os.path.basename", FN_OS_PATH_BASENAME),
    ("os.path.dirname", FN_OS_PATH_DIRNAME),
    ("os.path.splitext", FN_OS_PATH_SPLITEXT),
    ("os.path.getsize", FN_OS_PATH_GETSIZE),
    ("os.path.abspath", FN_OS_PATH_ABSPATH),
    ("os.path.normpath", FN_OS_PATH_ABSPATH),
    ("os.walk", FN_OS_WALK),
    ("os.rename", FN_OS_RENAME),
    ("os.replace", FN_OS_RENAME),
    ("os.getenv", FN_OS_GETENV),
    ("glob.glob", FN_GLOB_GLOB),
    ("shutil.copy2", FN_SHUTIL_COPY),
    ("shutil.copyfile", FN_SHUTIL_COPY),
    ("shutil.copy", FN_SHUTIL_COPY),
    ("shutil.move", FN_OS_RENAME),
    ("shutil.rmtree", FN_SHUTIL_RMTREE),
    ("time.time", FN_TIME_TIME),
    ("time.monotonic", FN_TIME_TIME),
    ("time.perf_counter", FN_TIME_TIME),
    ("time.sleep", FN_TIME_SLEEP),
    ("time.strftime", FN_TIME_STRFTIME),
    ("uuid.uuid4", FN_UUID_UUID4),
    ("os.path.relpath", "__os_path_relpath"),
    ("os.path.expanduser", "__os_path_expanduser"),
    ("os.subprocess", "__flm_subprocess_run"),
    ("os.system", "__flm_os_system"),
    ("os.popen", "__flm_os_popen"),
    ("subprocess.run", "__flm_subprocess_run"),
    ("subprocess.check_output", "__flm_subprocess_check_output"),
    ("subprocess.check_call", "__flm_subprocess_check_call"),
    ("subprocess.call", "__flm_subprocess_call"),
    ("subprocess.getoutput", "__flm_subprocess_getoutput"),
    (
        "subprocess.getstatusoutput",
        "__flm_subprocess_getstatusoutput",
    ),
    ("subprocess.Popen", "__FlmPopen"),
    ("subprocess.CompletedProcess", "CompletedProcess"),
    ("subprocess.PIPE", "PIPE"),
    ("subprocess.STDOUT", "STDOUT"),
    ("subprocess.DEVNULL", "DEVNULL"),
    ("datetime.datetime.now", "__FlmDatetimeClass.now"),
    ("datetime.datetime.utcnow", "__FlmDatetimeClass.utcnow"),
    (
        "datetime.datetime.fromtimestamp",
        "__FlmDatetimeClass.fromtimestamp",
    ),
    (
        "datetime.datetime.fromisoformat",
        "__FlmDatetimeClass.fromisoformat",
    ),
    ("datetime.date.today", "__FlmDateClass.today"),
    (
        "datetime.date.fromisoformat",
        "__FlmDateClass.fromisoformat",
    ),
    ("http.server.test", "__flm_http_server_test"),
    ("http.server.serve", "__flm_http_server_serve"),
];

/// Virtualized Python standard library modules intercepted before `monty` compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StdlibModuleKind {
    Sys,
    Os,
    OsPath,
    Subprocess,
    Glob,
    Shutil,
    Time,
    Uuid,
    Hashlib,
    Csv,
    Random,
    Statistics,
    Datetime,
    Io,
    Mobile,
    Http,
    HttpServer,
    HttpClient,
    Socket,
    Socketserver,
    Functools,
    Threading,
    Urllib,
    UrllibRequest,
    UrllibParse,
    Llm,
    Agent,
    Agents,
    Tools,
}

impl StdlibModuleKind {
    const fn canonical_module_object(self) -> Option<&'static str> {
        match self {
            Self::Sys => Some("sys"),
            Self::Os => Some("os"),
            Self::OsPath => Some("os.path"),
            Self::Subprocess => Some("subprocess"),
            Self::Hashlib => Some("hashlib"),
            Self::Csv => Some("csv"),
            Self::Random => Some("random"),
            Self::Statistics => Some("statistics"),
            Self::Datetime => Some("datetime"),
            Self::Io => Some("io"),
            Self::Mobile => Some("mobile"),
            Self::Http => Some("http"),
            Self::HttpServer => Some("http.server"),
            Self::HttpClient => Some("http.client"),
            Self::Socket => Some("socket"),
            Self::Socketserver => Some("socketserver"),
            Self::Functools => Some("functools"),
            Self::Threading => Some("threading"),
            Self::Urllib => Some("urllib"),
            Self::UrllibRequest => Some("urllib.request"),
            Self::UrllibParse => Some("urllib.parse"),
            Self::Tools => Some("tools"),
            Self::Glob
            | Self::Shutil
            | Self::Time
            | Self::Uuid
            | Self::Llm
            | Self::Agent
            | Self::Agents => None,
        }
    }

    const fn requires_runtime_preamble(self) -> bool {
        matches!(
            self,
            Self::Sys
                | Self::Subprocess
                | Self::Hashlib
                | Self::Csv
                | Self::Random
                | Self::Statistics
                | Self::Datetime
                | Self::Io
                | Self::Mobile
                | Self::Os
                | Self::OsPath
                | Self::Http
                | Self::HttpServer
                | Self::HttpClient
                | Self::Socket
                | Self::Socketserver
                | Self::Functools
                | Self::Threading
                | Self::Urllib
                | Self::UrllibRequest
                | Self::UrllibParse
        )
    }

    fn resolve_symbol_binding(self, symbol: &str) -> Option<&'static str> {
        match (self, symbol) {
            (Self::Sys, "argv") => Some("sys.argv"),
            (Self::Sys, "path") => Some("sys.path"),
            (Self::Sys, "stdin") => Some("sys.stdin"),
            (Self::Sys, "stdout") => Some("sys.stdout"),
            (Self::Sys, "stderr") => Some("sys.stderr"),
            (Self::Sys, "exit") => Some("sys.exit"),
            (Self::Sys, "platform") => Some("sys.platform"),
            (Self::Sys, "version") => Some("sys.version"),
            (Self::Os, "getcwd") => Some(FN_OS_GETCWD),
            (Self::Os, "chdir") => Some(FN_OS_CHDIR),
            (Self::Os, "listdir") => Some(FN_OS_LISTDIR),
            (Self::Os, "remove" | "unlink") => Some(FN_OS_REMOVE),
            (Self::Os, "mkdir" | "makedirs") => Some(FN_OS_MKDIR),
            (Self::Os, "walk") => Some(FN_OS_WALK),
            (Self::Os, "rename" | "replace") | (Self::Shutil, "move") => Some(FN_OS_RENAME),
            (Self::Os, "getenv") => Some(FN_OS_GETENV),
            (Self::Os, "system") => Some("__flm_os_system"),
            (Self::Os, "popen") => Some("__flm_os_popen"),
            (Self::Os, "subprocess") | (Self::Subprocess, "run") => Some("__flm_subprocess_run"),
            (Self::Subprocess, "check_output") => Some("__flm_subprocess_check_output"),
            (Self::Subprocess, "check_call") => Some("__flm_subprocess_check_call"),
            (Self::Subprocess, "call") => Some("__flm_subprocess_call"),
            (Self::Subprocess, "getoutput") => Some("__flm_subprocess_getoutput"),
            (Self::Subprocess, "getstatusoutput") => Some("__flm_subprocess_getstatusoutput"),
            (Self::Subprocess, "Popen") => Some("__FlmPopen"),
            (Self::Subprocess, "CompletedProcess") => Some("CompletedProcess"),
            (Self::Subprocess, "PIPE") => Some("PIPE"),
            (Self::Subprocess, "STDOUT") => Some("STDOUT"),
            (Self::Subprocess, "DEVNULL") => Some("DEVNULL"),
            (Self::OsPath, "join") => Some(FN_OS_PATH_JOIN),
            (Self::OsPath, "basename") => Some(FN_OS_PATH_BASENAME),
            (Self::OsPath, "dirname") => Some(FN_OS_PATH_DIRNAME),
            (Self::OsPath, "splitext") => Some(FN_OS_PATH_SPLITEXT),
            (Self::OsPath, "getsize") => Some(FN_OS_PATH_GETSIZE),
            (Self::OsPath, "abspath" | "normpath") => Some(FN_OS_PATH_ABSPATH),
            (Self::OsPath, "exists") => Some(FN_OS_PATH_EXISTS),
            (Self::OsPath, "isfile") => Some(FN_OS_PATH_ISFILE),
            (Self::OsPath, "isdir") => Some(FN_OS_PATH_ISDIR),
            (Self::OsPath, "relpath") => Some("__os_path_relpath"),
            (Self::OsPath, "expanduser") => Some("__os_path_expanduser"),
            (Self::Glob, "glob") => Some(FN_GLOB_GLOB),
            (Self::Datetime, "datetime") => Some("__FlmDatetimeClass"),
            (Self::Datetime, "date") => Some("__FlmDateClass"),
            (Self::Datetime, "timezone") => Some("timezone"),
            (Self::Datetime, "timedelta") => Some("timedelta"),
            (Self::Shutil, "copy" | "copyfile" | "copy2") => Some(FN_SHUTIL_COPY),
            (Self::Shutil, "rmtree") => Some(FN_SHUTIL_RMTREE),
            (Self::Time, "time" | "monotonic" | "perf_counter") => Some(FN_TIME_TIME),
            (Self::Time, "sleep") => Some(FN_TIME_SLEEP),
            (Self::Time, "strftime") => Some(FN_TIME_STRFTIME),
            (Self::Uuid, "uuid4") => Some(FN_UUID_UUID4),
            (Self::Hashlib, "sha256") => Some("hashlib.sha256"),
            (Self::Hashlib, "md5") => Some("hashlib.md5"),
            (Self::Hashlib, "sha1") => Some("hashlib.sha1"),
            (Self::Csv, "reader") => Some("csv.reader"),
            (Self::Csv, "writer") => Some("csv.writer"),
            (Self::Csv, "DictReader") => Some("csv.DictReader"),
            (Self::Csv, "DictWriter") => Some("csv.DictWriter"),
            (Self::Random, "random") => Some("random.random"),
            (Self::Random, "randint") => Some("random.randint"),
            (Self::Random, "randrange") => Some("random.randrange"),
            (Self::Random, "uniform") => Some("random.uniform"),
            (Self::Random, "choice") => Some("random.choice"),
            (Self::Random, "shuffle") => Some("random.shuffle"),
            (Self::Random, "sample") => Some("random.sample"),
            (Self::Random, "seed") => Some("random.seed"),
            (Self::Statistics, "mean") => Some("statistics.mean"),
            (Self::Statistics, "median") => Some("statistics.median"),
            (Self::Statistics, "stdev") => Some("statistics.stdev"),
            (Self::Statistics, "pstdev") => Some("statistics.pstdev"),
            (Self::Statistics, "pvariance") => Some("statistics.pvariance"),
            (Self::Statistics, "variance") => Some("statistics.variance"),
            (Self::Http, "server") => Some("http.server"),
            (Self::Http, "client") => Some("http.client"),
            (Self::HttpClient, "HTTPConnection") => Some("http.client.HTTPConnection"),
            (Self::HttpClient, "HTTPSConnection") => Some("http.client.HTTPSConnection"),
            (Self::HttpClient, "HTTPResponse") => Some("http.client.HTTPResponse"),
            (Self::Socket, "AF_INET") => Some("socket.AF_INET"),
            (Self::Socket, "AF_INET6") => Some("socket.AF_INET6"),
            (Self::Socket, "SOCK_STREAM") => Some("socket.SOCK_STREAM"),
            (Self::Socket, "SOCK_DGRAM") => Some("socket.SOCK_DGRAM"),
            (Self::Socket, "SOL_SOCKET") => Some("socket.SOL_SOCKET"),
            (Self::Socket, "SO_REUSEADDR") => Some("socket.SO_REUSEADDR"),
            (Self::Socket, "gethostname") => Some("socket.gethostname"),
            (Self::Socket, "gethostbyname") => Some("socket.gethostbyname"),
            (Self::Functools, "partial") => Some("functools.partial"),
            (Self::HttpServer, "HTTPServer") => Some("http.server.HTTPServer"),
            (Self::HttpServer, "ThreadingHTTPServer") => Some("http.server.ThreadingHTTPServer"),
            (Self::HttpServer, "SimpleHTTPRequestHandler") => {
                Some("http.server.SimpleHTTPRequestHandler")
            }
            (Self::HttpServer, "BaseHTTPRequestHandler") => {
                Some("http.server.BaseHTTPRequestHandler")
            }
            (Self::HttpServer, "test") => Some("http.server.test"),
            (Self::HttpServer, "serve") => Some("http.server.serve"),
            (Self::Socketserver, "TCPServer") => Some("socketserver.TCPServer"),
            (Self::Socketserver, "ThreadingTCPServer") => Some("socketserver.ThreadingTCPServer"),
            (Self::Threading, "Thread") => Some("threading.Thread"),
            (Self::Threading, "Lock") => Some("threading.Lock"),
            (Self::Threading, "RLock") => Some("threading.RLock"),
            (Self::Threading, "Event") => Some("threading.Event"),
            (Self::Io, "StringIO") => Some("io.StringIO"),
            (Self::Io, "BytesIO") => Some("io.BytesIO"),
            (Self::Urllib, "request") => Some("urllib.request"),
            (Self::Urllib, "parse") => Some("urllib.parse"),
            (Self::UrllibRequest, "urlopen") => Some("urllib.request.urlopen"),
            (Self::UrllibRequest, "Request") => Some("urllib.request.Request"),
            (Self::UrllibParse, "urlparse") => Some("urllib.parse.urlparse"),
            (Self::UrllibParse, "urlsplit") => Some("urllib.parse.urlsplit"),
            (Self::UrllibParse, "parse_qs") => Some("urllib.parse.parse_qs"),
            (Self::UrllibParse, "parse_qsl") => Some("urllib.parse.parse_qsl"),
            (Self::UrllibParse, "unquote") => Some("urllib.parse.unquote"),
            (Self::UrllibParse, "unquote_plus") => Some("urllib.parse.unquote_plus"),
            (Self::UrllibParse, "quote") => Some("urllib.parse.quote"),
            (Self::UrllibParse, "quote_plus") => Some("urllib.parse.quote_plus"),
            (Self::UrllibParse, "urlencode") => Some("urllib.parse.urlencode"),
            (Self::Llm, "chat") => Some("__llm_chat"),
            (Self::Llm, "generate") => Some("__llm_generate"),
            (Self::Llm, "complete") => Some("__llm_complete"),
            (Self::Llm, "query") => Some("__llm_query"),
            (Self::Llm, "batch") => Some("__llm_batch"),
            (Self::Llm, "embed") => Some("__llm_embed"),
            (Self::Llm, "models") => Some("__llm_models"),
            (Self::Agent | Self::Agents, "run") => Some("__agent_run"),
            (Self::Agent | Self::Agents, "spawn" | "spawn_agent") => Some("__agent_spawn"),
            (Self::Agent | Self::Agents, "consult_advisor") => Some("__agent_consult_advisor"),
            (Self::Agent | Self::Agents, "status") => Some("__agent_status"),
            _ => None,
        }
    }

    /// Returns all standard exported symbols and their canonical runtime expressions for `from <mod> import *`.
    pub(crate) const fn all_exported_symbols(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::HttpServer => &[
                ("HTTPServer", "http.server.HTTPServer"),
                ("ThreadingHTTPServer", "http.server.ThreadingHTTPServer"),
                (
                    "SimpleHTTPRequestHandler",
                    "http.server.SimpleHTTPRequestHandler",
                ),
                (
                    "BaseHTTPRequestHandler",
                    "http.server.BaseHTTPRequestHandler",
                ),
                ("test", "http.server.test"),
                ("serve", "http.server.serve"),
            ],
            Self::Http => &[("server", "http.server"), ("client", "http.client")],
            Self::HttpClient => &[
                ("HTTPConnection", "http.client.HTTPConnection"),
                ("HTTPSConnection", "http.client.HTTPSConnection"),
                ("HTTPResponse", "http.client.HTTPResponse"),
            ],
            Self::Socket => &[
                ("AF_INET", "socket.AF_INET"),
                ("SOCK_STREAM", "socket.SOCK_STREAM"),
                ("SOL_SOCKET", "socket.SOL_SOCKET"),
                ("SO_REUSEADDR", "socket.SO_REUSEADDR"),
                ("gethostname", "socket.gethostname"),
                ("gethostbyname", "socket.gethostbyname"),
            ],
            Self::Functools => &[("partial", "functools.partial")],
            Self::Socketserver => &[
                ("TCPServer", "socketserver.TCPServer"),
                ("ThreadingTCPServer", "socketserver.ThreadingTCPServer"),
            ],
            Self::Threading => &[
                ("Thread", "threading.Thread"),
                ("Lock", "threading.Lock"),
                ("RLock", "threading.RLock"),
                ("Event", "threading.Event"),
            ],
            Self::Urllib => &[("request", "urllib.request"), ("parse", "urllib.parse")],
            Self::UrllibRequest => &[
                ("urlopen", "urllib.request.urlopen"),
                ("Request", "urllib.request.Request"),
            ],
            Self::UrllibParse => &[
                ("urlparse", "urllib.parse.urlparse"),
                ("urlsplit", "urllib.parse.urlsplit"),
                ("parse_qs", "urllib.parse.parse_qs"),
                ("parse_qsl", "urllib.parse.parse_qsl"),
                ("unquote", "urllib.parse.unquote"),
                ("unquote_plus", "urllib.parse.unquote_plus"),
            ],
            Self::OsPath => &[
                ("join", FN_OS_PATH_JOIN),
                ("basename", FN_OS_PATH_BASENAME),
                ("dirname", FN_OS_PATH_DIRNAME),
                ("splitext", FN_OS_PATH_SPLITEXT),
                ("getsize", FN_OS_PATH_GETSIZE),
                ("abspath", FN_OS_PATH_ABSPATH),
                ("normpath", FN_OS_PATH_ABSPATH),
                ("exists", FN_OS_PATH_EXISTS),
                ("isfile", FN_OS_PATH_ISFILE),
                ("isdir", FN_OS_PATH_ISDIR),
                ("relpath", "__os_path_relpath"),
                ("expanduser", "__os_path_expanduser"),
            ],
            Self::Os => &[
                ("getcwd", FN_OS_GETCWD),
                ("chdir", FN_OS_CHDIR),
                ("listdir", FN_OS_LISTDIR),
                ("remove", FN_OS_REMOVE),
                ("unlink", FN_OS_REMOVE),
                ("mkdir", FN_OS_MKDIR),
                ("makedirs", FN_OS_MKDIR),
                ("walk", FN_OS_WALK),
                ("rename", FN_OS_RENAME),
                ("replace", FN_OS_RENAME),
                ("getenv", FN_OS_GETENV),
                ("system", "__flm_os_system"),
                ("popen", "__flm_os_popen"),
            ],
            Self::Subprocess => &[
                ("run", "__flm_subprocess_run"),
                ("check_output", "__flm_subprocess_check_output"),
                ("check_call", "__flm_subprocess_check_call"),
                ("call", "__flm_subprocess_call"),
                ("getoutput", "__flm_subprocess_getoutput"),
                ("getstatusoutput", "__flm_subprocess_getstatusoutput"),
                ("Popen", "__FlmPopen"),
                ("CompletedProcess", "CompletedProcess"),
                ("PIPE", "PIPE"),
                ("STDOUT", "STDOUT"),
                ("DEVNULL", "DEVNULL"),
            ],
            Self::Glob => &[("glob", FN_GLOB_GLOB)],
            Self::Shutil => &[
                ("copy", FN_SHUTIL_COPY),
                ("copyfile", FN_SHUTIL_COPY),
                ("copy2", FN_SHUTIL_COPY),
                ("move", FN_OS_RENAME),
                ("rmtree", FN_SHUTIL_RMTREE),
            ],
            Self::Time => &[
                ("time", FN_TIME_TIME),
                ("monotonic", FN_TIME_TIME),
                ("perf_counter", FN_TIME_TIME),
                ("sleep", FN_TIME_SLEEP),
                ("strftime", FN_TIME_STRFTIME),
            ],
            Self::Uuid => &[("uuid4", FN_UUID_UUID4)],
            Self::Hashlib => &[
                ("sha256", "hashlib.sha256"),
                ("md5", "hashlib.md5"),
                ("sha1", "hashlib.sha1"),
            ],
            Self::Csv => &[
                ("reader", "csv.reader"),
                ("writer", "csv.writer"),
                ("DictReader", "csv.DictReader"),
                ("DictWriter", "csv.DictWriter"),
            ],
            Self::Random => &[
                ("random", "random.random"),
                ("randint", "random.randint"),
                ("uniform", "random.uniform"),
                ("choice", "random.choice"),
                ("shuffle", "random.shuffle"),
                ("sample", "random.sample"),
                ("seed", "random.seed"),
            ],
            Self::Statistics => &[
                ("mean", "statistics.mean"),
                ("median", "statistics.median"),
                ("stdev", "statistics.stdev"),
                ("pstdev", "statistics.pstdev"),
                ("variance", "statistics.variance"),
            ],
            Self::Datetime => &[
                ("datetime", "__FlmDatetimeClass"),
                ("date", "__FlmDateClass"),
                ("timezone", "timezone"),
                ("timedelta", "timedelta"),
            ],
            Self::Sys => &[
                ("argv", "sys.argv"),
                ("stdin", "sys.stdin"),
                ("stdout", "sys.stdout"),
                ("stderr", "sys.stderr"),
                ("exit", "sys.exit"),
                ("platform", "sys.platform"),
                ("version", "sys.version"),
            ],
            Self::Io => &[("StringIO", "io.StringIO"), ("BytesIO", "io.BytesIO")],
            Self::Mobile => &[
                ("poll_events", "__flm_mobile_poll_events"),
                ("emit_action", "__flm_mobile_emit_action"),
                ("device_info", "__flm_mobile_device_info"),
            ],
            Self::Llm => &[
                ("chat", "__llm_chat"),
                ("generate", "__llm_generate"),
                ("complete", "__llm_complete"),
                ("query", "__llm_query"),
                ("batch", "__llm_batch"),
                ("embed", "__llm_embed"),
                ("models", "__llm_models"),
            ],
            Self::Agent | Self::Agents => &[
                ("run", "__agent_run"),
                ("spawn", "__agent_spawn"),
                ("consult_advisor", "__agent_consult_advisor"),
                ("status", "__agent_status"),
            ],
            Self::Tools => &[],
        }
    }
}

impl FromStr for StdlibModuleKind {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "sys" => Ok(Self::Sys),
            "os" => Ok(Self::Os),
            "os.path" => Ok(Self::OsPath),
            "subprocess" => Ok(Self::Subprocess),
            "glob" => Ok(Self::Glob),
            "shutil" => Ok(Self::Shutil),
            "time" => Ok(Self::Time),
            "uuid" => Ok(Self::Uuid),
            "hashlib" => Ok(Self::Hashlib),
            "csv" => Ok(Self::Csv),
            "random" => Ok(Self::Random),
            "statistics" => Ok(Self::Statistics),
            "datetime" => Ok(Self::Datetime),
            "io" => Ok(Self::Io),
            "mobile" => Ok(Self::Mobile),
            "http" => Ok(Self::Http),
            "http.server" => Ok(Self::HttpServer),
            "http.client" => Ok(Self::HttpClient),
            "socket" => Ok(Self::Socket),
            "socketserver" => Ok(Self::Socketserver),
            "functools" => Ok(Self::Functools),
            "threading" => Ok(Self::Threading),
            "urllib" => Ok(Self::Urllib),
            "urllib.request" => Ok(Self::UrllibRequest),
            "urllib.parse" => Ok(Self::UrllibParse),
            "llm" => Ok(Self::Llm),
            "agent" => Ok(Self::Agent),
            "agents" => Ok(Self::Agents),
            "tools" => Ok(Self::Tools),
            _ => Err(()),
        }
    }
}

/// Rewrites `import` and `from <module> import <symbol> [as <alias>]` statements for virtualized
/// stdlib modules.
///
/// Operates outside multiline strings, emitting explicit symbol/alias bindings and prepending
/// `python_stdlib_runtime.py` when `hashlib`, `csv`, `random`, or `statistics` are imported.
#[must_use]
pub fn inject_python_stdlib_preambles(code: &str) -> String {
    let mut runtime_already_loaded = false;
    inject_python_stdlib_preambles_with_state(code, &mut runtime_already_loaded)
}

/// Stateful variant of [`inject_python_stdlib_preambles`] for persistent `MontyRepl` sessions.
///
/// When `*runtime_already_loaded` is `false` and the snippet imports a stdlib module requiring
/// `python_stdlib_runtime.py`, prepends the runtime definitions once and sets
/// `*runtime_already_loaded = true`. Subsequent snippets in the same REPL session reuse the
/// already-defined runtime classes in global scope without re-parsing or re-executing the preamble.
#[must_use]
pub fn inject_python_stdlib_preambles_with_state(
    code: &str,
    runtime_already_loaded: &mut bool,
) -> String {
    let mut need_runtime_preamble = code.contains("subprocess.")
        || code.contains("sys.")
        || code.contains("os.")
        || code.contains("os.subprocess")
        || code.contains("os.system")
        || code.contains("os.popen")
        || code.contains("http.")
        || code.contains("HTTPServer")
        || code.contains("SimpleHTTPRequestHandler")
        || code.contains("BaseHTTPRequestHandler")
        || code.contains("socket.")
        || code.contains("functools.")
        || code.contains("bytearray")
        || code.contains("globals")
        || code.contains("mobile")
        || code.contains("__len__")
        || code.contains("__bool__")
        || code.contains("__call__");
    let mut out_lines = Vec::new();
    let mut active_triple_quote: Option<&'static str> = None;

    for line in code.lines() {
        if let Some(delim) = active_triple_quote {
            out_lines.push(line.to_owned());
            if count_unescaped_occurrences(line, delim) % 2 == 1 {
                active_triple_quote = None;
            }
            continue;
        }

        let rewritten = rewrite_single_import_line(line, &mut need_runtime_preamble);
        active_triple_quote = detect_unclosed_triple_quote(line);
        out_lines.push(rewritten);
    }

    let (rewritten_body, lowered_handler) =
        lower_http_request_handler_subclasses(&out_lines.join("\n"));
    need_runtime_preamble |= lowered_handler;
    if need_runtime_preamble && !*runtime_already_loaded {
        *runtime_already_loaded = true;
        crate::tools::python_bridge::insert_python_preamble_after_header(
            &rewritten_body,
            PYTHON_STDLIB_RUNTIME_SOURCE,
        )
    } else {
        rewritten_body
    }
}

fn rewrite_single_import_line(line: &str, need_runtime_preamble: &mut bool) -> String {
    let trimmed = line.trim();
    let indent_len = line.len().saturating_sub(line.trim_start().len());
    let indent = line.get(0..indent_len).unwrap_or("");

    if (trimmed.starts_with(PYTHON_STATEMENT_IMPORT_PREFIX)
        || trimmed.starts_with(PYTHON_STATEMENT_FROM_PREFIX))
        && trimmed.contains(';')
    {
        let rewritten_stmts: Vec<String> = trimmed
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|stmt| rewrite_single_import_line(stmt, need_runtime_preamble))
            .collect();
        let newline_sep = format!("\n{indent}");
        return format!("{indent}{}", rewritten_stmts.join(&newline_sep));
    }

    if let Some(rest) = trimmed.strip_prefix(PYTHON_STATEMENT_IMPORT_PREFIX) {
        let mut kept_native_imports = Vec::new();
        let mut alias_bindings = Vec::new();
        for clause in rest.split(',') {
            let item = clause.trim();
            if item.is_empty() {
                continue;
            }
            let (mod_name, alias_opt) = match item.split_once(PYTHON_AS_SPLITTER) {
                Some((m, a)) => (m.trim(), Some(a.trim())),
                None => (item, None),
            };
            match StdlibModuleKind::from_str(mod_name) {
                Ok(kind) => {
                    if kind.requires_runtime_preamble() {
                        *need_runtime_preamble = true;
                    }
                    if let (Some(alias), Some(canonical_obj)) =
                        (alias_opt, kind.canonical_module_object())
                        && alias != canonical_obj
                    {
                        alias_bindings.push(format!("{alias}{PYTHON_ASSIGN_OP}{canonical_obj}"));
                    }
                }
                Err(()) => kept_native_imports.push(item),
            }
        }

        let mut statements = Vec::new();
        if !kept_native_imports.is_empty() {
            statements.push(format!(
                "{PYTHON_STATEMENT_IMPORT_PREFIX}{}",
                kept_native_imports.join(", ")
            ));
        }
        statements.extend(alias_bindings);
        if statements.is_empty() {
            return format!("{indent}{PYTHON_STATEMENT_PASS}");
        }
        return format!("{indent}{}", statements.join(PYTHON_STMT_SEPARATOR));
    }

    if let Some(after_from) = trimmed.strip_prefix(PYTHON_STATEMENT_FROM_PREFIX)
        && let Some((mod_part, imported_part)) = after_from.split_once(PYTHON_IMPORT_SPLITTER)
        && let Ok(kind) = StdlibModuleKind::from_str(mod_part.trim())
    {
        if kind.requires_runtime_preamble() {
            *need_runtime_preamble = true;
        }
        let mut bindings = Vec::new();
        for raw_sym in imported_part.split(',') {
            let sym_clause = raw_sym.trim();
            if sym_clause.is_empty() {
                continue;
            }
            if sym_clause == PYTHON_STAR_IMPORT {
                for &(sym_name, target_expr) in kind.all_exported_symbols() {
                    if sym_name != target_expr {
                        bindings.push(format!("{sym_name}{PYTHON_ASSIGN_OP}{target_expr}"));
                    }
                }
                continue;
            }
            let (sym_name, local_name) = match sym_clause.split_once(PYTHON_AS_SPLITTER) {
                Some((s, a)) => (s.trim(), a.trim()),
                None => (sym_clause, sym_clause),
            };
            if let Some(target_expr) = kind.resolve_symbol_binding(sym_name)
                && local_name != target_expr
            {
                bindings.push(format!("{local_name}{PYTHON_ASSIGN_OP}{target_expr}"));
            }
        }
        if bindings.is_empty() {
            return format!("{indent}{PYTHON_STATEMENT_PASS}");
        }
        return format!("{indent}{}", bindings.join(PYTHON_STMT_SEPARATOR));
    }

    line.to_owned()
}

fn detect_unclosed_triple_quote(line: &str) -> Option<&'static str> {
    if count_unescaped_occurrences(line, TRIPLE_DOUBLE_QUOTE) % 2 == 1 {
        Some(TRIPLE_DOUBLE_QUOTE)
    } else if count_unescaped_occurrences(line, TRIPLE_SINGLE_QUOTE) % 2 == 1 {
        Some(TRIPLE_SINGLE_QUOTE)
    } else {
        None
    }
}

fn count_unescaped_occurrences(haystack: &str, needle: &str) -> usize {
    let mut count = 0usize;
    let mut offset = 0usize;
    while let Some(rel_idx) = haystack.get(offset..).and_then(|s| s.find(needle)) {
        let abs_idx = offset + rel_idx;
        let escaped = abs_idx > 0 && haystack.as_bytes().get(abs_idx - 1) == Some(&b'\\');
        if !escaped {
            count += 1;
        }
        offset = abs_idx + needle.len();
    }
    count
}

fn require_str_arg(
    args: &[MontyObject],
    index: usize,
    fn_label: &'static str,
) -> Result<String, MontyException> {
    args.get(index).and_then(extract_monty_str).ok_or_else(|| {
        MontyException::new(
            ExcType::TypeError,
            Some(format!(
                "{fn_label}() missing required string argument at position {index}"
            )),
        )
    })
}

/// Handles stdlib host function calls (`__os_path_*`, `__os_walk`, `__glob_glob`, `__hashlib_*`, etc.).
pub(crate) fn try_handle_stdlib_function(
    function_name: &str,
    args: &[MontyObject],
    sandbox: &crate::tools::FsSandbox,
    tool_name: &crate::types::ToolName,
) -> Option<ExtFunctionResult> {
    let Ok(host_fn) = StdlibHostFunction::from_str(function_name) else {
        return None;
    };
    let outcome = dispatch_stdlib_host_function(host_fn, args, sandbox, tool_name);
    Some(match outcome {
        Ok(obj) => ExtFunctionResult::Return(obj),
        Err(exc) => ExtFunctionResult::Error(exc),
    })
}

pub(crate) use pure_helpers::try_handle_pure_stdlib_function;

fn dispatch_stdlib_host_function(
    host_fn: StdlibHostFunction,
    args: &[MontyObject],
    sandbox: &crate::tools::FsSandbox,
    tool_name: &crate::types::ToolName,
) -> Result<MontyObject, MontyException> {
    let virtual_cwd = sandbox_virtual_cwd(sandbox);
    if let Some(pure_res) = try_handle_pure_stdlib_function(host_fn, args, &virtual_cwd) {
        return pure_res;
    }
    match host_fn {
        StdlibHostFunction::OsPathGetsize => {
            let p = require_str_arg(args, 0, FN_OS_PATH_GETSIZE)?;
            let resolved = sandbox.resolve_path(tool_name, &p).map_err(|err| {
                MontyException::new(ExcType::PermissionError, Some(err.to_string()))
            })?;
            let meta = std::fs::metadata(&resolved).map_err(|io_err| {
                MontyException::new(
                    ExcType::OSError,
                    Some(format!("{FN_OS_PATH_GETSIZE}('{p}'): {io_err}")),
                )
            })?;
            let size_i64 = i64::try_from(meta.len()).map_err(|conv_err| {
                MontyException::new(
                    ExcType::OverflowError,
                    Some(format!(
                        "{FN_OS_PATH_GETSIZE}('{p}') size exceeds i64::MAX: {conv_err}"
                    )),
                )
            })?;
            Ok(MontyObject::int(size_i64))
        }
        StdlibHostFunction::OsRename => {
            let src = require_str_arg(args, 0, FN_OS_RENAME)?;
            let dst = require_str_arg(args, 1, FN_OS_RENAME)?;
            crate::tools::python_vfs::execute_sandboxed_os_rename(
                sandbox,
                tool_name,
                &src,
                &dst,
                FN_OS_RENAME,
            )?;
            Ok(MontyObject::none())
        }
        StdlibHostFunction::ShutilCopy => {
            let src = require_str_arg(args, 0, FN_SHUTIL_COPY)?;
            let dst = require_str_arg(args, 1, FN_SHUTIL_COPY)?;
            crate::tools::python_vfs::execute_sandboxed_shutil_copy(
                sandbox,
                tool_name,
                &src,
                &dst,
                FN_SHUTIL_COPY,
            )?;
            Ok(MontyObject::string(dst))
        }
        StdlibHostFunction::ShutilRmtree => {
            let target = require_str_arg(args, 0, FN_SHUTIL_RMTREE)?;
            crate::tools::python_vfs::execute_sandboxed_shutil_rmtree(
                sandbox,
                tool_name,
                &target,
                FN_SHUTIL_RMTREE,
            )?;
            Ok(MontyObject::none())
        }
        StdlibHostFunction::OsWalk => {
            let top = match args.first().and_then(extract_monty_str) {
                Some(s) => s,
                None => CURRENT_DIR_STR.to_owned(),
            };
            let resolved_top = sandbox.resolve_path(tool_name, &top).map_err(|err| {
                MontyException::new(ExcType::PermissionError, Some(err.to_string()))
            })?;
            let mut tuples = Vec::new();
            let mut visited_entries = 0usize;
            collect_walk_tuples(
                &resolved_top,
                &top,
                &mut tuples,
                &mut visited_entries,
                DEFAULT_MAX_TRAVERSAL_ENTRIES,
            )?;
            Ok(MontyObject::list(tuples))
        }
        StdlibHostFunction::GlobGlob => {
            let pattern = match args.first().and_then(extract_monty_str) {
                Some(s) => s,
                None => DEFAULT_GLOB_STAR_PATTERN.to_owned(),
            };
            let (base_dir, effective_pattern) =
                if let Some(stripped) = pattern.strip_prefix(VIRTUAL_WORKSPACE_PREFIX) {
                    (sandbox.root().to_path_buf(), stripped.to_owned())
                } else {
                    (sandbox.cwd(), pattern)
                };
            let mut matches = Vec::new();
            let mut visited_entries = 0usize;
            collect_glob_matches(
                &base_dir,
                &base_dir,
                &effective_pattern,
                &mut matches,
                &mut visited_entries,
                DEFAULT_MAX_TRAVERSAL_ENTRIES,
            )?;
            matches.sort();
            Ok(MontyObject::list(
                matches.into_iter().map(MontyObject::string),
            ))
        }
        StdlibHostFunction::HttpServerStart => {
            execute_sandboxed_http_server_start(sandbox, tool_name, args)
        }
        StdlibHostFunction::HttpServerStop => execute_sandboxed_http_server_stop(args),
        StdlibHostFunction::OsPathJoin
        | StdlibHostFunction::OsPathBasename
        | StdlibHostFunction::OsPathDirname
        | StdlibHostFunction::OsPathSplitext
        | StdlibHostFunction::OsPathAbspath
        | StdlibHostFunction::OsGetenv
        | StdlibHostFunction::HashlibSha256Hex
        | StdlibHostFunction::HashlibSha1Hex
        | StdlibHostFunction::HashlibMd5Hex
        | StdlibHostFunction::TimeTime
        | StdlibHostFunction::TimeSleep
        | StdlibHostFunction::TimeStrftime
        | StdlibHostFunction::TimeParseIso
        | StdlibHostFunction::UuidUuid4
        | StdlibHostFunction::BuiltinDir
        | StdlibHostFunction::BuiltinVars
        | StdlibHostFunction::BuiltinCallable => Ok(MontyObject::none()),
    }
}

fn sandbox_virtual_cwd(sandbox: &crate::tools::FsSandbox) -> String {
    let rel = sandbox.workspace_context().cwd_relative();
    let rel_str = rel.as_str().trim_matches(PATH_SEPARATOR_CHAR);
    if rel_str.is_empty() || rel_str == CURRENT_DIR_STR {
        VIRTUAL_WORKSPACE_ROOT.to_owned()
    } else {
        format!("{VIRTUAL_WORKSPACE_PREFIX}{rel_str}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stdlib_import_rewriting_handles_aliases_from_imports_and_node_modules_walk() {
        let script = r#"import os, csv as csv_mod, hashlib as hl, json
from os.path import join, basename as bname
from hashlib import sha256 as h256
literal = """
from hashlib import sha256
import os
"""
"#;
        let rewritten = inject_python_stdlib_preambles(script);
        assert!(rewritten.contains("import json"));
        assert!(rewritten.contains("csv_mod = csv"));
        assert!(rewritten.contains("hl = hashlib"));
        assert!(rewritten.contains("join = __os_path_join; bname = __os_path_basename"));
        assert!(rewritten.contains("h256 = hashlib.sha256"));
        assert!(rewritten.contains("from hashlib import sha256\nimport os"));
    }
}
