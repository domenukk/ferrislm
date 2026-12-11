#![forbid(unsafe_code)]
//! Built-in `man` and `help` manual database for all `flm-box` shell applets and job-control primitives (`L116.B.1`).

use crate::CommandOutput;

/// Structured manual page entry for a `flm-box` applet or shell builtin (`L116.B.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppletManPage {
    /// Canonical command name (e.g. `"rg"`, `"jq"`, `"jobs"`).
    pub name: &'static str,
    /// One-line summary shown in `help` and tab-completion descriptions.
    pub summary: &'static str,
    /// Usage synopsis line.
    pub synopsis: &'static str,
    ///Supported flags for shell tab-completion and documentation.
    pub flags: &'static [(&'static str, &'static str)],
    /// Concrete examples for human users.
    pub examples: &'static [&'static str],
}

/// Complete registry of built-in `flm-box` manual pages (`L116.B.1`).
pub const MAN_PAGES: &[AppletManPage] = &[
    AppletManPage {
        name: "rg",
        summary: "Fast regex code search across workspace files (ripgrep)",
        synopsis: "rg [FLAGS] <PATTERN> [PATH...]",
        flags: &[
            ("-n, --line-number", "Show 1-based line numbers"),
            ("-i, --ignore-case", "Case-insensitive regex search"),
            ("-F, --fixed-strings", "Treat pattern as a literal string"),
            ("-l, --files-with-matches", "Print only matching file paths"),
            ("-c, --count", "Print count of matching lines per file"),
            ("-g, --glob <GLOB>", "Include/exclude files matching glob"),
            ("-A <N>", "Show N lines after each match"),
            ("-B <N>", "Show N lines before each match"),
            ("-C <N>", "Show N lines before and after each match"),
        ],
        examples: &[
            "rg -n \"pub struct\" crates/",
            "rg -i -g \"*.rs\" \"reclaimable\" crates/flm-common/",
        ],
    },
    AppletManPage {
        name: "fd",
        summary: "Fast file and directory finder across BoxVfs",
        synopsis: "fd [FLAGS] [PATTERN] [PATH]",
        flags: &[
            (
                "-e, --extension <EXT>",
                "Filter by file extension (e.g. rs, dart)",
            ),
            (
                "-t, --type <f|d>",
                "Filter by entry type: file (f) or directory (d)",
            ),
            ("-d, --max-depth <N>", "Maximum directory traversal depth"),
        ],
        examples: &["fd -e rs memory crates/", "fd -t d terminal app/lib/"],
    },
    AppletManPage {
        name: "jq",
        summary: "JSON processor and query filter",
        synopsis: "jq [-r] [-c] <FILTER> [FILE...]",
        flags: &[
            ("-r, --raw-output", "Output raw strings without JSON quotes"),
            ("-c, --compact-output", "Compact single-line JSON output"),
        ],
        examples: &[
            "cat config.json | jq .architectures",
            "jq -r .model_type config.json",
        ],
    },
    AppletManPage {
        name: "jj",
        summary: "Pure-Rust Jujutsu VCS engine over workspace commits & branches",
        synopsis: "jj <status|log|diff|commit|branch|restore|undo|op> [ARGS...]",
        flags: &[
            ("status", "Show working copy changes and parent commit"),
            ("log", "Show commit DAG history"),
            ("diff", "Show unified diff of modified files"),
            ("restore <PATH>", "Restore file from base commit"),
        ],
        examples: &["jj status", "jj diff", "jj log"],
    },
    AppletManPage {
        name: "git",
        summary: "Git-compatible CLI backed by JjWorkspaceEngine",
        synopsis: "git <status|diff|log|commit|checkout|branch|restore|blame> [ARGS...]",
        flags: &[
            ("status", "Show working tree status"),
            ("diff", "Show unified diff of unstaged changes"),
            ("log -n <N>", "Show recent commit history"),
            ("blame <FILE>", "Show line-by-line commit attribution"),
        ],
        examples: &["git status", "git diff", "git log -n 5"],
    },
    AppletManPage {
        name: "python3",
        summary: "In-process Monty Python 3.12 VM with BoxVfs & agent bridges",
        synopsis: "python3 [-c <CODE> | <SCRIPT.py> | -V]",
        flags: &[
            ("-c <CODE>", "Execute inline Python code string"),
            ("-V, --version", "Print Monty Python runtime version"),
        ],
        examples: &[
            "python3 -c \"print([x**2 for x in range(6)])\"",
            "python3 script.py",
        ],
    },
    AppletManPage {
        name: "jobs",
        summary: "List active background and suspended (Ctrl+Z) shell jobs",
        synopsis: "jobs [-l | -p]",
        flags: &[
            ("-l", "Include process/job IDs and detailed status"),
            ("-p", "Print only job IDs"),
        ],
        examples: &["jobs", "jobs -l"],
    },
    AppletManPage {
        name: "fg",
        summary: "Resume a suspended (Ctrl+Z) or background job in the foreground",
        synopsis: "fg [%JOB_ID]",
        flags: &[("%1", "Target job number 1 (defaults to most recent job %+)")],
        examples: &["fg", "fg %1"],
    },
    AppletManPage {
        name: "bg",
        summary: "Resume a suspended (Ctrl+Z) job in the background",
        synopsis: "bg [%JOB_ID]",
        flags: &[("%1", "Resume job number 1 in background")],
        examples: &["bg", "bg %1"],
    },
    AppletManPage {
        name: "kill",
        summary: "Send a signal (-9, -STOP, -CONT, -TERM) to a job (%n) or PID",
        synopsis: "kill [-s SIGNAL | -9 | -STOP | -CONT] <%JOB_ID | PID>",
        flags: &[
            ("-9, -KILL", "Terminate job immediately"),
            ("-STOP, -TSTP", "Suspend job (equivalent to Ctrl+Z)"),
            ("-CONT", "Continue stopped job"),
        ],
        examples: &["kill %1", "kill -STOP %1", "kill -9 %2"],
    },
    AppletManPage {
        name: "ls",
        summary: "List directory contents in BoxVfs",
        synopsis: "ls [-l] [-a] [-h] [PATH...]",
        flags: &[
            ("-l", "Long listing format with permissions and byte sizes"),
            ("-a", "Include hidden dotfiles"),
            ("-h", "Human-readable sizes (KiB, MiB, GiB)"),
        ],
        examples: &["ls -la", "ls -lh crates/"],
    },
    AppletManPage {
        name: "cat",
        summary: "Concatenate and print files with optional line numbering",
        synopsis: "cat [-n] <FILE...>",
        flags: &[("-n", "Number all output lines")],
        examples: &["cat -n Cargo.toml"],
    },
    AppletManPage {
        name: "grep",
        summary: "Search file contents using regular expressions",
        synopsis: "grep [-r] [-n] [-i] [-E] <PATTERN> [PATH...]",
        flags: &[
            ("-r, -R", "Recursive directory search"),
            ("-n", "Print line numbers"),
            ("-i", "Case-insensitive matching"),
            ("-v", "Invert match"),
        ],
        examples: &["grep -rn \"fn main\" crates/"],
    },
    AppletManPage {
        name: "find",
        summary: "Search for files in a directory hierarchy (safe BoxVfs walker)",
        synopsis: "find [PATH] [-name <GLOB>] [-type <f|d>] [-maxdepth <N>]",
        flags: &[
            ("-name <PATTERN>", "Match filename glob pattern"),
            ("-type <f|d>", "Match files (f) or directories (d)"),
            ("-maxdepth <N>", "Limit directory traversal depth"),
        ],
        examples: &["find crates -name \"*.rs\" -maxdepth 3"],
    },
    AppletManPage {
        name: "cargo",
        summary: "Rust package manager, compiler driver, formatter, linter, and test runner",
        synopsis: "cargo <new|init|check|clippy|test|fmt|build|run|eval|clean> [FLAGS] [ARGS...]",
        flags: &[
            (
                "new <PATH> [--lib]",
                "Create a new Rust binary or library package",
            ),
            (
                "init [PATH] [--lib]",
                "Initialize a Cargo package in an existing directory",
            ),
            (
                "check",
                "Analyze the current package and report compiler errors",
            ),
            ("clippy", "Run lint checks to catch common mistakes"),
            ("test", "Compile and execute unit and integration tests"),
            (
                "fmt [--check]",
                "Format all Rust source files in the workspace",
            ),
            ("run", "Compile and execute src/main.rs"),
            (
                "eval <SCRIPT.rs>",
                "Compile and execute a standalone .rs script",
            ),
        ],
        examples: &[
            "cargo new hello_ferris",
            "cargo check",
            "cargo test",
            "cargo fmt --check",
            "cargo eval script.rs",
        ],
    },
    AppletManPage {
        name: "rustc",
        summary: "The Rust compiler for single-file or crate compilation in BoxVfs",
        synopsis: "rustc [--edition 2024] [-o <OUT>] <FILE.rs>",
        flags: &[
            (
                "--edition <YEAR>",
                "Specify Rust language edition (default: 2024)",
            ),
            ("-o <FILE>", "Write compiled output binary to FILE"),
            ("--test", "Build a test harness binary"),
            ("-V, --version", "Print rustc version"),
        ],
        examples: &["rustc --edition 2024 main.rs -o app", "rustc --version"],
    },
    AppletManPage {
        name: "rustfmt",
        summary: "Format Rust code according to style guidelines",
        synopsis: "rustfmt [--edition 2024] [--check] [FILE.rs...]",
        flags: &[
            ("--check", "Check formatting and exit with 1 if diff exists"),
            ("--edition <YEAR>", "Rust edition to parse (default: 2024)"),
        ],
        examples: &["rustfmt src/main.rs", "rustfmt --check src/lib.rs"],
    },
    AppletManPage {
        name: "clippy",
        summary: "Rust linter alias for `cargo clippy`",
        synopsis: "clippy [FLAGS]",
        flags: &[("--version, -V", "Print clippy version")],
        examples: &["clippy"],
    },
    AppletManPage {
        name: "sh",
        summary: "POSIX shell with control flow, functions, arithmetic $((...)), and pipelines",
        synopsis: "sh [-c <SCRIPT> | <FILE.sh>]",
        flags: &[
            ("-c <SCRIPT>", "Execute inline POSIX shell script"),
            (
                "set -e / -u / -o pipefail",
                "Enable strict error and unset-variable checking",
            ),
        ],
        examples: &[
            "sh -c 'for f in src/*.rs; do wc -l \"$f\"; done'",
            "sh -c 'x=6; y=7; echo $((x * y))'",
        ],
    },
    AppletManPage {
        name: "man",
        summary: "Display structured manual pages for built-in shell applets",
        synopsis: "man <COMMAND>",
        flags: &[("-k <KEYWORD>", "Search manual page summaries by keyword")],
        examples: &["man rg", "man cargo", "man sh", "man jj", "man -k search"],
    },
];

/// Look up a manual page by command name (`L116.B.1`).
#[must_use]
pub fn lookup_man_page(name: &str) -> Option<&'static AppletManPage> {
    let trimmed = name.trim();
    let canonical = match trimmed {
        "python" => "python3",
        "bash" => "sh",
        "?" | "help" => "man",
        other => other,
    };
    MAN_PAGES.iter().find(|p| p.name == canonical)
}

/// Format a complete manual page for terminal display (`L116.B.1`).
#[must_use]
pub fn format_man_page(page: &AppletManPage) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _wrote = writeln!(
        out,
        "NAME\n    {} - {}\n\nSYNOPSIS\n    {}",
        page.name, page.summary, page.synopsis
    );
    if !page.flags.is_empty() {
        out.push_str("\nOPTIONS\n");
        for (flag, desc) in page.flags {
            let _wrote = writeln!(out, "    {flag:<26} {desc}");
        }
    }
    if !page.examples.is_empty() {
        out.push_str("\nEXAMPLES\n");
        for ex in page.examples {
            let _wrote = writeln!(out, "    $ {ex}");
        }
    }
    out
}

/// Execute the `man` or `help` applet (`L116.B.1`).
#[must_use]
pub fn execute_man_or_help(applet: &str, args: &[String]) -> CommandOutput {
    use std::fmt::Write as _;
    if applet == "help" && args.is_empty() {
        let mut out = String::from(
            "ferrisLM flm-box Interactive Shell — Built-in Commands & Job Control:\n\n",
        );
        for page in MAN_PAGES {
            let _wrote = writeln!(out, "  {:<12} {}", page.name, page.summary);
        }
        out.push_str(
            "\nJob Control:\n  <cmd> &      Run command in background\n  Ctrl+Z       Suspend active foreground job (SIGTSTP)\n  jobs [-l]    List stopped and background jobs\n  fg [%n]      Bring job %n to foreground\n  bg [%n]      Resume stopped job %n in background\n  kill [%n]    Terminate or signal job %n\n\nType `man <command>` or `<command> --help` for detailed options and examples.\n",
        );
        return CommandOutput::success(out);
    }

    if let Some(first) = args.first()
        && (first == "-k" || first == "--apropos")
    {
        let query = args
            .get(1)
            .map_or_else(String::new, |s| s.to_ascii_lowercase());
        let mut matches_out = String::new();
        for page in MAN_PAGES {
            if page.name.contains(&query) || page.summary.to_ascii_lowercase().contains(&query) {
                let _wrote = writeln!(matches_out, "{} (1) - {}", page.name, page.summary);
            }
        }
        if matches_out.is_empty() {
            return CommandOutput {
                stdout: String::new(),
                stderr: format!("man: nothing appropriate for '{query}'\n"),
                exit_code: 1,
            };
        }
        return CommandOutput::success(matches_out);
    }

    let Some(target) = args.first() else {
        return execute_man_or_help("help", &[]);
    };

    if let Some(page) = lookup_man_page(target) {
        CommandOutput::success(format_man_page(page))
    } else {
        CommandOutput {
            stdout: String::new(),
            stderr: format!(
                "No manual entry for {target}. Run `help` to list all built-in applets.\n"
            ),
            exit_code: 1,
        }
    }
}
