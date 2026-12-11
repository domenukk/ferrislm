//! Linux Landlock backend for [`super::ProcessSandboxConfig`] (`L71.C.2`, `L164.A.2`).
//!
//! [`build`] runs in the parent: it probes the ABI, creates the ruleset, opens every rule path,
//! and adds all rules. [`restrict_self`] runs in the forked child and only issues
//! `prctl(PR_SET_NO_NEW_PRIVS)` + `landlock_restrict_self` (async-signal-safe raw syscalls).

use std::{
    io,
    mem::size_of,
    num::NonZeroU16,
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::fs::OpenOptionsExt,
    },
    path::{Path, PathBuf},
};

use super::{
    ContainmentUnavailable, ContainmentWarning, KernelContainment, NetworkContainment,
    PreparedContainment, ProcessSandboxConfig, SandboxSetupError,
};

/// `struct landlock_ruleset_attr` (ABI ≥ 4 layout; ABI < 4 kernels read only the first field).
#[repr(C)]
struct LandlockRulesetAttr {
    handled_access_fs: u64,
    handled_access_net: u64,
}

/// `struct landlock_path_beneath_attr` (`__attribute__((packed))` in the kernel UAPI).
#[repr(C, packed)]
struct LandlockPathBeneathAttr {
    allowed_access: u64,
    parent_fd: i32,
}

/// `struct landlock_net_port_attr` (ABI ≥ 4; `port` in host endianness).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LandlockNetPortAttr {
    allowed_access: u64,
    port: u64,
}

const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;
const LANDLOCK_RULE_NET_PORT: u32 = 2;
const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1 << 0;
const LANDLOCK_NO_FLAGS: u32 = 0;
/// Size of the ABI 1–3 ruleset attribute (`handled_access_fs` only).
const RULESET_ATTR_SIZE_FS_ONLY: usize = size_of::<u64>();
/// Empty network access bitmask when TCP containment is disabled or unsupported.
const HANDLED_NET_NONE: u64 = 0;
const STEP_LANDLOCK_CREATE_RULESET: &str = "landlock_create_ruleset";
const STEP_LANDLOCK_ADD_RULE: &str = "landlock_add_rule";
const STEP_LANDLOCK_ADD_NET_PORT_RULE: &str = "landlock_add_rule(net_port)";
const ETC_DIR: &str = "/etc";
const PYTHON_ETC_DIR_PREFIX: &str = "python";

/// First ABI handling `LANDLOCK_ACCESS_FS_REFER`.
const LANDLOCK_ABI_REFER: i64 = 2;
/// First ABI handling `LANDLOCK_ACCESS_FS_TRUNCATE`.
const LANDLOCK_ABI_TRUNCATE: i64 = 3;
/// First ABI handling TCP network access rights.
const LANDLOCK_ABI_NET: i64 = 4;

const LANDLOCK_ACCESS_FS_EXECUTE: u64 = 1 << 0;
const LANDLOCK_ACCESS_FS_WRITE_FILE: u64 = 1 << 1;
const LANDLOCK_ACCESS_FS_READ_FILE: u64 = 1 << 2;
const LANDLOCK_ACCESS_FS_READ_DIR: u64 = 1 << 3;
const LANDLOCK_ACCESS_FS_REMOVE_DIR: u64 = 1 << 4;
const LANDLOCK_ACCESS_FS_REMOVE_FILE: u64 = 1 << 5;
const LANDLOCK_ACCESS_FS_MAKE_CHAR: u64 = 1 << 6;
const LANDLOCK_ACCESS_FS_MAKE_DIR: u64 = 1 << 7;
const LANDLOCK_ACCESS_FS_MAKE_REG: u64 = 1 << 8;
const LANDLOCK_ACCESS_FS_MAKE_SOCK: u64 = 1 << 9;
const LANDLOCK_ACCESS_FS_MAKE_FIFO: u64 = 1 << 10;
const LANDLOCK_ACCESS_FS_MAKE_BLOCK: u64 = 1 << 11;
const LANDLOCK_ACCESS_FS_MAKE_SYM: u64 = 1 << 12;
const LANDLOCK_ACCESS_FS_REFER: u64 = 1 << 13;
const LANDLOCK_ACCESS_FS_TRUNCATE: u64 = 1 << 14;

const LANDLOCK_ACCESS_NET_BIND_TCP: u64 = 1 << 0;
const LANDLOCK_ACCESS_NET_CONNECT_TCP: u64 = 1 << 1;
const ALL_HANDLED_NET_TCP: u64 = LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP;

const ALL_HANDLED_FS: u64 = LANDLOCK_ACCESS_FS_EXECUTE
    | LANDLOCK_ACCESS_FS_WRITE_FILE
    | LANDLOCK_ACCESS_FS_READ_FILE
    | LANDLOCK_ACCESS_FS_READ_DIR
    | LANDLOCK_ACCESS_FS_REMOVE_DIR
    | LANDLOCK_ACCESS_FS_REMOVE_FILE
    | LANDLOCK_ACCESS_FS_MAKE_CHAR
    | LANDLOCK_ACCESS_FS_MAKE_DIR
    | LANDLOCK_ACCESS_FS_MAKE_REG
    | LANDLOCK_ACCESS_FS_MAKE_SOCK
    | LANDLOCK_ACCESS_FS_MAKE_FIFO
    | LANDLOCK_ACCESS_FS_MAKE_BLOCK
    | LANDLOCK_ACCESS_FS_MAKE_SYM
    | LANDLOCK_ACCESS_FS_REFER
    | LANDLOCK_ACCESS_FS_TRUNCATE;

const READ_EXEC: u64 =
    LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR;
/// File-only rights for character devices (directory rights return `EINVAL` on non-directories).
const DEV_NULL_ACCESS: u64 =
    LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_WRITE_FILE | LANDLOCK_ACCESS_FS_TRUNCATE;

const DEV_NULL: &str = "/dev/null";
const DEV_ZERO: &str = "/dev/zero";

/// `prctl` argument enabling a boolean option.
const PRCTL_ENABLE: libc::c_ulong = 1;
/// `prctl` unused trailing argument.
const PRCTL_UNUSED: libc::c_ulong = 0;

/// Whether a missing rule path aborts preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RuleRequirement {
    Required,
    Optional,
}

/// One path-beneath rule.
struct PathRule {
    path: PathBuf,
    access: u64,
    requirement: RuleRequirement,
}

/// Planned Landlock network ruleset state for a kernel ABI and [`NetworkContainment`].
#[derive(Debug, Clone, PartialEq, Eq)]
struct NetRulesetPlan {
    handled_access_net: u64,
    port_rule: Option<LandlockNetPortAttr>,
    warning: Option<ContainmentWarning>,
}

/// Computes the Landlock handled network bitmask, optional `LANDLOCK_RULE_NET_PORT` rule,
/// and ABI-degradation warning for `network` on a kernel reporting `abi`.
fn plan_net_ruleset(abi: i64, network: NetworkContainment) -> NetRulesetPlan {
    match network {
        NetworkContainment::Unrestricted => NetRulesetPlan {
            handled_access_net: HANDLED_NET_NONE,
            port_rule: None,
            warning: None,
        },
        NetworkContainment::DenyTcp if abi >= LANDLOCK_ABI_NET => NetRulesetPlan {
            handled_access_net: ALL_HANDLED_NET_TCP,
            port_rule: None,
            warning: None,
        },
        NetworkContainment::DenyTcpExceptProxy { proxy_port } if abi >= LANDLOCK_ABI_NET => {
            NetRulesetPlan {
                handled_access_net: ALL_HANDLED_NET_TCP,
                port_rule: Some(LandlockNetPortAttr {
                    allowed_access: LANDLOCK_ACCESS_NET_CONNECT_TCP,
                    port: u64::from(proxy_port.get()),
                }),
                warning: None,
            }
        }
        NetworkContainment::DenyTcp | NetworkContainment::DenyTcpExceptProxy { .. } => {
            NetRulesetPlan {
                handled_access_net: HANDLED_NET_NONE,
                port_rule: None,
                warning: Some(ContainmentWarning::NetworkUnrestricted { landlock_abi: abi }),
            }
        }
    }
}

/// Builds the complete Landlock ruleset in the parent process.
pub(super) fn build(
    config: &ProcessSandboxConfig,
) -> Result<PreparedContainment, SandboxSetupError> {
    let abi = probe_abi()?;
    let handled_fs = handled_fs_for_abi(abi);
    let net_plan = plan_net_ruleset(abi, config.network);
    if let Some(ContainmentWarning::NetworkUnrestricted { landlock_abi }) = net_plan.warning {
        tracing::warn!(
            landlock_abi,
            egress_proxy_port = config.network.egress_proxy_port().map(NonZeroU16::get),
            "Landlock ABI lacks TCP restriction; network stays unrestricted"
        );
    }
    let ruleset = create_ruleset(abi, handled_fs, net_plan.handled_access_net)?;
    for rule in path_rules(config, handled_fs) {
        add_path_rule(&ruleset, &rule, handled_fs)?;
    }
    if let Some(port_attr) = net_plan.port_rule {
        add_net_port_rule(&ruleset, port_attr)?;
    }
    Ok(PreparedContainment::Enforced {
        kernel: KernelContainment { ruleset },
        warning: net_plan.warning,
    })
}

const FILE_ONLY_MASK: u64 = LANDLOCK_ACCESS_FS_EXECUTE
    | LANDLOCK_ACCESS_FS_READ_FILE
    | LANDLOCK_ACCESS_FS_WRITE_FILE
    | LANDLOCK_ACCESS_FS_TRUNCATE;

const SYSTEM_READ_EXEC_DIRS: &[&str] = &[
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/system",
    "/etc/alternatives",
    "/etc/ssl/certs",
    "/run/systemd/resolve",
];

const SYSTEM_READ_ONLY_FILES: &[&str] = &[
    "/etc/ld.so.cache",
    "/etc/resolv.conf",
    "/etc/nsswitch.conf",
    "/etc/hosts",
    "/etc/host.conf",
    "/etc/mime.types",
    "/etc/protocols",
    "/etc/services",
    "/etc/localtime",
    "/etc/ssl/openssl.cnf",
    "/dev/urandom",
    "/dev/random",
    "/proc/meminfo",
    "/proc/cpuinfo",
    "/proc/version",
    "/proc/stat",
];

fn path_rules(config: &ProcessSandboxConfig, handled_fs: u64) -> Vec<PathRule> {
    let mut rules =
        Vec::with_capacity(SYSTEM_READ_EXEC_DIRS.len() + SYSTEM_READ_ONLY_FILES.len() + 8);
    for sys_dir in SYSTEM_READ_EXEC_DIRS {
        rules.push(PathRule {
            path: PathBuf::from(sys_dir),
            access: READ_EXEC,
            requirement: RuleRequirement::Optional,
        });
    }
    match std::fs::read_dir(ETC_DIR) {
        Ok(entries) => {
            for entry_res in entries {
                match entry_res {
                    Ok(entry) => {
                        if let Some(name) = entry.file_name().to_str()
                            && name.starts_with(PYTHON_ETC_DIR_PREFIX)
                        {
                            rules.push(PathRule {
                                path: entry.path(),
                                access: READ_EXEC,
                                requirement: RuleRequirement::Optional,
                            });
                        }
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, "skipping unreadable /etc entry during Landlock setup");
                    }
                }
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "unable to scan /etc for python runtime dirs during Landlock setup");
        }
    }
    for sys_file in SYSTEM_READ_ONLY_FILES {
        rules.push(PathRule {
            path: PathBuf::from(sys_file),
            access: LANDLOCK_ACCESS_FS_READ_FILE,
            requirement: RuleRequirement::Optional,
        });
    }
    for rw_char_dev in [DEV_NULL, DEV_ZERO] {
        rules.push(PathRule {
            path: PathBuf::from(rw_char_dev),
            access: DEV_NULL_ACCESS,
            requirement: RuleRequirement::Optional,
        });
    }
    rules.push(PathRule {
        path: config.workspace_root.clone(),
        access: handled_fs,
        requirement: RuleRequirement::Required,
    });
    if let Some(turn_tmp) = config.turn_tmp_dir.as_deref() {
        rules.push(PathRule {
            path: turn_tmp.to_path_buf(),
            access: handled_fs,
            requirement: RuleRequirement::Required,
        });
    }
    rules
}

const fn handled_fs_for_abi(abi: i64) -> u64 {
    let mut handled = ALL_HANDLED_FS;
    if abi < LANDLOCK_ABI_TRUNCATE {
        handled &= !LANDLOCK_ACCESS_FS_TRUNCATE;
    }
    if abi < LANDLOCK_ABI_REFER {
        handled &= !LANDLOCK_ACCESS_FS_REFER;
    }
    handled
}

fn probe_abi() -> Result<i64, SandboxSetupError> {
    // SAFETY: Version probe with a null attribute pointer and zero size, as documented for
    // `LANDLOCK_CREATE_RULESET_VERSION`; no memory is read or written.
    let abi = unsafe {
        libc::syscall(
            libc::SYS_landlock_create_ruleset,
            std::ptr::null::<LandlockRulesetAttr>(),
            0usize,
            LANDLOCK_CREATE_RULESET_VERSION,
        )
    };
    if abi <= 0 {
        let err = io::Error::last_os_error();
        return Err(SandboxSetupError::Unavailable(
            ContainmentUnavailable::LandlockUnsupported {
                detail: err.to_string(),
            },
        ));
    }
    Ok(abi)
}

fn create_ruleset(
    abi: i64,
    handled_fs: u64,
    handled_net: u64,
) -> Result<OwnedFd, SandboxSetupError> {
    let attr = LandlockRulesetAttr {
        handled_access_fs: handled_fs,
        handled_access_net: handled_net,
    };
    let attr_size = if abi >= LANDLOCK_ABI_NET {
        size_of::<LandlockRulesetAttr>()
    } else {
        RULESET_ATTR_SIZE_FS_ONLY
    };
    // SAFETY: `attr` is a valid, initialized `landlock_ruleset_attr` living for the call and
    // `attr_size` never exceeds its size.
    let ret = unsafe {
        libc::syscall(
            libc::SYS_landlock_create_ruleset,
            &raw const attr,
            attr_size,
            LANDLOCK_NO_FLAGS,
        )
    };
    if ret < 0 {
        return Err(kernel_error(
            STEP_LANDLOCK_CREATE_RULESET,
            &io::Error::last_os_error(),
        ));
    }
    let raw_fd = i32::try_from(ret).map_err(|err| SandboxSetupError::Kernel {
        step: STEP_LANDLOCK_CREATE_RULESET,
        detail: format!("returned descriptor {ret} does not fit in i32: {err}"),
    })?;
    // SAFETY: `raw_fd` is a fresh close-on-exec descriptor returned by the kernel and owned
    // exclusively here.
    Ok(unsafe { OwnedFd::from_raw_fd(raw_fd) })
}

fn add_path_rule(
    ruleset: &OwnedFd,
    rule: &PathRule,
    handled_fs: u64,
) -> Result<(), SandboxSetupError> {
    let resolved_opt_buf;
    let target_path: &Path = match rule.requirement {
        RuleRequirement::Required => rule.path.as_path(),
        RuleRequirement::Optional => match std::fs::canonicalize(&rule.path) {
            Ok(canon) => {
                resolved_opt_buf = canon;
                resolved_opt_buf.as_path()
            }
            Err(err) => {
                tracing::debug!(error = %err, path = %rule.path.display(), "optional Landlock rule path unavailable; access stays denied");
                return Ok(());
            }
        },
    };
    let is_dir = match std::fs::symlink_metadata(target_path) {
        Ok(meta) => meta.is_dir(),
        Err(err) => {
            if rule.requirement == RuleRequirement::Optional {
                tracing::debug!(error = %err, path = %target_path.display(), "optional Landlock metadata unavailable");
                return Ok(());
            }
            return Err(SandboxSetupError::RulePath {
                path: rule.path.clone(),
                detail: err.to_string(),
            });
        }
    };
    let opened = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_PATH | libc::O_NOFOLLOW)
        .open(target_path);
    let file = match (opened, rule.requirement) {
        (Ok(file), _) => file,
        (Err(err), RuleRequirement::Required) => {
            return Err(SandboxSetupError::RulePath {
                path: rule.path.clone(),
                detail: err.to_string(),
            });
        }
        (Err(err), RuleRequirement::Optional) => {
            tracing::warn!(error = %err, path = %rule.path.display(), "optional Landlock rule path unavailable; access stays denied");
            return Ok(());
        }
    };
    let effective_access = if is_dir {
        rule.access & handled_fs
    } else {
        rule.access & handled_fs & FILE_ONLY_MASK
    };
    let attr = LandlockPathBeneathAttr {
        allowed_access: effective_access,
        parent_fd: file.as_raw_fd(),
    };
    // SAFETY: `ruleset` and `file` are open descriptors for the duration of the call and `attr`
    // is a valid packed `landlock_path_beneath_attr`.
    let ret = unsafe {
        libc::syscall(
            libc::SYS_landlock_add_rule,
            ruleset.as_raw_fd(),
            LANDLOCK_RULE_PATH_BENEATH,
            &raw const attr,
            LANDLOCK_NO_FLAGS,
        )
    };
    if ret < 0 {
        let err = io::Error::last_os_error();
        return Err(SandboxSetupError::Kernel {
            step: STEP_LANDLOCK_ADD_RULE,
            detail: format!("{}: {err}", rule.path.display()),
        });
    }
    Ok(())
}

fn add_net_port_rule(
    ruleset: &OwnedFd,
    attr: LandlockNetPortAttr,
) -> Result<(), SandboxSetupError> {
    // SAFETY: `ruleset` is an open Landlock ruleset descriptor created with `handled_access_net`
    // containing `attr.allowed_access`, and `attr` is a valid initialized `landlock_net_port_attr`.
    let ret = unsafe {
        libc::syscall(
            libc::SYS_landlock_add_rule,
            ruleset.as_raw_fd(),
            LANDLOCK_RULE_NET_PORT,
            &raw const attr,
            LANDLOCK_NO_FLAGS,
        )
    };
    if ret < 0 {
        let err = io::Error::last_os_error();
        return Err(SandboxSetupError::Kernel {
            step: STEP_LANDLOCK_ADD_NET_PORT_RULE,
            detail: format!("tcp port {}: {err}", attr.port),
        });
    }
    Ok(())
}

fn kernel_error(step: &'static str, err: &io::Error) -> SandboxSetupError {
    SandboxSetupError::Kernel {
        step,
        detail: err.to_string(),
    }
}

/// Child-side restriction. Async-signal-safe: two raw syscalls, no allocation.
pub(super) fn restrict_self(ruleset: &OwnedFd) -> io::Result<()> {
    // SAFETY: `prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)` takes only integer arguments.
    let ret = unsafe {
        libc::prctl(
            libc::PR_SET_NO_NEW_PRIVS,
            PRCTL_ENABLE,
            PRCTL_UNUSED,
            PRCTL_UNUSED,
            PRCTL_UNUSED,
        )
    };
    if ret < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `ruleset` is an open Landlock ruleset descriptor inherited across `fork`.
    let ret = unsafe {
        libc::syscall(
            libc::SYS_landlock_restrict_self,
            ruleset.as_raw_fd(),
            LANDLOCK_NO_FLAGS,
        )
    };
    if ret < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::mem::align_of;

    use super::{
        ALL_HANDLED_NET_TCP, ContainmentWarning, HANDLED_NET_NONE, LANDLOCK_ABI_NET,
        LANDLOCK_ACCESS_NET_BIND_TCP, LANDLOCK_ACCESS_NET_CONNECT_TCP, LANDLOCK_RULE_NET_PORT,
        LandlockNetPortAttr, NetRulesetPlan, NetworkContainment, NonZeroU16, PreparedContainment,
        ProcessSandboxConfig, SandboxSetupError, plan_net_ruleset, probe_abi, size_of,
    };
    use crate::tools::shell_sandbox::SandboxPolicy;

    const ABI_V1: i64 = 1;
    const ABI_V3_NO_NET: i64 = 3;
    const ABI_V4_NET: i64 = 4;
    const ABI_V6_CURRENT: i64 = 6;
    const TEST_PROXY_PORT: u16 = 41_234;
    const EXPECTED_NET_PORT_ATTR_SIZE: usize = 16;
    const EXPECTED_NET_PORT_ATTR_ALIGN: usize = 8;
    const EXPECTED_RULE_NET_PORT: u32 = 2;

    #[test]
    fn test_net_port_attr_matches_linux_uapi_layout() {
        assert_eq!(
            size_of::<LandlockNetPortAttr>(),
            EXPECTED_NET_PORT_ATTR_SIZE
        );
        assert_eq!(
            align_of::<LandlockNetPortAttr>(),
            EXPECTED_NET_PORT_ATTR_ALIGN
        );
        assert_eq!(LANDLOCK_RULE_NET_PORT, EXPECTED_RULE_NET_PORT);
        assert_eq!(LANDLOCK_ACCESS_NET_BIND_TCP, 1 << 0);
        assert_eq!(LANDLOCK_ACCESS_NET_CONNECT_TCP, 1 << 1);
    }

    #[test]
    fn test_plan_net_ruleset_unrestricted_disables_tcp_filtering_across_abis() {
        for abi in [ABI_V1, ABI_V3_NO_NET, ABI_V4_NET, ABI_V6_CURRENT] {
            let plan = plan_net_ruleset(abi, NetworkContainment::Unrestricted);
            assert_eq!(
                plan,
                NetRulesetPlan {
                    handled_access_net: HANDLED_NET_NONE,
                    port_rule: None,
                    warning: None,
                }
            );
        }
    }

    #[test]
    fn test_plan_net_ruleset_deny_tcp_without_proxy_and_abi_fallback() {
        let fallback_plan = plan_net_ruleset(ABI_V3_NO_NET, NetworkContainment::DenyTcp);
        assert_eq!(
            fallback_plan,
            NetRulesetPlan {
                handled_access_net: HANDLED_NET_NONE,
                port_rule: None,
                warning: Some(ContainmentWarning::NetworkUnrestricted {
                    landlock_abi: ABI_V3_NO_NET,
                }),
            }
        );

        for abi in [ABI_V4_NET, ABI_V6_CURRENT] {
            let enforced_plan = plan_net_ruleset(abi, NetworkContainment::DenyTcp);
            assert_eq!(
                enforced_plan,
                NetRulesetPlan {
                    handled_access_net: ALL_HANDLED_NET_TCP,
                    port_rule: None,
                    warning: None,
                }
            );
        }
    }

    #[test]
    fn test_plan_net_ruleset_with_egress_proxy_port_and_abi_fallback() {
        let proxy_port = NonZeroU16::new(TEST_PROXY_PORT).expect("non-zero test proxy port");
        let network = NetworkContainment::DenyTcpExceptProxy { proxy_port };

        let fallback_plan = plan_net_ruleset(ABI_V3_NO_NET, network);
        assert_eq!(
            fallback_plan,
            NetRulesetPlan {
                handled_access_net: HANDLED_NET_NONE,
                port_rule: None,
                warning: Some(ContainmentWarning::NetworkUnrestricted {
                    landlock_abi: ABI_V3_NO_NET,
                }),
            }
        );

        for abi in [ABI_V4_NET, ABI_V6_CURRENT] {
            let plan = plan_net_ruleset(abi, network);
            assert_eq!(plan.handled_access_net, ALL_HANDLED_NET_TCP);
            assert_eq!(plan.warning, None);
            let port_attr = plan
                .port_rule
                .expect("ABI >= 4 with egress proxy must emit LANDLOCK_RULE_NET_PORT");
            assert_eq!(port_attr.port, u64::from(TEST_PROXY_PORT));
            assert_eq!(port_attr.allowed_access, LANDLOCK_ACCESS_NET_CONNECT_TCP);
            assert_eq!(
                port_attr.allowed_access & LANDLOCK_ACCESS_NET_BIND_TCP,
                0,
                "proxy port rule must grant TCP connect only, never TCP bind"
            );
            assert_eq!(
                port_attr.allowed_access & plan.handled_access_net,
                port_attr.allowed_access,
                "Landlock kernel requires rule allowed_access to be a subset of handled_access_net"
            );
        }
    }

    #[test]
    fn test_build_egress_proxy_port_ruleset_matches_host_landlock_abi() {
        let temp = tempfile::tempdir().expect("create tempdir for Landlock ruleset test");
        let ws = temp
            .path()
            .canonicalize()
            .expect("canonicalize tempdir workspace");
        let proxy_port = NonZeroU16::new(TEST_PROXY_PORT).expect("non-zero test proxy port");
        let config =
            ProcessSandboxConfig::from_workspace_root(&ws).with_egress_proxy_port(proxy_port);
        assert_eq!(config.egress_proxy_port(), Some(proxy_port));

        match probe_abi() {
            Ok(abi) if abi >= LANDLOCK_ABI_NET => {
                let prepared = config
                    .prepare(SandboxPolicy::FailClosed)
                    .expect("ABI >= 4 kernel must accept LANDLOCK_RULE_NET_PORT ruleset");
                match prepared {
                    PreparedContainment::Enforced { warning, .. } => assert_eq!(warning, None),
                    PreparedContainment::Unconfined { warning } => {
                        panic!("FailClosed must not return Unconfined: {warning:?}");
                    }
                }
            }
            Ok(abi) => {
                let prepared = config
                    .prepare(SandboxPolicy::FailClosed)
                    .expect("ABI < 4 kernel must degrade cleanly without kernel error");
                match prepared {
                    PreparedContainment::Enforced { warning, .. } => assert_eq!(
                        warning,
                        Some(ContainmentWarning::NetworkUnrestricted { landlock_abi: abi })
                    ),
                    PreparedContainment::Unconfined { warning } => {
                        panic!("FailClosed must not return Unconfined: {warning:?}");
                    }
                }
            }
            Err(SandboxSetupError::Unavailable(expected_reason)) => {
                match config.prepare(SandboxPolicy::FailClosed) {
                    Err(SandboxSetupError::Unavailable(got)) => {
                        assert_eq!(got, expected_reason);
                    }
                    other => panic!("expected Landlock Unavailable error, got {other:?}"),
                }
            }
            Err(unexpected) => panic!("unexpected probe_abi error: {unexpected:?}"),
        }
    }
}
