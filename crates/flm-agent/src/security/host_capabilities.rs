#![forbid(unsafe_code)]
//! Target platform capabilities and capability sets for platform tool gating (`L73.A.2`).

use serde::{Deserialize, Serialize};

use crate::profile::{FsAvailability, NetworkAvailability, ShellAvailability, WebViewAvailability};

/// Target platform family across the 6 supported operating systems (`L73.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TargetFamily {
    /// Linux, macOS, and Windows desktop host environments.
    #[default]
    NativeDesktop,
    /// Android operating system.
    Android,
    /// iOS mobile operating system.
    Ios,
    /// WebAssembly browser sandbox.
    WebWasm,
}

/// Bitmask of target operating systems on which a tool is supported (`L73.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TargetPlatformMask(pub u8);

impl TargetPlatformMask {
    /// Android operating system (`1 << 0`).
    pub const ANDROID: Self = Self(1 << 0);
    /// iOS operating system (`1 << 1`).
    pub const IOS: Self = Self(1 << 1);
    /// macOS desktop operating system (`1 << 2`).
    pub const MACOS: Self = Self(1 << 2);
    /// Linux desktop/server operating system (`1 << 3`).
    pub const LINUX: Self = Self(1 << 3);
    /// Windows desktop operating system (`1 << 4`).
    pub const WINDOWS: Self = Self(1 << 4);
    /// WebAssembly browser sandbox (`1 << 5`).
    pub const WASM: Self = Self(1 << 5);
    /// Apple ecosystem (`IOS | MACOS`).
    pub const APPLE: Self = Self(Self::IOS.0 | Self::MACOS.0);
    /// Desktop operating systems (`MACOS | LINUX | WINDOWS`).
    pub const DESKTOP: Self = Self(Self::MACOS.0 | Self::LINUX.0 | Self::WINDOWS.0);
    /// All native operating systems (`ANDROID | IOS | DESKTOP`).
    pub const ALL_NATIVE: Self = Self(Self::ANDROID.0 | Self::IOS.0 | Self::DESKTOP.0);
    /// All supported targets (`ALL_NATIVE | WASM`).
    pub const ANY: Self = Self(Self::ALL_NATIVE.0 | Self::WASM.0);

    /// Returns `true` if `self` shares at least one common target platform bit with `other`.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Returns `true` if every platform bit set in `self` is also set in `other`.
    #[must_use]
    pub const fn is_subset_of(self, other: Self) -> bool {
        (self.0 & !other.0) == 0
    }

    /// Returns the bitwise union (`self | other`).
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the bitwise intersection (`self & other`).
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

impl Default for TargetPlatformMask {
    fn default() -> Self {
        Self::ANY
    }
}

/// Set of required hardware/host capabilities gating tool availability (`L73.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CapabilitySet {
    /// Requires native subprocess spawning (`Command::new` / process fork).
    pub needs_native_subprocess: bool,
    /// Requires `BoxVfs` virtual filesystem support.
    pub needs_box_vfs: bool,
    /// Requires local/virtual filesystem write capability (`L79.A.2`).
    pub needs_fs_write: bool,
    /// Requires `HostDeviceBridge` hardware/telemetry access.
    pub needs_host_device_bridge: bool,
    /// Requires OS desktop or mobile push notifications.
    pub needs_os_notifications: bool,
    /// Requires background thread scheduling runtime.
    pub needs_background_scheduler: bool,
    /// Bitmask of target operating systems on which this tool is visible and callable.
    #[serde(default)]
    pub allowed_platforms: TargetPlatformMask,
}

impl Default for CapabilitySet {
    fn default() -> Self {
        Self::empty()
    }
}

impl CapabilitySet {
    /// Zero-capability constant (`CapabilitySet::EMPTY`) used by `/btw`, `/plan`, and `consult_advisor` (`L78.A.2`, `L78.B.1`).
    pub const EMPTY: Self = Self::empty();

    /// Creates an empty [`CapabilitySet`] (compatible with all host platforms).
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            needs_native_subprocess: false,
            needs_box_vfs: false,
            needs_fs_write: false,
            needs_host_device_bridge: false,
            needs_os_notifications: false,
            needs_background_scheduler: false,
            allowed_platforms: TargetPlatformMask::ANY,
        }
    }

    /// Creates a [`CapabilitySet`] with all capabilities enabled across all platforms.
    #[must_use]
    pub const fn full() -> Self {
        Self {
            needs_native_subprocess: true,
            needs_box_vfs: true,
            needs_fs_write: true,
            needs_host_device_bridge: true,
            needs_os_notifications: true,
            needs_background_scheduler: true,
            allowed_platforms: TargetPlatformMask::ANY,
        }
    }

    /// Restricts this [`CapabilitySet`] to the specified [`TargetPlatformMask`].
    #[must_use]
    pub const fn with_allowed_platforms(mut self, allowed_platforms: TargetPlatformMask) -> Self {
        self.allowed_platforms = allowed_platforms;
        self
    }

    /// Capability constant for Android-only `HostDeviceBridge` tools (`android_intent`, `android_broadcast_subscribe`).
    #[must_use]
    pub const fn android_only() -> Self {
        Self::host_device_bridge().with_allowed_platforms(TargetPlatformMask::ANDROID)
    }

    /// Capability constant for iOS-only `HostDeviceBridge` tools (`ios_live_activity`).
    #[must_use]
    pub const fn ios_only() -> Self {
        Self::host_device_bridge().with_allowed_platforms(TargetPlatformMask::IOS)
    }

    /// Capability constant for Apple (`iOS | macOS`) `HostDeviceBridge` tools (`ios_shortcut`).
    #[must_use]
    pub const fn ios_or_macos() -> Self {
        Self::host_device_bridge().with_allowed_platforms(TargetPlatformMask::APPLE)
    }

    /// Capability constant for Desktop (`Linux | macOS | Windows`) `HostDeviceBridge` tools (`desktop_ipc`).
    #[must_use]
    pub const fn desktop_only() -> Self {
        Self::host_device_bridge().with_allowed_platforms(TargetPlatformMask::DESKTOP)
    }

    /// Returns `true` when all capability flags are disabled (`CapabilitySet::EMPTY`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        !self.needs_native_subprocess
            && !self.needs_box_vfs
            && !self.needs_fs_write
            && !self.needs_host_device_bridge
            && !self.needs_os_notifications
            && !self.needs_background_scheduler
    }

    /// Returns `true` if every capability enabled in `self` is also enabled in `other`.
    #[must_use]
    pub const fn is_subset_of(&self, other: &Self) -> bool {
        (!self.needs_native_subprocess || other.needs_native_subprocess)
            && (!self.needs_box_vfs || other.needs_box_vfs)
            && (!self.needs_fs_write || other.needs_fs_write)
            && (!self.needs_host_device_bridge || other.needs_host_device_bridge)
            && (!self.needs_os_notifications || other.needs_os_notifications)
            && (!self.needs_background_scheduler || other.needs_background_scheduler)
            && self.allowed_platforms.is_subset_of(other.allowed_platforms)
    }

    /// Capability constant for native shell/process execution (`L79.A.2`).
    pub const SHELL_EXEC: Self = Self::native_subprocess();

    /// Capability constant for local/virtual filesystem writes (`L79.A.2`).
    pub const FS_WRITE: Self = Self {
        needs_native_subprocess: false,
        needs_box_vfs: true,
        needs_fs_write: true,
        needs_host_device_bridge: false,
        needs_os_notifications: false,
        needs_background_scheduler: false,
        allowed_platforms: TargetPlatformMask::ANY,
    };

    /// Capability constant for local/virtual filesystem reads (`L79.A.2`).
    pub const FS_READ: Self = Self {
        needs_native_subprocess: false,
        needs_box_vfs: true,
        needs_fs_write: false,
        needs_host_device_bridge: false,
        needs_os_notifications: false,
        needs_background_scheduler: false,
        allowed_platforms: TargetPlatformMask::ANY,
    };

    /// Capability constant for outbound HTTP/network access (`L79.A.2`).
    pub const NET_HTTP: Self = Self {
        needs_native_subprocess: false,
        needs_box_vfs: false,
        needs_fs_write: false,
        needs_host_device_bridge: false,
        needs_os_notifications: true,
        needs_background_scheduler: false,
        allowed_platforms: TargetPlatformMask::ANY,
    };

    /// Capability constant for background subagent spawning (`L79.A.2`).
    pub const SUBAGENT_SPAWN: Self = Self::background_scheduler();

    /// Returns `true` if `self` includes every capability flag in `other`.
    #[must_use]
    pub const fn contains(&self, other: Self) -> bool {
        other.is_subset_of(self)
    }

    /// Returns the union (`self ∪ other`) of two capability sets.
    #[must_use]
    pub const fn union(&self, other: Self) -> Self {
        Self {
            needs_native_subprocess: self.needs_native_subprocess || other.needs_native_subprocess,
            needs_box_vfs: self.needs_box_vfs || other.needs_box_vfs,
            needs_fs_write: self.needs_fs_write || other.needs_fs_write,
            needs_host_device_bridge: self.needs_host_device_bridge
                || other.needs_host_device_bridge,
            needs_os_notifications: self.needs_os_notifications || other.needs_os_notifications,
            needs_background_scheduler: self.needs_background_scheduler
                || other.needs_background_scheduler,
            allowed_platforms: self.allowed_platforms.union(other.allowed_platforms),
        }
    }

    /// Returns the intersection (`self ∩ other`) of two capability sets.
    #[must_use]
    pub const fn intersection(&self, other: Self) -> Self {
        Self {
            needs_native_subprocess: self.needs_native_subprocess && other.needs_native_subprocess,
            needs_box_vfs: self.needs_box_vfs && other.needs_box_vfs,
            needs_fs_write: self.needs_fs_write && other.needs_fs_write,
            needs_host_device_bridge: self.needs_host_device_bridge
                && other.needs_host_device_bridge,
            needs_os_notifications: self.needs_os_notifications && other.needs_os_notifications,
            needs_background_scheduler: self.needs_background_scheduler
                && other.needs_background_scheduler,
            allowed_platforms: self.allowed_platforms.intersection(other.allowed_platforms),
        }
    }

    /// Requires native process spawning capabilities.
    #[must_use]
    pub const fn native_subprocess() -> Self {
        Self {
            needs_native_subprocess: true,
            needs_box_vfs: false,
            needs_fs_write: false,
            needs_host_device_bridge: false,
            needs_os_notifications: false,
            needs_background_scheduler: false,
            allowed_platforms: TargetPlatformMask::ANY,
        }
    }

    /// Requires host device bridge capabilities.
    #[must_use]
    pub const fn host_device_bridge() -> Self {
        Self {
            needs_native_subprocess: false,
            needs_box_vfs: false,
            needs_fs_write: false,
            needs_host_device_bridge: true,
            needs_os_notifications: false,
            needs_background_scheduler: false,
            allowed_platforms: TargetPlatformMask::ANY,
        }
    }

    /// Requires background scheduler capabilities.
    #[must_use]
    pub const fn background_scheduler() -> Self {
        Self {
            needs_native_subprocess: false,
            needs_box_vfs: false,
            needs_fs_write: false,
            needs_host_device_bridge: false,
            needs_os_notifications: false,
            needs_background_scheduler: true,
            allowed_platforms: TargetPlatformMask::ANY,
        }
    }

    /// Returns `true` if all required capabilities and target platform masks are satisfied by `host`.
    #[must_use]
    pub const fn is_supported_by(&self, host: &HostCapabilities) -> bool {
        if !self.allowed_platforms.intersects(host.platform_mask()) {
            return false;
        }
        if self.needs_native_subprocess && !host.has_native_subprocess {
            return false;
        }
        if self.needs_box_vfs && !host.has_box_vfs {
            return false;
        }
        if self.needs_fs_write && !host.has_box_vfs {
            return false;
        }
        if self.needs_host_device_bridge && !host.has_host_device_bridge {
            return false;
        }
        if self.needs_os_notifications && !host.has_os_notifications {
            return false;
        }
        if self.needs_background_scheduler && !host.has_background_scheduler {
            return false;
        }
        true
    }
}

/// Hardware, runtime, and operating system capabilities descriptor (`L73.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostCapabilities {
    /// Target operating system family.
    pub target_family: TargetFamily,
    /// Native subprocess spawning availability.
    pub has_native_subprocess: bool,
    /// `BoxVfs` virtual filesystem availability.
    pub has_box_vfs: bool,
    /// Hardware/device telemetry bridge availability.
    pub has_host_device_bridge: bool,
    /// OS notification service availability.
    pub has_os_notifications: bool,
    /// Background scheduler availability.
    pub has_background_scheduler: bool,
    /// Shell process execution availability.
    pub shell: ShellAvailability,
    /// Filesystem access boundaries.
    pub host_filesystem: FsAvailability,
    /// Outbound network availability.
    pub network: NetworkAvailability,
    /// Embedded webview availability.
    pub webview: WebViewAvailability,
    /// Optional OS-specific platform bitmask narrowing [`TargetFamily::NativeDesktop`]
    /// (e.g. Linux or Windows excludes Apple-only `ios_shortcut` when detected via `current()`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_platform_override: Option<TargetPlatformMask>,
}

impl Default for HostCapabilities {
    fn default() -> Self {
        Self::desktop()
    }
}

impl HostCapabilities {
    /// Returns the [`TargetPlatformMask`] corresponding to this host's `target_family`
    /// (or its OS-specific override when set by [`Self::current`]).
    #[must_use]
    pub const fn platform_mask(&self) -> TargetPlatformMask {
        if let Some(mask) = self.target_platform_override {
            return mask;
        }
        match self.target_family {
            TargetFamily::NativeDesktop => TargetPlatformMask::DESKTOP,
            TargetFamily::Android => TargetPlatformMask::ANDROID,
            TargetFamily::Ios => TargetPlatformMask::IOS,
            TargetFamily::WebWasm => TargetPlatformMask::WASM,
        }
    }

    /// Standard unconfined desktop platform capabilities (`NativeDesktop`).
    #[must_use]
    pub const fn desktop() -> Self {
        Self {
            target_family: TargetFamily::NativeDesktop,
            has_native_subprocess: true,
            has_box_vfs: true,
            has_host_device_bridge: true,
            has_os_notifications: true,
            has_background_scheduler: true,
            shell: ShellAvailability::Available,
            host_filesystem: FsAvailability::FullPaths,
            network: NetworkAvailability::Available,
            webview: WebViewAvailability::Available,
            target_platform_override: None,
        }
    }

    /// Alias for [`Self::desktop`].
    #[must_use]
    pub const fn native_desktop() -> Self {
        Self::desktop()
    }

    /// Detect the active host platform capabilities (`Self::current()`).
    #[must_use]
    pub const fn detect() -> Self {
        Self::current()
    }

    /// Standard sandboxed Android mobile platform capabilities.
    #[must_use]
    pub const fn android() -> Self {
        Self {
            target_family: TargetFamily::Android,
            has_native_subprocess: false,
            has_box_vfs: true,
            has_host_device_bridge: true,
            has_os_notifications: true,
            has_background_scheduler: true,
            shell: ShellAvailability::UnavailableSandboxedOs,
            host_filesystem: FsAvailability::AppScopedOnly,
            network: NetworkAvailability::Available,
            webview: WebViewAvailability::Available,
            target_platform_override: None,
        }
    }

    /// Android mobile platform capabilities with Termux `$PREFIX` / `RUN_COMMAND` bridge enabled (`[shell].termux_bridge_enabled = true`).
    #[must_use]
    pub const fn android_with_termux_bridge() -> Self {
        Self {
            target_family: TargetFamily::Android,
            has_native_subprocess: true,
            has_box_vfs: true,
            has_host_device_bridge: true,
            has_os_notifications: true,
            has_background_scheduler: true,
            shell: ShellAvailability::Available,
            host_filesystem: FsAvailability::AppScopedOnly,
            network: NetworkAvailability::Available,
            webview: WebViewAvailability::Available,
            target_platform_override: None,
        }
    }

    /// Standard sandboxed iOS mobile platform capabilities.
    #[must_use]
    pub const fn ios() -> Self {
        Self {
            target_family: TargetFamily::Ios,
            has_native_subprocess: false,
            has_box_vfs: true,
            has_host_device_bridge: true,
            has_os_notifications: true,
            has_background_scheduler: true,
            shell: ShellAvailability::UnavailableSandboxedOs,
            host_filesystem: FsAvailability::AppScopedOnly,
            network: NetworkAvailability::Available,
            webview: WebViewAvailability::Available,
            target_platform_override: None,
        }
    }

    /// WebAssembly in-browser sandbox capabilities (`WebWasm`).
    #[must_use]
    pub const fn web_wasm() -> Self {
        Self {
            target_family: TargetFamily::WebWasm,
            has_native_subprocess: false,
            has_box_vfs: true,
            has_host_device_bridge: false,
            has_os_notifications: false,
            has_background_scheduler: false,
            shell: ShellAvailability::UnavailableSandboxedOs,
            host_filesystem: FsAvailability::AppScopedOnly,
            network: NetworkAvailability::Available,
            webview: WebViewAvailability::HeadlessOrUnavailable,
            target_platform_override: None,
        }
    }

    /// Standard mobile profile (Android / iOS).
    #[must_use]
    pub const fn mobile() -> Self {
        Self::android()
    }

    /// Headless server or strict sandbox platform capabilities.
    #[must_use]
    pub const fn sandboxed() -> Self {
        Self {
            target_family: TargetFamily::NativeDesktop,
            has_native_subprocess: false,
            has_box_vfs: true,
            has_host_device_bridge: false,
            has_os_notifications: false,
            has_background_scheduler: false,
            shell: ShellAvailability::UnavailableSandboxedOs,
            host_filesystem: FsAvailability::AppScopedOnly,
            network: NetworkAvailability::OfflineOnly,
            webview: WebViewAvailability::HeadlessOrUnavailable,
            target_platform_override: None,
        }
    }

    /// Detects standard host capabilities based on compile-time target platform.
    #[must_use]
    pub const fn current() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            Self::web_wasm()
        }
        #[cfg(all(not(target_arch = "wasm32"), target_os = "android"))]
        {
            Self::android()
        }
        #[cfg(all(not(target_arch = "wasm32"), target_os = "ios"))]
        {
            Self::ios()
        }
        #[cfg(all(not(target_arch = "wasm32"), target_os = "macos"))]
        {
            let mut caps = Self::desktop();
            caps.target_platform_override = Some(TargetPlatformMask::MACOS);
            caps
        }
        #[cfg(all(not(target_arch = "wasm32"), target_os = "linux"))]
        {
            let mut caps = Self::desktop();
            caps.target_platform_override = Some(TargetPlatformMask::LINUX);
            caps
        }
        #[cfg(all(not(target_arch = "wasm32"), target_os = "windows"))]
        {
            let mut caps = Self::desktop();
            caps.target_platform_override = Some(TargetPlatformMask::WINDOWS);
            caps
        }
        #[cfg(all(
            not(target_arch = "wasm32"),
            not(any(
                target_os = "android",
                target_os = "ios",
                target_os = "macos",
                target_os = "linux",
                target_os = "windows"
            ))
        ))]
        {
            Self::desktop()
        }
    }

    /// Returns the [`HostCapabilities`] for the current target platform (`L92.E.1`).
    #[must_use]
    pub const fn for_current_platform() -> Self {
        Self::current()
    }
}
