#![forbid(unsafe_code)]
//! Classification of embedded Python virtual filesystem calls into authorizing tool permissions.

use monty_types::MontyObject;
use serde::Serialize;

use crate::Permission;

#[derive(Serialize)]
struct VfsOpenCallArgs<'a> {
    path: &'a str,
    mode: &'a str,
}

#[derive(Serialize)]
struct VfsPathCallArgs<'a> {
    path: &'a str,
}

#[derive(Serialize)]
struct VfsPathOperationArgs<'a> {
    path: &'a str,
    operation: &'static str,
}

#[derive(Serialize)]
struct VfsSrcDstOperationArgs<'a> {
    src: &'a str,
    dst: &'a str,
    operation: &'static str,
}

#[derive(Serialize)]
struct VfsEmptyCallArgs {}

fn serialize_vfs_args<T: Serialize>(dto: &T) -> serde_json::Value {
    match serde_json::to_value(dto) {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!(?err, "failed serializing VFS classification args");
            serde_json::Value::Object(serde_json::Map::new())
        }
    }
}

/// Security classification and required permission for an embedded Python VFS operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonVfsCallClassification {
    /// Authorizing tool name (`file_write`, `file_read`, `edit_file`).
    pub target_tool: crate::types::ToolName,
    /// Required permission under current taint state.
    pub permission: Permission,
    /// User-facing call arguments for the approval prompt.
    pub call_args_json: serde_json::Value,
    /// User-facing trace name (`vfs.open`, `vfs.replace_file_content`, `vfs.os.remove`).
    pub trace_name: String,
}

fn extract_str(obj: &MontyObject) -> Option<String> {
    crate::tools::python_vfs::extract_monty_str(obj)
}

/// Classifies a Python special function call into an authorizing tool and permission requirement.
#[must_use]
pub fn classify_python_vfs_call(
    function_name: &str,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
    network_tainted: bool,
) -> Option<PythonVfsCallClassification> {
    match function_name {
        "open" | "__virtual_open" => {
            let mut raw_path = args.first().and_then(extract_str);
            let mut raw_mode = args
                .get(1)
                .and_then(extract_str)
                .unwrap_or_else(|| "r".to_owned());
            for (k, v) in kwargs {
                if let Some(key) = k.as_ref().as_str() {
                    match key {
                        "file" | "path" => raw_path = extract_str(v).or(raw_path),
                        "mode" => {
                            if let Some(m) = extract_str(v) {
                                raw_mode = m;
                            }
                        }
                        _ => {}
                    }
                }
            }
            let path_str = raw_path?;
            let is_write = raw_mode.contains('w')
                || raw_mode.contains('a')
                || raw_mode.contains('x')
                || raw_mode.contains('+');
            let (permission, target_tool) = if is_write {
                (
                    if network_tainted {
                        Permission::Dangerous
                    } else {
                        Permission::WriteLocal
                    },
                    crate::types::ToolName::new("file_write"),
                )
            } else {
                (
                    Permission::ReadLocal,
                    crate::types::ToolName::new("file_read"),
                )
            };
            Some(PythonVfsCallClassification {
                target_tool,
                permission,
                call_args_json: serialize_vfs_args(&VfsOpenCallArgs {
                    path: &path_str,
                    mode: &raw_mode,
                }),
                trace_name: "vfs.open".to_owned(),
            })
        }
        "replace_file_content" => {
            let path_str = args.first().and_then(extract_str).or_else(|| {
                kwargs.iter().find_map(|(k, v)| {
                    if matches!(k.as_ref().as_str(), Some("path" | "file")) {
                        extract_str(v)
                    } else {
                        None
                    }
                })
            })?;
            let permission = if network_tainted {
                Permission::Dangerous
            } else {
                Permission::WriteLocal
            };
            Some(PythonVfsCallClassification {
                target_tool: crate::types::ToolName::new("edit_file"),
                permission,
                call_args_json: serialize_vfs_args(&VfsPathCallArgs { path: &path_str }),
                trace_name: "vfs.replace_file_content".to_owned(),
            })
        }
        "__os_remove" => {
            let path_str = args.first().and_then(extract_str).or_else(|| {
                kwargs.iter().find_map(|(k, v)| {
                    if k.as_ref().as_str() == Some("path") {
                        extract_str(v)
                    } else {
                        None
                    }
                })
            })?;
            let permission = if network_tainted {
                Permission::Dangerous
            } else {
                Permission::WriteLocal
            };
            Some(PythonVfsCallClassification {
                target_tool: crate::types::ToolName::new("file_write"),
                permission,
                call_args_json: serialize_vfs_args(&VfsPathOperationArgs {
                    path: &path_str,
                    operation: "remove",
                }),
                trace_name: "vfs.os.remove".to_owned(),
            })
        }
        "__os_mkdir" => {
            let path_str = args.first().and_then(extract_str).or_else(|| {
                kwargs.iter().find_map(|(k, v)| {
                    if k.as_ref().as_str() == Some("path") {
                        extract_str(v)
                    } else {
                        None
                    }
                })
            })?;
            let permission = if network_tainted {
                Permission::Dangerous
            } else {
                Permission::WriteLocal
            };
            Some(PythonVfsCallClassification {
                target_tool: crate::types::ToolName::new("file_write"),
                permission,
                call_args_json: serialize_vfs_args(&VfsPathOperationArgs {
                    path: &path_str,
                    operation: "mkdir",
                }),
                trace_name: "vfs.os.mkdir".to_owned(),
            })
        }
        "__os_rename" => {
            let src_str = args.first().and_then(extract_str)?;
            let dst_str = args.get(1).and_then(extract_str)?;
            let permission = if network_tainted {
                Permission::Dangerous
            } else {
                Permission::WriteLocal
            };
            Some(PythonVfsCallClassification {
                target_tool: crate::types::ToolName::new("file_write"),
                permission,
                call_args_json: serialize_vfs_args(&VfsSrcDstOperationArgs {
                    src: &src_str,
                    dst: &dst_str,
                    operation: "rename",
                }),
                trace_name: "vfs.os.rename".to_owned(),
            })
        }
        "__shutil_copy" => {
            let src_str = args.first().and_then(extract_str)?;
            let dst_str = args.get(1).and_then(extract_str)?;
            let permission = if network_tainted {
                Permission::Dangerous
            } else {
                Permission::WriteLocal
            };
            Some(PythonVfsCallClassification {
                target_tool: crate::types::ToolName::new("file_write"),
                permission,
                call_args_json: serialize_vfs_args(&VfsSrcDstOperationArgs {
                    src: &src_str,
                    dst: &dst_str,
                    operation: "copy",
                }),
                trace_name: "vfs.shutil.copy".to_owned(),
            })
        }
        "__shutil_rmtree" => {
            let path_str = args.first().and_then(extract_str)?;
            Some(PythonVfsCallClassification {
                target_tool: crate::types::ToolName::new("file_write"),
                permission: Permission::Dangerous,
                call_args_json: serialize_vfs_args(&VfsPathOperationArgs {
                    path: &path_str,
                    operation: "rmtree",
                }),
                trace_name: "vfs.shutil.rmtree".to_owned(),
            })
        }
        "__os_path_exists" | "__os_path_isfile" | "__os_path_isdir" | "__os_path_getsize"
        | "__os_listdir" | "__os_walk" | "__os_getcwd" | "__os_chdir" => {
            let clean_name = function_name.trim_start_matches("__os_");
            Some(PythonVfsCallClassification {
                target_tool: crate::types::ToolName::new("file_read"),
                permission: Permission::ReadLocal,
                call_args_json: serialize_vfs_args(&VfsEmptyCallArgs {}),
                trace_name: format!("vfs.os.{clean_name}"),
            })
        }
        "__glob_glob" => Some(PythonVfsCallClassification {
            target_tool: crate::types::ToolName::new("file_read"),
            permission: Permission::ReadLocal,
            call_args_json: serialize_vfs_args(&VfsEmptyCallArgs {}),
            trace_name: "vfs.glob.glob".to_owned(),
        }),
        _ => None,
    }
}

/// Classifies a direct Python OS syscall into an authorizing tool and permission requirement.
#[must_use]
pub fn classify_python_os_call(
    os_call: &monty_types::OsFunctionCall,
    network_tainted: bool,
) -> PythonVfsCallClassification {
    match os_call {
        monty_types::OsFunctionCall::ReadText(path) => PythonVfsCallClassification {
            target_tool: crate::types::ToolName::new("file_read"),
            permission: Permission::ReadLocal,
            call_args_json: serialize_vfs_args(&VfsPathCallArgs {
                path: path.as_str(),
            }),
            trace_name: "vfs.os.read_text".to_owned(),
        },
        monty_types::OsFunctionCall::ReadBytes(path) => PythonVfsCallClassification {
            target_tool: crate::types::ToolName::new("file_read"),
            permission: Permission::ReadLocal,
            call_args_json: serialize_vfs_args(&VfsPathCallArgs {
                path: path.as_str(),
            }),
            trace_name: "vfs.os.read_bytes".to_owned(),
        },
        monty_types::OsFunctionCall::WriteText(a) => PythonVfsCallClassification {
            target_tool: crate::types::ToolName::new("file_write"),
            permission: if network_tainted {
                Permission::Dangerous
            } else {
                Permission::WriteLocal
            },
            call_args_json: serialize_vfs_args(&VfsPathCallArgs {
                path: a.path.as_str(),
            }),
            trace_name: "vfs.os.write_text".to_owned(),
        },
        monty_types::OsFunctionCall::WriteBytes(a) => PythonVfsCallClassification {
            target_tool: crate::types::ToolName::new("file_write"),
            permission: if network_tainted {
                Permission::Dangerous
            } else {
                Permission::WriteLocal
            },
            call_args_json: serialize_vfs_args(&VfsPathCallArgs {
                path: a.path.as_str(),
            }),
            trace_name: "vfs.os.write_bytes".to_owned(),
        },
        monty_types::OsFunctionCall::AppendText(a) => PythonVfsCallClassification {
            target_tool: crate::types::ToolName::new("file_write"),
            permission: if network_tainted {
                Permission::Dangerous
            } else {
                Permission::WriteLocal
            },
            call_args_json: serialize_vfs_args(&VfsPathCallArgs {
                path: a.path.as_str(),
            }),
            trace_name: "vfs.os.append_text".to_owned(),
        },
        monty_types::OsFunctionCall::AppendBytes(a) => PythonVfsCallClassification {
            target_tool: crate::types::ToolName::new("file_write"),
            permission: if network_tainted {
                Permission::Dangerous
            } else {
                Permission::WriteLocal
            },
            call_args_json: serialize_vfs_args(&VfsPathCallArgs {
                path: a.path.as_str(),
            }),
            trace_name: "vfs.os.append_bytes".to_owned(),
        },
        _ => PythonVfsCallClassification {
            target_tool: crate::types::ToolName::new("file_read"),
            permission: Permission::ReadLocal,
            call_args_json: serialize_vfs_args(&VfsEmptyCallArgs {}),
            trace_name: "vfs.os.other".to_owned(),
        },
    }
}
