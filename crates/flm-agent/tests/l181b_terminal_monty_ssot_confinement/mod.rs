//! `L186.B` regression tests for `MontyBoxCommandHandler` and `MontyReplEngine`
//! stdlib host-call & standalone `tools.*` `CommandSafetyPolicy` confinement.

use std::{path::Path, sync::Arc};

use flm_agent::terminal::{FlmBoxEngine, MontyReplEngine, TerminalEngine};
use flm_box::{AllowedWorkspaceRoots, BoxVfs, CommandSafetyPolicy, InMemoryBoxVfs};

#[test]
fn test_box_python_stdlib_enforces_safety_policy_confinement() {
    let vfs = InMemoryBoxVfs::new("/workspace");
    vfs.mkdir_p("/workspace/allowed/sub_del")
        .expect("mkdir allowed/sub_del");
    vfs.write_file("/workspace/allowed/ok.txt", b"allowed_bytes")
        .expect("write ok.txt");
    vfs.write_file("/workspace/allowed/sub_del/item.txt", b"temp")
        .expect("write item.txt");

    vfs.mkdir_p("/workspace/secret_zone/protected_dir")
        .expect("mkdir secret_zone/protected_dir");
    vfs.write_file("/workspace/secret_zone/secret.txt", b"top_secret")
        .expect("write secret.txt");
    vfs.write_file("/workspace/secret_zone/protected_dir/keep.txt", b"keep")
        .expect("write keep.txt");

    let policy = CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec![
        "/workspace/allowed".to_owned(),
    ]));
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut repl = MontyReplEngine::open_with_vfs(
        vfs.clone(),
        Path::new("/workspace/allowed"),
        Some(policy),
        None,
        cancel,
    )
    .expect("open confined MontyReplEngine");

    // 1. Allowed stdlib operations inside `/workspace/allowed` succeed.
    let ok_cell = repl
        .exec(concat!(
            "import os, shutil\n",
            "sz = os.path.getsize('ok.txt')\n",
            "shutil.copy('ok.txt', 'copied_ok.txt')\n",
            "os.rename('copied_ok.txt', 'renamed_ok.txt')\n",
            "shutil.rmtree('sub_del')\n",
            "walked = [r for (r, _d, _f) in os.walk('.')]\n",
            "(sz, os.path.exists('renamed_ok.txt'), os.path.exists('sub_del'), walked)",
        ))
        .expect("allowed stdlib ops");
    assert_eq!(
        ok_cell.exit_code,
        Some(0),
        "stderr={}",
        ok_cell.stderr_lossy()
    );
    assert_eq!(
        ok_cell.stdout_lossy().trim(),
        "Out[1]: (13, True, False, ['.'])"
    );

    // 2. Disallowed sibling `/workspace/secret_zone` and host/tilde paths MUST be rejected with PermissionError
    //    across stdlib AND standalone keyword-argument `tools.*` VFS calls.
    for blocked_snippet in [
        "import os\nos.path.getsize('../secret_zone/secret.txt')",
        "import os\nos.path.getsize('~/secret.txt')",
        "import os\nos.rename('../secret_zone/secret.txt', 'stolen.txt')",
        "import os\nos.rename('ok.txt', '../secret_zone/planted.txt')",
        "import shutil\nshutil.copy('../secret_zone/secret.txt', 'copied_secret.txt')",
        "import shutil\nshutil.copy('ok.txt', '../secret_zone/planted_copy.txt')",
        "import shutil\nshutil.rmtree('../secret_zone/protected_dir')",
        "import os\nlist(os.walk('../secret_zone'))",
        "import glob\nglob.glob('../secret_zone/*')",
        "import glob\nglob.glob('~/secret/*')",
        "tools.read_file(path='../secret_zone/secret.txt')",
        "tools.write_file(path='../secret_zone/planted.txt', content='x')",
        "tools.edit_file(path='../secret_zone/secret.txt', old_string='top_secret', new_string='x')",
        "tools.list_dir(path='../secret_zone')",
        "tools.fs_stat(path='../secret_zone/secret.txt')",
        "tools.fs_delete(path='../secret_zone/secret.txt')",
        "tools.fs_copy(src='../secret_zone/secret.txt', dst='leaked.txt')",
        "tools.fs_copy(src='ok.txt', dst='../secret_zone/planted_copy.txt')",
        "tools.fs_move(src='../secret_zone/secret.txt', dst='leaked.txt')",
        "tools.fs_move(src='ok.txt', dst='../secret_zone/planted_move.txt')",
        "tools.find_files(pattern='*', path='../secret_zone')",
        "tools.grep(query='top_secret', path='../secret_zone')",
    ] {
        let denied = repl.exec(blocked_snippet).expect("exec blocked snippet");
        assert_ne!(
            denied.exit_code,
            Some(0),
            "snippet `{blocked_snippet}` must fail confinement check, stdout={}",
            denied.stdout_lossy()
        );
        assert!(
            denied.stderr_lossy().contains("PermissionError"),
            "expected PermissionError for `{blocked_snippet}`, got stderr={}",
            denied.stderr_lossy()
        );
    }

    // Confirm zero data exfiltration, mutation, or deletion occurred in `/workspace/secret_zone`.
    assert_eq!(
        vfs.read_to_string("/workspace/secret_zone/secret.txt")
            .expect("secret.txt intact"),
        "top_secret"
    );
    assert!(vfs.exists("/workspace/secret_zone/protected_dir/keep.txt"));
    for forbidden in [
        "/workspace/allowed/stolen.txt",
        "/workspace/allowed/copied_secret.txt",
        "/workspace/allowed/leaked.txt",
        "/workspace/secret_zone/planted.txt",
        "/workspace/secret_zone/planted_copy.txt",
        "/workspace/secret_zone/planted_move.txt",
    ] {
        assert!(!vfs.exists(forbidden), "{forbidden} must not exist");
    }
}

#[test]
fn test_monty_box_future_import_and_stdlib_host_confinement() {
    let vfs = InMemoryBoxVfs::new("/");
    vfs.mkdir_p("/workspace/sub").expect("mkdir sub");
    vfs.mkdir_p("/outside/dir").expect("mkdir outside");
    vfs.write_file("/outside/secret.txt", b"top-secret")
        .expect("seed outside secret");
    vfs.write_file("/workspace/inside.txt", b"safe")
        .expect("seed inside file");
    vfs.write_file(
        "/workspace/helper_mod.py",
        b"\"\"\"doc\"\"\"\nfrom __future__ import annotations\ndef greet(name: str) -> str:\n    return 'hi:' + name\n",
    )
    .expect("seed helper_mod.py");

    // 1. `flm-box` shell `python3` preserves leading docstring + `from __future__ import annotations`
    //    even with injected `sys.argv`/`sys.stdin`, `import os`, and local module import.
    let mut box_engine = FlmBoxEngine::with_shared_vfs(vfs.clone());
    box_engine
        .try_set_cwd(Path::new("/workspace"))
        .expect("set box cwd to /workspace");
    let script = concat!(
        "\"\"\"script doc\"\"\"\n",
        "from __future__ import annotations\n",
        "import os\n",
        "import helper_mod\n",
        "os.chdir('sub')\n",
        "print(helper_mod.greet(os.getcwd()))\n",
    );
    vfs.write_file("/workspace/run_future.py", script.as_bytes())
        .expect("write run_future.py");
    let run_out = box_engine
        .exec("python3 run_future.py")
        .expect("python3 run_future.py");
    assert_eq!(
        run_out.exit_code,
        Some(0),
        "stderr={}",
        run_out.stderr_lossy()
    );
    assert_eq!(run_out.stdout_lossy().trim(), "hi:/workspace/sub");

    // 2. `MontyReplEngine` confines `os.path.getsize`, `os.rename`, `shutil.copy`, `shutil.rmtree`,
    //    `os.walk`, `glob.glob`, and standalone `file_read`/`file_write` against `/outside`.
    let policy =
        CommandSafetyPolicy::new(AllowedWorkspaceRoots::new(vec!["/workspace".to_owned()]));
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut repl = MontyReplEngine::open_with_vfs(
        vfs.clone(),
        Path::new("/workspace"),
        Some(policy),
        None,
        cancel,
    )
    .expect("open MontyReplEngine confined to /workspace");
    for escape_expr in [
        "import os\nos.path.getsize('/outside/secret.txt')",
        "import os\nos.path.getsize('../outside/secret.txt')",
        "import os\nos.rename('/outside/secret.txt', 'stolen.txt')",
        "import os\nos.rename('inside.txt', '/outside/drop.txt')",
        "import shutil\nshutil.copy('/outside/secret.txt', 'copied.txt')",
        "import shutil\nshutil.copy('inside.txt', '/outside/copied.txt')",
        "import shutil\nshutil.rmtree('/outside/dir')",
        "import os\nlist(os.walk('/outside'))",
        "import glob\nglob.glob('/outside/*')",
        "import glob\nglob.glob('../outside/*')",
        "import glob\nglob.glob('sub/../../outside/*')",
    ] {
        let block = repl.exec(escape_expr).expect("escape returns block");
        assert_ne!(
            block.exit_code,
            Some(0),
            "expected non-zero exit for escape `{escape_expr}`, got stdout={}",
            block.stdout_lossy()
        );
        assert!(
            block.stderr_lossy().contains("PermissionError"),
            "expected PermissionError for `{escape_expr}`, got stderr={}",
            block.stderr_lossy()
        );
    }

    // 3. Standalone VFS tools inside `MontyReplEngine` must also enforce workspace root confinement.
    let read_escape = repl
        .exec("tools.file_read(path='/outside/secret.txt')")
        .expect("standalone file_read returns block");
    assert!(
        !read_escape.stdout_lossy().contains("top-secret"),
        "standalone file_read must not leak /outside/secret.txt: {}",
        read_escape.stdout_lossy()
    );

    let write_escape = repl
        .exec("tools.file_write(path='/outside/pwn.txt', content='nope')")
        .expect("standalone file_write returns block");
    assert!(
        write_escape.stdout_lossy().contains("error")
            || write_escape.stderr_lossy().contains("PermissionError"),
        "standalone file_write escape should return error: stdout={}, stderr={}",
        write_escape.stdout_lossy(),
        write_escape.stderr_lossy()
    );
    assert!(!vfs.exists("/outside/pwn.txt"));
    assert!(vfs.exists("/outside/dir"));
    assert_eq!(
        vfs.read_to_string("/outside/secret.txt")
            .expect("secret untouched"),
        "top-secret"
    );

    // 4. Positive in-workspace calls continue to work seamlessly.
    let ok_block = repl
        .exec(concat!(
            "\"\"\"cell docstring\"\"\"\n",
            "from __future__ import annotations\n",
            "import os, shutil, glob\n",
            "sz = os.path.getsize('inside.txt')\n",
            "shutil.copy('inside.txt', 'copy_ok.txt')\n",
            "os.rename('copy_ok.txt', 'sub/moved_ok.txt')\n",
            "(sz, os.path.getsize('sub/moved_ok.txt'), len(glob.glob('*.txt')) >= 1)\n",
        ))
        .expect("in-workspace stdlib operations succeed");
    assert_eq!(
        ok_block.exit_code,
        Some(0),
        "stderr={}",
        ok_block.stderr_lossy()
    );
    assert!(
        ok_block.stdout_lossy().contains("(4, 4, True)"),
        "stdout={}",
        ok_block.stdout_lossy()
    );
}
