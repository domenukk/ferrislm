#!/usr/bin/env python3
"""Package the landing page, Flutter Web application, and flm-web WASM worker into dist/web/."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import build_web_worker

TYPESCRIPT_SOURCE_GLOB = "*.ts"
TYPESCRIPT_SOURCE_SUFFIX = ".ts"

DYNAMIC_BASE_HREF_SNIPPET = (
    "<script>(function(){"
    "var base=document.createElement('base');"
    "base.href=window.location.pathname.replace(/\\/index\\.html$/,'').replace(/\\/?$/,'/');"
    "document.head.prepend(base);"
    "})();</script>"
)


def _display_path(path: Path, repo_root: Path) -> Path:
    return path.relative_to(repo_root) if path.is_relative_to(repo_root) else path


def resolve_flutter_binary() -> str:
    for candidate in ("flutter", "flutter.bat"):
        found = shutil.which(candidate)
        if found:
            return found
    raise FileNotFoundError(
        "Flutter SDK binary ('flutter' or 'flutter.bat') not found in PATH."
    )


def sync_landing_into_app_web(repo_root: Path) -> None:
    landing_src = repo_root / "landing"
    app_landing_dst = repo_root / "app" / "web" / "landing"
    if app_landing_dst.exists():
        shutil.rmtree(app_landing_dst)
    shutil.copytree(
        landing_src,
        app_landing_dst,
        ignore=shutil.ignore_patterns(TYPESCRIPT_SOURCE_GLOB),
    )

    index_path = app_landing_dst / "index.html"
    html = index_path.read_text(encoding="utf-8")
    index_path.write_text(
        html.replace("../app/web/index.html", "../index.html"),
        encoding="utf-8",
    )


def build_flutter_web(repo_root: Path, base_href: str | None) -> int:
    flutter_bin = resolve_flutter_binary()
    app_dir = repo_root / "app"
    cmd = [flutter_bin, "build", "web", "--release", "--pwa-strategy=none"]
    if base_href:
        cmd.append(f"--base-href={base_href}")
    print(f"Running: {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, cwd=app_dir, check=False)
    if result.returncode != 0:
        print(
            f"ERROR: flutter build web failed with exit code {result.returncode}",
            file=sys.stderr,
        )
    return result.returncode


def assemble_dist_bundle(
    repo_root: Path,
    out_dir: Path,
    base_href: str | None,
    create_zip: bool,
) -> Path:
    landing_src = repo_root / "landing"
    flutter_build_src = repo_root / "app" / "build" / "web"

    if not flutter_build_src.is_dir():
        raise FileNotFoundError(
            f"Flutter Web build output directory missing: {flutter_build_src}"
        )

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy static landing page to dist/web/ root
    for item in landing_src.iterdir():
        if item.is_file() and item.suffix == TYPESCRIPT_SOURCE_SUFFIX:
            continue
        dest = out_dir / item.name
        if item.is_dir():
            shutil.copytree(
                item,
                dest,
                ignore=shutil.ignore_patterns(TYPESCRIPT_SOURCE_GLOB),
            )
        else:
            shutil.copy2(item, dest)

    root_index = out_dir / "index.html"
    root_html = root_index.read_text(encoding="utf-8")
    root_index.write_text(
        root_html.replace("../app/web/index.html", "./app/index.html"),
        encoding="utf-8",
    )

    # 2. Copy Flutter Web + WebGPU WASM worker bundle into dist/web/app/
    app_out_dir = out_dir / "app"
    shutil.copytree(
        flutter_build_src,
        app_out_dir,
        ignore=shutil.ignore_patterns(TYPESCRIPT_SOURCE_GLOB),
    )

    app_index = app_out_dir / "index.html"
    app_html = app_index.read_text(encoding="utf-8")
    if base_href is None:
        # Use path-relative base tag so the packaged site works at any URL prefix
        # (e.g. http://localhost:8080/app/ or https://<user>.github.io/<repo>/app/).
        for candidate_base in ('<base href="/">', '<base href="/" />', "<base href='/' />"):
            if candidate_base in app_html:
                app_html = app_html.replace(candidate_base, DYNAMIC_BASE_HREF_SNIPPET, 1)
                break
        if DYNAMIC_BASE_HREF_SNIPPET not in app_html:
            raise RuntimeError(
                f"Expected a root <base href=\"/\"> tag in {app_index} to rewrite for subpath hosting."
            )
    app_index.write_text(app_html, encoding="utf-8")

    # 3. Add .nojekyll for GitHub Pages compatibility
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    if create_zip:
        import zipfile

        try:
            import zlib as _zlib  # noqa: F401

            compression = zipfile.ZIP_DEFLATED
        except ImportError:
            compression = zipfile.ZIP_STORED

        archive_path = out_dir.parent / "ferrislm-web-bundle.zip"
        with zipfile.ZipFile(archive_path, "w", compression=compression) as zf:
            for file_path in sorted(out_dir.rglob("*")):
                if file_path.is_file():
                    zf.write(file_path, file_path.relative_to(out_dir))
        print(
            f"OK: Created archive {_display_path(archive_path, repo_root)} "
            f"({archive_path.stat().st_size:,} bytes)"
        )

    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build and package ferrisLM landing page + Flutter WebGPU app into dist/web/."
    )
    parser.add_argument(
        "--out-dir",
        default="dist/web",
        help="Output directory relative to repository root (default: dist/web)",
    )
    parser.add_argument(
        "--base-href",
        default=None,
        help="Optional explicit Flutter --base-href (by default uses path-adaptive <base> tag)",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip rebuilding WASM worker and Flutter Web if app/build/web is already up to date",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Do not create dist/ferrislm-web-bundle.zip alongside dist/web/",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = (repo_root / args.out_dir).resolve()

    if not args.skip_build:
        wasm_rc = build_web_worker.main([])
        if wasm_rc != 0:
            return wasm_rc

        sync_landing_into_app_web(repo_root)

        flutter_rc = build_flutter_web(repo_root, args.base_href)
        if flutter_rc != 0:
            return flutter_rc

    assemble_dist_bundle(
        repo_root=repo_root,
        out_dir=out_dir,
        base_href=args.base_href,
        create_zip=not args.no_zip,
    )

    rel_out = _display_path(out_dir, repo_root)
    print(f"OK: Packaged static web bundle in {rel_out}/")
    print(f"  - Landing page : {rel_out}/index.html")
    print(f"  - WebGPU Studio: {rel_out}/app/index.html")
    print(f"  - WASM Worker  : {rel_out}/app/pkg/flm_web_bg.wasm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
