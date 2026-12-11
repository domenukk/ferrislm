#!/usr/bin/env python3
"""Fair CPU/GPU comparison of `flm bench` against `llama-bench` and `Ollama` on identical GGUF files.

`bench` interleaves the engines (ABAB, alternating who goes first) for every backend, model, and
thread count, records the load average around every run, archives the raw JSON, and writes a
Markdown plus JSON report with per-cell medians and win/loss verdicts.

`ppl-gate` checks that `flm` computes the same model as `llama.cpp`: it reproduces the exact token
set `llama-perplexity -c N` scores (non-overlapping chunks, BOS in slot 0, targets
`N/2 + 1 .. N - 1`) with `flm eval --ppl`, as the NLL of a whole chunk minus the NLL of its first
half (causal, so the prefix terms cancel), and compares both total and optional per-chunk NLLs.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import urllib.request

FLM_THREADS_ENV = "FLM_CPU_THREADS"
LLAMA_LIB_ENV = "LD_LIBRARY_PATH"
LOADAVG_PATH = Path("/proc/loadavg")
DEFAULT_THREADS = (1, 4, 8)
DEFAULT_REPS = 3
DEFAULT_ROUNDS = 2
DEFAULT_PPL_TOLERANCE = 0.02
MAX_CHUNK_NLL_DIFF_NATS = 0.02
RUN_TIMEOUT_SECS = 3600
LLAMA_BENCH_BIN = "llama-bench"
LLAMA_PERPLEXITY_BIN = "llama-perplexity"
LLAMA_TOKENIZE_BIN = "llama-tokenize"
DEFAULT_FLM_BACKEND = "cpu"
VALID_BACKENDS = ("cpu", "vulkan", "metal")
DEFAULT_GPU_NGL = 99
DEFAULT_CPU_NGL = 0
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
NANOSECONDS_PER_SECOND = 1_000_000_000.0
DEBUG_TARGET_PATH_SEGMENT = "/target/debug/"
OLLAMA_MODEL_ALIASES: dict[str, str] = {
    "stories15M-pure-q4_0": "stories15m:latest",
    "stories15M-q4_0": "stories15m:latest",
    "tinyllama-1.1b-pure-q4_0": "tinyllama:latest",
    "tinyllama-1.1b-chat-v1.0.Q4_0": "tinyllama:latest",
}
OLLAMA_PROMPT_VOCAB = (
    "the",
    "quick",
    "brown",
    "fox",
    "jumps",
    "over",
    "lazy",
    "river",
    "mountain",
    "forest",
    "cloud",
    "winter",
    "summer",
    "garden",
    "bridge",
    "harbor",
)
LLAMA_FINAL_PPL_RE = re.compile(r"Final estimate: PPL = ([0-9.]+)")
LLAMA_RUNNING_PPL_RE = re.compile(r"\[(\d+)\]([0-9.]+)")
FLM_NLL_SUM_RE = re.compile(r"nll_sum=([0-9.]+)")
FLM_SCORED_RE = re.compile(r"\btokens=([0-9]+)")


class Engine(Enum):
    """Inference engine under test."""

    FLM = "flm"
    LLAMA = "llama.cpp"
    OLLAMA = "ollama"


class Phase(Enum):
    """`llama-bench` test kind."""

    PROMPT = "pp"
    GENERATE = "tg"


@dataclass(frozen=True)
class Cell:
    """One (backend, model, threads, phase, tokens) benchmark cell."""

    model: str
    threads: int
    phase: Phase
    tokens: int
    backend: str = DEFAULT_FLM_BACKEND

    @property
    def label(self) -> str:
        return f"{self.phase.value}{self.tokens}"


@dataclass
class Sample:
    """Throughput of one engine on one cell in one round."""

    engine: Engine
    cell: Cell
    tokens_per_sec: float
    stddev: float
    round_idx: int
    loadavg_before: float
    loadavg_after: float


@dataclass
class Verdict:
    """Median throughput of each engine on one cell."""

    cell: Cell
    flm_median: float
    llama_median: float
    flm_samples: list[float] = field(default_factory=list)
    llama_samples: list[float] = field(default_factory=list)
    ollama_median: float | None = None
    ollama_samples: list[float] = field(default_factory=list)

    @property
    def ratio(self) -> float:
        return self.flm_median / self.llama_median

    @property
    def flm_over_ollama(self) -> float | None:
        if self.ollama_median is None or self.ollama_median <= 0.0:
            return None
        return self.flm_median / self.ollama_median

    @property
    def flm_wins(self) -> bool:
        wins_llama = self.flm_median >= self.llama_median
        wins_ollama = self.ollama_median is None or self.flm_median >= self.ollama_median
        return wins_llama and wins_ollama


@dataclass(frozen=True)
class ChunkNllComparison:
    """Per-chunk mean NLL comparison between `flm` and `llama-perplexity`."""

    chunk_index: int
    flm_nll: float
    llama_nll: float

    @property
    def delta(self) -> float:
        return self.flm_nll - self.llama_nll


@dataclass(frozen=True)
class Tools:
    """Binaries under test."""

    flm: Path
    llama_bin_dir: Path

    def llama(self, name: str) -> str:
        return str(self.llama_bin_dir / name)

    @property
    def llama_env(self) -> dict[str, str]:
        return {LLAMA_LIB_ENV: str(self.llama_bin_dir)}


def validate_flm_binary(flm_path: Path, *, allow_debug: bool = False) -> None:
    """Fails loudly if `flm_path` points at an unoptimized `target/debug` build."""
    normalized = flm_path.as_posix()
    if not allow_debug and DEBUG_TARGET_PATH_SEGMENT in normalized:
        raise ValueError(
            f"Refusing to benchmark debug binary '{flm_path}'; pass a release build "
            "(`target/release/flm`) or `--allow-debug-flm`."
        )


def loadavg_1m() -> float:
    return float(LOADAVG_PATH.read_text(encoding="utf-8").split()[0])


def run(cmd: list[str], env: dict[str, str], *, with_stderr: bool = False) -> str:
    """Runs `cmd` with `env` added, failing loudly; returns stdout (plus stderr if asked)."""
    done = subprocess.run(
        cmd,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_SECS,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({done.returncode}):\n{done.stderr[-4000:]}")
    return done.stdout + done.stderr if with_stderr else done.stdout


def json_array(text: str) -> list[dict[str, object]]:
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        raise RuntimeError(f"no JSON array in output:\n{text[-2000:]}")
    return json.loads(text[start : end + 1])


def resolve_ngl(backend: str, explicit_ngl: int | None) -> int:
    if explicit_ngl is not None:
        return explicit_ngl
    return DEFAULT_CPU_NGL if backend == DEFAULT_FLM_BACKEND else DEFAULT_GPU_NGL


def parse_backends(raw_backend: str) -> list[str]:
    items = [part.strip().lower() for part in raw_backend.split(",") if part.strip()]
    if not items:
        return [DEFAULT_FLM_BACKEND]
    for item in items:
        if item not in VALID_BACKENDS:
            raise ValueError(f"unsupported backend '{item}'; expected one of {VALID_BACKENDS}")
    return items


def build_uncached_ollama_prompt(pp: int, round_idx: int, rep_idx: int) -> str:
    """Builds a distinct prompt of `pp` single-token words so Ollama's prefix cache never hits."""
    token_count = max(1, pp)
    vocab_len = len(OLLAMA_PROMPT_VOCAB)
    seq_slot = round_idx * 4 + rep_idx
    words = [
        OLLAMA_PROMPT_VOCAB[(seq_slot + idx * (2 * seq_slot + 1)) % vocab_len]
        for idx in range(token_count)
    ]
    return " ".join(words)


def resolve_ollama_model_name(model: Path) -> str:
    return OLLAMA_MODEL_ALIASES.get(model.stem, model.stem)


def bench_ollama_engine(
    ollama_url: str,
    model: Path,
    threads: int,
    pp: int,
    tg: int,
    reps: int,
    ngl: int,
    *,
    round_idx: int = 0,
) -> tuple[list[dict[str, object]], dict[Phase, tuple[float, float]]]:
    endpoint = f"{ollama_url.rstrip('/')}/api/generate"
    ollama_model = resolve_ollama_model_name(model)
    pp_rates: list[float] = []
    tg_rates: list[float] = []
    rows: list[dict[str, object]] = []
    for rep_idx in range(max(1, reps)):
        prompt = build_uncached_ollama_prompt(pp, round_idx, rep_idx)
        body = json.dumps(
            {
                "model": ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": tg,
                    "num_gpu": ngl,
                    "num_thread": threads,
                    "temperature": 0.0,
                },
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=RUN_TIMEOUT_SECS) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows.append(data)
        p_count = float(data.get("prompt_eval_count") or pp)
        p_dur = float(data.get("prompt_eval_duration") or 1.0)
        e_count = float(data.get("eval_count") or tg)
        e_dur = float(data.get("eval_duration") or 1.0)
        pp_rates.append(p_count / (p_dur / NANOSECONDS_PER_SECOND))
        tg_rates.append(e_count / (e_dur / NANOSECONDS_PER_SECOND))
    pp_std = statistics.pstdev(pp_rates) if len(pp_rates) > 1 else 0.0
    tg_std = statistics.pstdev(tg_rates) if len(tg_rates) > 1 else 0.0
    return rows, {
        Phase.PROMPT: (statistics.mean(pp_rates), pp_std),
        Phase.GENERATE: (statistics.mean(tg_rates), tg_std),
    }


def bench_engine(
    tools: Tools,
    engine: Engine,
    model: Path,
    threads: int,
    pp: int,
    tg: int,
    reps: int,
    *,
    backend: str = DEFAULT_FLM_BACKEND,
    ngl: int | None = None,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    round_idx: int = 0,
) -> tuple[list[dict[str, object]], dict[Phase, tuple[float, float]]]:
    effective_ngl = resolve_ngl(backend, ngl)
    if engine is Engine.OLLAMA:
        return bench_ollama_engine(
            ollama_url, model, threads, pp, tg, reps, effective_ngl, round_idx=round_idx
        )
    if engine is Engine.FLM:
        cmd = [str(tools.flm), "bench", "--backend", backend, str(model)]
        cmd += ["--pp", str(pp), "--tg", str(tg), "--reps", str(reps), "--output", "json"]
        rows = json_array(run(cmd, {FLM_THREADS_ENV: str(threads)}))
        threads_key = "threads"
    else:
        cmd = [tools.llama(LLAMA_BENCH_BIN), "-m", str(model), "-p", str(pp), "-n", str(tg)]
        cmd += ["-ngl", str(effective_ngl), "-r", str(reps), "-t", str(threads), "-o", "json"]
        rows = json_array(run(cmd, tools.llama_env))
        threads_key = "n_threads"
    results: dict[Phase, tuple[float, float]] = {}
    for row in rows:
        if int(row[threads_key]) != threads:
            raise RuntimeError(f"{engine.value} ran {row[threads_key]} threads, wanted {threads}")
        phase = Phase.PROMPT if int(row["n_prompt"]) > 0 else Phase.GENERATE
        results[phase] = (float(row["avg_ts"]), float(row["stddev_ts"]))
    if set(results) != set(Phase):
        raise RuntimeError(f"{engine.value} did not report both pp and tg: {rows}")
    return rows, results


def cmd_bench(args: argparse.Namespace) -> int:
    validate_flm_binary(args.flm, allow_debug=getattr(args, "allow_debug_flm", False))
    tools = Tools(args.flm, args.llama_bin_dir)
    out_dir: Path = args.out_dir or (args.json.parent if args.json else Path("benches/out"))
    out_dir.mkdir(parents=True, exist_ok=True)
    backends = parse_backends(args.backend)
    samples: list[Sample] = []
    raw: list[dict[str, object]] = []
    for backend in backends:
        for model, pp, tg in zip(args.model, args.pp, args.tg, strict=True):
            for threads in args.threads:
                for round_idx in range(args.rounds):
                    order = [Engine.FLM, Engine.LLAMA]
                    if round_idx % 2:
                        order.reverse()
                    if args.with_ollama:
                        order.append(Engine.OLLAMA)
                    for engine in order:
                        before = loadavg_1m()
                        rows, results = bench_engine(
                            tools,
                            engine,
                            model,
                            threads,
                            pp,
                            tg,
                            args.reps,
                            backend=backend,
                            ngl=args.ngl,
                            ollama_url=args.ollama_url,
                            round_idx=round_idx,
                        )
                        after = loadavg_1m()
                        raw.append(
                            {
                                "engine": engine.value,
                                "backend": backend,
                                "round": round_idx,
                                "rows": rows,
                            }
                        )
                        for phase, (tps, std) in results.items():
                            tokens = pp if phase is Phase.PROMPT else tg
                            cell = Cell(model.name, threads, phase, tokens, backend=backend)
                            samples.append(Sample(engine, cell, tps, std, round_idx, before, after))
                        summary = {p.value: round(v[0], 2) for p, v in results.items()}
                        print(
                            f"{model.name} [{backend}] t{threads} r{round_idx} "
                            f"{engine.value}: {summary}",
                            flush=True,
                        )
    verdicts = summarize(samples)
    write_reports(out_dir, verdicts, samples, raw, json_path=args.json)
    return 0 if all(v.flm_wins for v in verdicts) else 1


def summarize(samples: list[Sample]) -> list[Verdict]:
    cells = list(dict.fromkeys(s.cell for s in samples))
    verdicts: list[Verdict] = []
    for cell in cells:
        flm = [s.tokens_per_sec for s in samples if s.cell == cell and s.engine is Engine.FLM]
        llama = [s.tokens_per_sec for s in samples if s.cell == cell and s.engine is Engine.LLAMA]
        ollama = [s.tokens_per_sec for s in samples if s.cell == cell and s.engine is Engine.OLLAMA]
        ollama_med = statistics.median(ollama) if ollama else None
        verdicts.append(
            Verdict(
                cell=cell,
                flm_median=statistics.median(flm),
                llama_median=statistics.median(llama),
                flm_samples=flm,
                llama_samples=llama,
                ollama_median=ollama_med,
                ollama_samples=ollama,
            )
        )
    return verdicts


def cell_json(cell: Cell) -> dict[str, object]:
    return {**asdict(cell), "phase": cell.phase.value}


def write_reports(
    out_dir: Path,
    verdicts: list[Verdict],
    samples: list[Sample],
    raw: list[dict[str, object]],
    *,
    json_path: Path | None = None,
) -> None:
    has_multi_backend = len({v.cell.backend for v in verdicts}) > 1
    has_ollama = any(v.ollama_median is not None for v in verdicts)
    header_cols = ["model"]
    align_cols = ["---"]
    if has_multi_backend:
        header_cols.append("backend")
        align_cols.append("---")
    header_cols.extend(["threads", "test", "flm t/s", "llama.cpp t/s", "flm/llama"])
    align_cols.extend(["---:", "---", "---:", "---:", "---:"])
    if has_ollama:
        header_cols.extend(["ollama t/s", "flm/ollama"])
        align_cols.extend(["---:", "---:"])
    header_cols.append("winner")
    align_cols.append("---")
    lines = [
        "| " + " | ".join(header_cols) + " |",
        "|" + "|".join(align_cols) + "|",
    ]
    for v in verdicts:
        winner = Engine.FLM.value if v.flm_wins else Engine.LLAMA.value
        row_cells = [v.cell.model]
        if has_multi_backend:
            row_cells.append(v.cell.backend)
        row_cells.extend(
            [
                str(v.cell.threads),
                v.cell.label,
                f"{v.flm_median:.2f}",
                f"{v.llama_median:.2f}",
                f"{v.ratio:.3f}",
            ]
        )
        if has_ollama:
            if v.ollama_median is not None and v.flm_over_ollama is not None:
                row_cells.extend([f"{v.ollama_median:.2f}", f"{v.flm_over_ollama:.3f}"])
            else:
                row_cells.extend(["-", "-"])
        row_cells.append(winner)
        lines.append("| " + " | ".join(row_cells) + " |")
    loads = [s.loadavg_before for s in samples] + [s.loadavg_after for s in samples]
    lines.append("")
    lines.append(f"Medians over rounds; 1-min load average {min(loads):.1f}..{max(loads):.1f}.")
    report = "\n".join(lines)
    (out_dir / "report.md").write_text(report + "\n", encoding="utf-8")
    payload = {
        "verdicts": [{**asdict(v), "cell": cell_json(v.cell)} for v in verdicts],
        "samples": [
            {**asdict(s), "engine": s.engine.value, "cell": cell_json(s.cell)} for s in samples
        ],
        "raw": raw,
    }
    encoded = json.dumps(payload, indent=2) + "\n"
    (out_dir / "report.json").write_text(encoded, encoding="utf-8")
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(encoded, encoding="utf-8")
    print(report)


def llama_tokens(tools: Tools, model: Path, corpus: Path) -> list[int]:
    cmd = [tools.llama(LLAMA_TOKENIZE_BIN), "-m", str(model), "-f", str(corpus)]
    out = run(cmd + ["--no-escape", "--ids", "--log-disable"], tools.llama_env)
    start, end = out.find("["), out.rfind("]")
    return [int(tok) for tok in out[start + 1 : end].split(",") if tok.strip()]


def parse_llama_running_chunk_nlls(llama_out: str, scored_per_chunk: int) -> list[float]:
    """Derives per-chunk mean NLL from `llama-perplexity`'s `[k]PPL` running estimates."""
    running = [float(m.group(2)) for m in LLAMA_RUNNING_PPL_RE.finditer(llama_out)]
    totals = [math.log(ppl) * scored_per_chunk * (idx + 1) for idx, ppl in enumerate(running)]
    return [
        (tot - (totals[idx - 1] if idx > 0 else 0.0)) / scored_per_chunk
        for idx, tot in enumerate(totals)
    ]


def flm_nll_sum(
    tools: Tools,
    model: Path,
    ids: list[int],
    threads: int,
    *,
    backend: str = DEFAULT_FLM_BACKEND,
) -> tuple[float, int]:
    with tempfile.NamedTemporaryFile("w", suffix=".ids", delete=False) as handle:
        handle.write(" ".join(map(str, ids)))
        ids_path = Path(handle.name)
    try:
        ctx = str(len(ids))
        cmd = [str(tools.flm), "eval", "--backend", backend, str(model), "--ppl"]
        cmd += [str(ids_path), "--ctx", ctx, "--stride", ctx]
        out = run(cmd, {FLM_THREADS_ENV: str(threads)}, with_stderr=True)
    finally:
        ids_path.unlink()
    nll, scored = FLM_NLL_SUM_RE.search(out), FLM_SCORED_RE.search(out)
    if nll is None or scored is None:
        raise RuntimeError(f"unparsable flm eval output:\n{out[-2000:]}")
    if int(scored.group(1)) != len(ids) - 1:
        raise RuntimeError(f"flm scored {scored.group(1)} tokens, expected {len(ids) - 1}")
    return float(nll.group(1)), int(scored.group(1))


def cmd_ppl_gate(args: argparse.Namespace) -> int:
    validate_flm_binary(args.flm, allow_debug=getattr(args, "allow_debug_flm", False))
    tools = Tools(args.flm, args.llama_bin_dir)
    backends = parse_backends(args.backend)
    n_ctx: int = args.ctx
    first = n_ctx // 2
    scored_per_chunk = n_ctx - first - 1
    ids = llama_tokens(tools, args.model, args.corpus)
    bos = ids[0]
    llama_cache: dict[int, tuple[float, list[float]]] = {}
    all_passed = True
    for backend in backends:
        effective_ngl = resolve_ngl(backend, args.ngl)
        if effective_ngl not in llama_cache:
            cmd = [tools.llama(LLAMA_PERPLEXITY_BIN), "-m", str(args.model), "-f", str(args.corpus)]
            cmd += ["-c", str(n_ctx), "-t", str(args.threads), "-ngl", str(effective_ngl)]
            llama_out = run(cmd, tools.llama_env, with_stderr=True)
            found = LLAMA_FINAL_PPL_RE.search(llama_out)
            if found is None:
                raise RuntimeError(f"unparsable llama-perplexity output:\n{llama_out[-2000:]}")
            llama_cache[effective_ngl] = (
                float(found.group(1)),
                parse_llama_running_chunk_nlls(llama_out, scored_per_chunk),
            )
        llama_ppl, llama_chunk_nlls = llama_cache[effective_ngl]
        nll_total, scored_total = 0.0, 0
        chunk_comparisons: list[ChunkNllComparison] = []
        if getattr(args, "per_chunk", False):
            print(f"{'chunk':>5} {'flm_nll':>9} {'llama_nll':>9} {'delta':>8}")
        for chunk_idx in range(len(ids) // n_ctx):
            chunk = [bos] + ids[chunk_idx * n_ctx + 1 : (chunk_idx + 1) * n_ctx]
            whole, whole_n = flm_nll_sum(
                tools, args.model, chunk, args.threads, backend=backend
            )
            prefix, prefix_n = flm_nll_sum(
                tools, args.model, chunk[: first + 1], args.threads, backend=backend
            )
            chunk_nll_diff = whole - prefix
            chunk_scored = whole_n - prefix_n
            nll_total += chunk_nll_diff
            scored_total += chunk_scored
            if chunk_idx < len(llama_chunk_nlls):
                comp = ChunkNllComparison(
                    chunk_index=chunk_idx + 1,
                    flm_nll=chunk_nll_diff / chunk_scored,
                    llama_nll=llama_chunk_nlls[chunk_idx],
                )
                chunk_comparisons.append(comp)
                if getattr(args, "per_chunk", False):
                    print(
                        f"{comp.chunk_index:>5} {comp.flm_nll:>9.4f} "
                        f"{comp.llama_nll:>9.4f} {comp.delta:>+8.4f}",
                        flush=True,
                    )
        flm_ppl = math.exp(nll_total / scored_total)
        rel = abs(flm_ppl - llama_ppl) / llama_ppl
        passed = rel <= args.tolerance
        if getattr(args, "per_chunk", False) and chunk_comparisons:
            passed = passed and all(
                abs(c.delta) <= MAX_CHUNK_NLL_DIFF_NATS for c in chunk_comparisons
            )
        all_passed = all_passed and passed
        print(
            f"{'PASS' if passed else 'FAIL'}: {args.model.name} [{backend}] ctx {n_ctx}: "
            f"flm PPL {flm_ppl:.4f} vs llama.cpp {llama_ppl:.4f} ({scored_total} scored tokens, "
            f"rel diff {rel:.4%}, tolerance {args.tolerance:.2%})"
        )
    return 0 if all_passed else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--flm", type=Path, required=True, help="flm release binary")
    parser.add_argument("--llama-bin-dir", type=Path, required=True, help="llama.cpp build/bin")
    parser.add_argument(
        "--allow-debug-flm",
        action="store_true",
        help="Allow running against a target/debug/flm binary (for unit tests only)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    bench = sub.add_parser("bench", help="ABAB-interleaved pp/tg throughput comparison")
    bench.add_argument("--model", type=Path, action="append", required=True)
    bench.add_argument("--pp", type=int, action="append", required=True, help="per --model")
    bench.add_argument("--tg", type=int, action="append", required=True, help="per --model")
    bench.add_argument("--threads", type=int, nargs="+", default=list(DEFAULT_THREADS))
    bench.add_argument("--reps", type=int, default=DEFAULT_REPS)
    bench.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    bench.add_argument(
        "--backend",
        type=str,
        default=DEFAULT_FLM_BACKEND,
        help="Backend(s) to benchmark: cpu, vulkan, metal (comma-separated allowed)",
    )
    bench.add_argument(
        "--ngl",
        type=int,
        default=None,
        help="GPU layer count for llama-bench / Ollama (defaults to 99 off-CPU, 0 on CPU)",
    )
    bench.add_argument(
        "--with-ollama",
        action="store_true",
        help="Also benchmark local Ollama server via POST /api/generate",
    )
    bench.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL)
    bench.add_argument("--out-dir", type=Path, default=None)
    bench.add_argument("--json", type=Path, default=None, help="Optional JSON report output path")
    bench.set_defaults(handler=cmd_bench)
    gate = sub.add_parser("ppl-gate", help="flm vs llama-perplexity on identical tokens")
    gate.add_argument("--model", type=Path, required=True)
    gate.add_argument("--corpus", type=Path, required=True)
    gate.add_argument("--ctx", type=int, required=True)
    gate.add_argument("--threads", type=int, default=DEFAULT_THREADS[-1])
    gate.add_argument("--tolerance", type=float, default=DEFAULT_PPL_TOLERANCE)
    gate.add_argument(
        "--backend",
        type=str,
        default=DEFAULT_FLM_BACKEND,
        help="Backend(s) for flm eval --ppl: cpu, vulkan, metal (comma-separated allowed)",
    )
    gate.add_argument(
        "--ngl",
        type=int,
        default=None,
        help="GPU layer count for llama-perplexity -ngl (defaults to 99 off-CPU, 0 on CPU)",
    )
    gate.add_argument(
        "--per-chunk",
        action="store_true",
        help="Print and gate per-chunk mean NLL against llama-perplexity running PPL estimates",
    )
    gate.set_defaults(handler=cmd_ppl_gate)
    parsed = parser.parse_args(argv)
    if parsed.command == "bench" and parsed.out_dir is None and parsed.json is None:
        parser.error("bench requires at least one of --out-dir or --json")
    return parsed


def main() -> int:
    args = parse_args()
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
