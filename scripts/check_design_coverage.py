#!/usr/bin/env python3
import os
import sys
import re

def run_checks() -> int:
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root_dir)
    failed = False
    
    crates = [d for d in os.listdir("crates") if os.path.isdir(os.path.join("crates", d))]
    with open("DESIGN.md", "r", encoding="utf-8") as f:
        design_str = f.read()
    with open("AGENTS.md", "r", encoding="utf-8") as f:
        agents_str = f.read()
    
    for c in crates:
        if f"`{c}`" not in design_str and f"`{c}`" not in agents_str and f"[{c}]" not in design_str and f"[{c}]" not in agents_str and c not in design_str and c not in agents_str:
            print(f"FAIL: crate '{c}' not documented in DESIGN.md or AGENTS.md")
            failed = True

    todo_files = ["TODO.md"] + [os.path.join("docs/roadmap", x) for x in os.listdir("docs/roadmap") if x.endswith(".md")]
    todo_text = ""
    for tf in todo_files:
        with open(tf, "r", encoding="utf-8") as f:
            todo_text += f.read() + "\n"
            
    questions = []
    with open("docs/design/conformance_and_benchmarks.md", "r", encoding="utf-8") as f:
        content = f.read()
        lines = content.split('\n')
        in_sec12 = False
        for line in lines:
            if "## 12. Open questions" in line:
                in_sec12 = True
                continue
            if in_sec12 and line.startswith("## 13."):
                in_sec12 = False
            if in_sec12 and re.match(r'^\|\s*\d+\s*\|', line):
                parts = [p.strip() for p in line.split('|')[1:-1]]
                if len(parts) >= 2:
                    questions.append(parts[1])

    stopwords = {
        'does', 'what', 'when', 'where', 'which', 'keep', 'worth', 'ever', 'once',
        'that', 'with', 'from', 'this', 'have', 'been', 'the', 'for', 'work',
        'workload', 'workloads', 'source', 'currently', 'wins', 'path', 'tree',
        'hand', 'write', 'exists', 'cost', 'land', 'fire', 'workgroup', 'workgroups',
        'per', 'env', 'default', 'ling', 'depend', 'crate', 'bespoke', 'renderer',
        'maintenance', 'architectures', 'traffic'
    }
    for q in questions:
        tokens = [w.lower() for w in re.findall(r'[a-zA-Z0-9_]+', q) if len(w) >= 3 and w.lower() not in stopwords]
        tokens = [t for t in tokens if not t.isdigit()]
        matches = [t for t in tokens if t in todo_text.lower()]
        found = len(matches) >= 2 or (len(tokens) <= 1 and len(matches) >= 1)
        if not found:
            print(f"FAIL: Open question '{q}' not tracked in TODO.md or roadmap")
            failed = True

    design_files = ["DESIGN.md"]
    if os.path.exists("docs/design"):
        design_files += [os.path.join("docs/design", x) for x in os.listdir("docs/design") if x.endswith(".md")]
        
    forbidden = ["falls back to CPU", "fallback to CPU", "runs in Python", "runtime PyTorch", "PyTorch at runtime", "CPU fallback"]
    
    for df in design_files:
        with open(df, "r", encoding="utf-8") as f:
            content = f.read()
            for fb in forbidden:
                if content and fb.lower() in content.lower():
                    print(f"FAIL: Forbidden claim '{fb}' found in {df}")
                    failed = True

    return 1 if failed else 0

if __name__ == "__main__":
    sys.exit(run_checks())
