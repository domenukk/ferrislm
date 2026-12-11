#!/usr/bin/env python3
import os
import re
import sys

def main():
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    allowlist_patterns = [
        re.compile(r'edge0-2b', re.IGNORECASE),
        re.compile(r'edge0-8b', re.IGNORECASE),
        re.compile(r'edge0-9b', re.IGNORECASE),
        re.compile(r'edge0-10b', re.IGNORECASE),
        re.compile(r'edge0-35b', re.IGNORECASE),
        re.compile(r'edge0-32b', re.IGNORECASE),
        re.compile(r'edge0-120b', re.IGNORECASE),
        re.compile(r'edge0-145b', re.IGNORECASE),
        re.compile(r'upstream\s+`Edge0`', re.IGNORECASE),
        re.compile(r'edge032b', re.IGNORECASE),
        re.compile(r'edge08b', re.IGNORECASE),
        re.compile(r'edge09b', re.IGNORECASE),
        re.compile(r'edge035b', re.IGNORECASE),
        re.compile(r'edge0120b', re.IGNORECASE),
        re.compile(r'edge0145b', re.IGNORECASE),
        re.compile(r'edge0_8b', re.IGNORECASE),
        re.compile(r'edge0_9b', re.IGNORECASE),
        re.compile(r'edge0_35b', re.IGNORECASE),
        re.compile(r'edge0_120b', re.IGNORECASE),
        re.compile(r'edge0_145b', re.IGNORECASE),
        re.compile(r'Edge08b'),
        re.compile(r'Edge09b'),
        re.compile(r'Edge035b'),
        re.compile(r'Edge0120b'),
        re.compile(r'Edge0145b'),
        re.compile(r'EDGE0_8B'),
        re.compile(r'EDGE0_9B'),
        re.compile(r'EDGE0_35B'),
        re.compile(r'EDGE0_120B'),
        re.compile(r'EDGE0_145B'),
        re.compile(r'edge0-tiny', re.IGNORECASE),
        re.compile(r'edge0-strata', re.IGNORECASE),
        re.compile(r'edge0-community-bench-v1', re.IGNORECASE),
        
        re.compile(r'models/edge0-.*', re.IGNORECASE),
        re.compile(r'docs/models/edge0-.*', re.IGNORECASE),
        
        # HuggingFace/MLX benchmark comparisons and Edge0/ model namespace
        re.compile(r'huggingface\.co.*/edge0', re.IGNORECASE),
        re.compile(r'github\.com.*/edge0', re.IGNORECASE),
        re.compile(r'edge0-rs', re.IGNORECASE),
        re.compile(r'Edge0\s*(?:145B|120B|35B|8B|9B)', re.IGNORECASE),
        re.compile(r'Edge0(?:Medium|Large)\d+B', re.IGNORECASE),
        re.compile(r'edge0-ui-visual-audits', re.IGNORECASE),
        re.compile(r'"Edge0"'),
        re.compile(r'"edge0"'),
        re.compile(r"'Edge0'"),
        re.compile(r"'edge0'"),
        re.compile(r'`Edge0`'),
        re.compile(r'`edge0`'),
        re.compile(r'Edge0/\*'),
        re.compile(r'\bTAG_EDGE0\b'),
        re.compile(r'`Edge0` PR `#\d+`'),
        re.compile(r'token\.contains\("edge0"\)'),
        # Model-family emblem for Edge0 checkpoints in Flutter model cards/tests
        re.compile(r'edge0-2b', re.IGNORECASE),
        re.compile(r'ModelFamilyEmblem\.edge0\b'),
        re.compile(r'model_family_logo_edge0\b'),
        re.compile(r'_paintEdge0Crest\b'),
        re.compile(r"familyLabel:\s*'Edge0'"),
        re.compile(r"'edge0':\s*'Edge0'"),
        re.compile(r"text\.contains\('edge0'\)"),
        re.compile(r'&author=Edge0\b'),
        re.compile(r'must fan out Edge0 query'),
        re.compile(r'^\s*edge0\('),
        
        # Explicit legacy error checks for ENV
        re.compile(r'EDGE0_', re.IGNORECASE), # This includes EDGE0_PORT etc.
        re.compile(r'\.config/edge0', re.IGNORECASE),
        re.compile(r'/etc/edge0', re.IGNORECASE),
        re.compile(r'LegacyPathFound', re.IGNORECASE),
        re.compile(r'LegacyEnvVarSet', re.IGNORECASE),
        re.compile(r'mv \~/\.config/edge0', re.IGNORECASE),
        re.compile(r'mv /etc/edge0', re.IGNORECASE),
    ]
    
    allowlist_files = [
        'TODO.md',
        'LOOP.md',
        'docs/python_migration.md',
        'docs/adding-a-model.md',
        'scripts/check_naming.py',
        'scripts/check_goldens.py',
        'crates/flm-config/src/precedence.rs',
        'crates/flm-config/src/error.rs',
    ]

    allowlist_dirs = [
        'docs/roadmap',
        'benches',
        'prompts',
        'models',
        '.git',
        'target',
        'target_test',
        'target_eval',
        'target_cli',
        'build',
        '.dart_tool',
        'app/ios/Flutter',
        'app/macos/Flutter/ephemeral'
    ]

    allowlist_file_patterns = [
        re.compile(r'crates/.*/tests/.*\.json', re.IGNORECASE), # Goldens record measured output and may legitimately contain legacy strings.
        re.compile(r'.*\.jsonl', re.IGNORECASE)
    ]

    search_pattern = re.compile(r'edge0', re.IGNORECASE)
    ferrisml_pattern = re.compile(r'ferrisml', re.IGNORECASE)
    over_renamed_model_pattern = re.compile(r'ferrislm-(?:8b|35b|9b|32b|10b)|ferrislm/edge0', re.IGNORECASE)
    prerouter_heads_def_pattern = re.compile(r'\bconst\s+(NUM_PREROUTER_HEADS_[A-Z0-9_]*)\b')
    handwritten_params_pattern = re.compile(r'\bstruct\s+Params(?:Builder|\w*Item)?\b')
    weight_scheme_def_pattern = re.compile(r'\b(?:pub(?:\s*\([^)]*\))?\s+)?enum\s+WeightScheme\b')

    errors = 0
    prerouter_heads_defs = []
    weight_scheme_defs = []

    from pathlib import Path
    from _repo_files import repo_files

    for path in repo_files(Path(root_dir)):
        rel_path = os.path.relpath(str(path), root_dir).replace('\\', '/')
        if any(rel_path == skip or rel_path.startswith(skip + '/') for skip in allowlist_dirs):
            continue
        if any(rel_path.startswith(af) or rel_path == af for af in allowlist_files):
            continue
        if any(p.match(rel_path) for p in allowlist_file_patterns):
            continue

        try:
            with open(path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    if ferrisml_pattern.search(line):
                        print(f"{rel_path}:{line_num}: Forbidden misspelled brand 'ferrisML'/'ferrisml' (use 'ferrisLM'): {line.strip()}")
                        errors += 1

                    if not rel_path.endswith('.py') and over_renamed_model_pattern.search(line):
                        print(f"{rel_path}:{line_num}: Forbidden over-renamed model identifier (Edge0 models must stay 'Edge0-8B'/'Edge0-35B'/'edge0-8b'/'edge0-35b'): {line.strip()}")
                        errors += 1

                    if rel_path.startswith('crates/flm-agent/src/prompts/') and rel_path.endswith('.rs'):
                        code_only = line.split('//', 1)[0]
                        if handwritten_params_pattern.search(code_only):
                            print(f"{rel_path}:{line_num}: Hand-written Params mirror struct forbidden by L113.E.3: {line.strip()}")
                            errors += 1

                    if rel_path.startswith('crates/flm-model/'):
                        for pm in prerouter_heads_def_pattern.finditer(line):
                            const_name = pm.group(1)
                            prerouter_heads_defs.append((rel_path, line_num, const_name, line.strip()))
                            if const_name != 'NUM_PREROUTER_HEADS_EDGE0_8B' or rel_path != 'crates/flm-model/src/constants.rs':
                                print(f"{rel_path}:{line_num}: Duplicate or non-canonical NUM_PREROUTER_HEADS_* constant '{const_name}': {line.strip()}")
                                errors += 1

                    if rel_path.startswith('crates/'):
                        code_only = line.split('//', 1)[0]
                        if weight_scheme_def_pattern.search(code_only):
                            weight_scheme_defs.append((rel_path, line_num, line.strip()))
                            if rel_path != 'crates/flm-common/src/policy/mod.rs':
                                print(f"{rel_path}:{line_num}: Duplicate or non-canonical enum WeightScheme definition forbidden by L144.A.3: {line.strip()}")
                                errors += 1

                    for match in search_pattern.finditer(line):
                        text_around = line[max(0, match.start() - 20):min(len(line), match.end() + 20)]

                        is_allowed = False
                        for p in allowlist_patterns:
                            if p.search(line):
                                is_allowed = True
                                break

                        if not is_allowed:
                            print(f"{rel_path}:{line_num}: Found unallowlisted 'edge0': {text_around.strip()}")
                            errors += 1
        except UnicodeDecodeError:
            pass # skip binary files

    if len(prerouter_heads_defs) > 1:
        print(f"Found {len(prerouter_heads_defs)} NUM_PREROUTER_HEADS_* constant definitions across crates/flm-model/ (expected at most 1 canonical definition in crates/flm-model/src/constants.rs).")
        errors += 1

    if len(weight_scheme_defs) != 1:
        print(f"Found {len(weight_scheme_defs)} 'enum WeightScheme' definitions across crates/ (expected exactly 1 canonical definition in crates/flm-common/src/policy/mod.rs): {weight_scheme_defs}")
        errors += 1

    if errors > 0:
        print(f"check_naming failed with {errors} violations.")
        sys.exit(1)
    else:
        print("check_naming passed!")
        sys.exit(0)

if __name__ == '__main__':
    main()
