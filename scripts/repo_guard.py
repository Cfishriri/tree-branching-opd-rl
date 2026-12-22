"""Lightweight programmatic guard replacing prose rules in AGENTS.md / error.md.

Checks (fast, zero third-party deps):
1. Python syntax (py_compile / ast.parse) & obvious undefined names (symtable)
2. Secret patterns (GitHub, OpenAI, HuggingFace, private keys, inline passwords)
3. Forbidden hardcoded '/tmp' paths in runtime/launcher code (opt-out: # allow-tmp)
4. Forbidden third-party admission file 'dynamic_gpu_claims.json'
5. Native HF '.generate(' in long-horizon eval scripts (opt-out: # allow-hf-generate)
6. Mandatory VLLM_USE_FLASHINFER_SAMPLER=0 in vLLM launcher/worker entrypoints
7. Hardcoded '_end_HH_MM' suffix in GPU process titles
8. Missing __init__.py in Python package directories under w2s/ and colab_hub/
9. Jupyter notebook (.ipynb) valid JSON + zero plaintext secrets
"""
from __future__ import annotations

import argparse
import ast
import builtins
import json
from pathlib import Path
import re
import subprocess
import symtable
import sys

BUILTIN_NAMES = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__", "__spec__", "__cached__"}
SECRET_PATTERNS = (
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("github_token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("inline_password", re.compile(r"""(?i)\bpassword\s*[:=]\s*['"][^'"\s]{8,}['"]""")),
)
TMP_LITERAL_RE = re.compile(r"""['"]/tmp(?:/|['"])""")
THIRD_PARTY_CLAIMS_RE = re.compile(r"dynamic_gpu_claims\.json")
PROC_END_TIME_RE = re.compile(r"""(?:setproctitle|process_title).*_end_\d{2}_\d{2}""")
HF_GENERATE_RE = re.compile(r"\.generate\s*\(")
VLLM_USAGE_RE = re.compile(r"(?:\bimport\s+vllm\b|\bfrom\s+vllm\b|\bvllm\.LLM\b)")
PACKAGE_ROOTS = ("w2s", "colab_hub")


def _check_symtable(path: Path, source: str) -> list[str]:
    issues: list[str] = []
    try:
        ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [f"{path}: SyntaxError line {exc.lineno}: {exc.msg}"]

    def walk(table: symtable.SymbolTable, enclosing_locals: set[str], module_globals: set[str]) -> None:
        locals_here = set(enclosing_locals)
        for sym in table.get_symbols():
            if sym.is_assigned() or sym.is_imported() or sym.is_parameter() or sym.is_declared_global():
                locals_here.add(sym.get_name())
        for sym in table.get_symbols():
            name = sym.get_name()
            if (
                sym.is_referenced()
                and not sym.is_assigned()
                and not sym.is_imported()
                and not sym.is_parameter()
                and not sym.is_free()
                and not sym.is_local()
                and name not in BUILTIN_NAMES
                and name not in module_globals
                and name not in enclosing_locals
            ):
                issues.append(f"{path}: possible undefined symbol '{name}' in scope '{table.get_name()}'")
        for child in table.get_children():
            walk(child, locals_here, module_globals)

    root = symtable.symtable(source, str(path), "exec")
    mod_globals = {
        s.get_name()
        for s in root.get_symbols()
        if s.is_assigned() or s.is_imported() or s.is_parameter() or s.is_namespace()
    }
    walk(root, set(), mod_globals)
    return issues


def _check_secrets(rel: str, text: str) -> list[str]:
    if rel == "scripts/repo_guard.py" or rel == "scripts/sync_git.py":
        return []
    issues: list[str] = []
    for label, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            issues.append(f"{rel}: secret pattern ({label}) detected")
    return issues


def _is_test_or_doc(rel: str) -> bool:
    return rel.startswith(("tests/", "docs/")) or Path(rel).name.startswith("test_")


def _check_runtime_rules(rel: str, text: str) -> list[str]:
    if _is_test_or_doc(rel) or rel in ("scripts/repo_guard.py", "scripts/sync_git.py"):
        return []
    issues: list[str] = []
    lines = text.splitlines()
    for lineno, line in enumerate(lines, 1):
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        if THIRD_PARTY_CLAIMS_RE.search(line):
            issues.append(f"{rel}:{lineno}: forbidden third-party admission file 'dynamic_gpu_claims.json'")
        if PROC_END_TIME_RE.search(line) and "allow-proc-end" not in line:
            issues.append(f"{rel}:{lineno}: hardcoded '_end_HH_MM' process title is forbidden by default")
        if TMP_LITERAL_RE.search(line) and "allow-tmp" not in line and "forbidden" not in line.lower():
            # Allow defensive guard checks that reject /tmp (e.g. `Path('/tmp')`)
            if "Path('/tmp')" not in line and 'Path("/tmp")' not in line:
                issues.append(f"{rel}:{lineno}: hardcoded '/tmp' path (use TMPDIR / build_worker_env)")
        if (
            rel.endswith(".py")
            and "eval" in Path(rel).name.lower()
            and HF_GENERATE_RE.search(line)
            and "allow-hf-generate" not in line
        ):
            issues.append(f"{rel}:{lineno}: native HF .generate() in eval script (use vLLM or '# allow-hf-generate')")
    if rel.endswith((".py", ".sh")) and VLLM_USAGE_RE.search(text):
        if "VLLM_USE_FLASHINFER_SAMPLER" not in text and "build_worker_env" not in text:
            issues.append(f"{rel}: uses vLLM without setting VLLM_USE_FLASHINFER_SAMPLER=0")
    return issues


def _check_packages(repo: Path, rel_paths: list[str]) -> list[str]:
    issues: list[str] = []
    checked: set[Path] = set()
    for rel in rel_paths:
        if not rel.endswith(".py"):
            continue
        parts = Path(rel).parts
        if not parts or parts[0] not in PACKAGE_ROOTS:
            continue
        cur = repo / parts[0]
        for part in parts[1:-1]:
            if cur not in checked and cur.is_dir():
                checked.add(cur)
                if not (cur / "__init__.py").is_file():
                    issues.append(f"{cur.relative_to(repo).as_posix()}: missing __init__.py")
            cur = cur / part
        if cur not in checked and cur.is_dir():
            checked.add(cur)
            if not (cur / "__init__.py").is_file():
                issues.append(f"{cur.relative_to(repo).as_posix()}: missing __init__.py")
    return issues


def _check_notebook(rel: str, text: str) -> list[str]:
    issues = _check_secrets(rel, text)
    try:
        nb = json.loads(text)
    except json.JSONDecodeError as exc:
        return issues + [f"{rel}: invalid notebook JSON: {exc}"]
    if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
        issues.append(f"{rel}: notebook missing valid 'cells' list")
    return issues


def check_files(repo: Path, rel_paths: list[str]) -> list[str]:
    issues: list[str] = []
    norm_paths = [p.replace("\\", "/") for p in rel_paths]
    issues.extend(_check_packages(repo, norm_paths))
    for rel in norm_paths:
        full = repo / rel
        if not full.is_file():
            continue
        if rel.endswith(".ipynb"):
            issues.extend(_check_notebook(rel, full.read_text(encoding="utf-8")))
            continue
        if not rel.endswith((".py", ".sh", ".ps1")):
            continue
        text = full.read_text(encoding="utf-8", errors="replace")
        issues.extend(_check_secrets(rel, text))
        issues.extend(_check_runtime_rules(rel, text))
        if rel.endswith(".py"):
            issues.extend(_check_symtable(full, text))
    return issues


def _staged_files(repo: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        cwd=repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true", help="Check git staged files")
    parser.add_argument("files", nargs="*", help="Relative file paths to check")
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    targets = _staged_files(repo) if args.staged else list(args.files)
    if not targets:
        print("repo_guard: no files to check")
        return 0
    issues = check_files(repo, targets)
    if issues:
        print("repo_guard FAILED:", file=sys.stderr)
        for item in issues:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print(f"repo_guard OK ({len(targets)} files checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
