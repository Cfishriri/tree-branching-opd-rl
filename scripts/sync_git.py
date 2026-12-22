"""Versioned, secret-safe GitHub sync gate run before staging or launching experiments."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess
import sys

BJ = timezone(timedelta(hours=8), "Asia/Shanghai")
DEFAULT_REMOTE = "agentic-archive"
DEFAULT_MAX_MB = 5.0
WHITELIST = (
    "README.md",
    "AGENTS.md",
    "STATE.md",
    "error.md",
    ".gitignore",
    "requirements.txt",
    "requirements-server.txt",
    "w2s",
    "scripts",
    "tests",
    "docs",
    "colab",
    "reports",
    "monitor",
    "colab_hub",
)
FORBIDDEN_SUFFIXES = (
    ".clixml",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".pt",
    ".pth",
    ".safetensors",
    ".bin",
    ".ckpt",
    ".whl",
)
FORBIDDEN_NAMES = ("servers.json", ".env", "id_rsa", "id_ed25519")
SECRET_PATTERNS = (
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("github_token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("api_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("inline_password", re.compile(r"""(?i)\bpassword\s*[:=]\s*['"][^'"\s]{8,}['"]""")),
    ("seetacloud_secret", re.compile(r"9vq8rWm1w6wV7m8")),
)


def run_git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {detail}")
    return proc


def repo_root() -> Path:
    proc = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return Path(proc.stdout.strip())


def scan_paths_and_diff(repo: Path, paths: list[str], diff_text: str, max_bytes: int) -> list[str]:
    issues: list[str] = []
    for rel in paths:
        norm = rel.replace("\\", "/")
        name = Path(norm).name.lower()
        if name in FORBIDDEN_NAMES or any(name.endswith(sfx) for sfx in FORBIDDEN_SUFFIXES):
            issues.append(f"forbidden file: {norm}")
            continue
        full = repo / norm
        if full.is_file():
            size = full.stat().st_size
            if size > max_bytes:
                issues.append(f"file exceeds {max_bytes / (1024 * 1024):.1f} MB: {norm} ({size / (1024 * 1024):.2f} MB)")
    current_file = "<unknown>"
    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:].strip()
            continue
        if not line.startswith("+") or line.startswith("+++"):
            continue
        if current_file == "scripts/sync_git.py":
            continue
        added = line[1:]
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(added):
                issues.append(f"secret pattern ({label}) detected in {current_file}")
                break
    return issues


def check_staged(repo: Path, max_bytes: int) -> list[str]:
    names = [
        line.strip()
        for line in run_git(repo, "diff", "--cached", "--name-only", "--diff-filter=ACMR").stdout.splitlines()
        if line.strip()
    ]
    diff_text = run_git(repo, "diff", "--cached", "--unified=0").stdout
    issues = scan_paths_and_diff(repo, names, diff_text, max_bytes)
    guard_path = repo / "scripts" / "repo_guard.py"
    if names and guard_path.is_file():
        if str(guard_path.parent) not in sys.path:
            sys.path.insert(0, str(guard_path.parent))
        import repo_guard
        issues.extend(repo_guard.check_files(repo, names))
    return issues


def check_unpushed_commits(repo: Path, remote: str, branch: str, max_bytes: int) -> list[str]:
    upstream = f"{remote}/{branch}"
    has_upstream = run_git(repo, "rev-parse", "--verify", upstream, check=False).returncode == 0
    rev_range = f"{upstream}..HEAD" if has_upstream else "HEAD"
    names = [
        line.strip()
        for line in run_git(repo, "diff", "--name-only", "--diff-filter=ACMR", rev_range).stdout.splitlines()
        if line.strip()
    ]
    diff_text = run_git(repo, "diff", "--unified=0", rev_range).stdout
    return scan_paths_and_diff(repo, names, diff_text, max_bytes)


def stage_whitelist(repo: Path) -> list[str]:
    targets = [item for item in WHITELIST if (repo / item).exists()]
    if targets:
        run_git(repo, "add", "--", *targets)
    return [
        line.strip()
        for line in run_git(repo, "diff", "--cached", "--name-only").stdout.splitlines()
        if line.strip()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", help="Experiment version tag, e.g. V6, ADOPD-V6, MuSiQue-V2")
    parser.add_argument("--msg", help="Short change summary for the commit message")
    parser.add_argument("--remote", default=DEFAULT_REMOTE, help="Git remote name")
    parser.add_argument("--max-mb", type=float, default=DEFAULT_MAX_MB, help="Max file size allowed (MB)")
    parser.add_argument("--check-only", action="store_true", help="Run secret/size safety scan only (no commit/push)")
    parser.add_argument("--no-push", action="store_true", help="Commit locally without pushing")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON result")
    args = parser.parse_args()

    repo = repo_root()
    branch = run_git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    max_bytes = int(args.max_mb * 1024 * 1024)

    if args.check_only:
        issues = check_staged(repo, max_bytes) + check_unpushed_commits(repo, args.remote, branch, max_bytes)
        if issues:
            for item in sorted(set(issues)):
                print(f"[BLOCKED] {item}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps({"ok": True, "branch": branch, "commit": run_git(repo, "rev-parse", "HEAD").stdout.strip()}))
        else:
            print(f"[OK] Safety check passed on {branch}")
        return 0

    if not args.version or not args.msg:
        parser.error("--version and --msg are required unless --check-only is set")

    version = args.version.strip()
    summary = args.msg.strip()
    staged = stage_whitelist(repo)
    issues = check_staged(repo, max_bytes)
    if issues:
        run_git(repo, "reset", "HEAD", "--", *staged, check=False)
        for item in sorted(set(issues)):
            print(f"[BLOCKED] {item}", file=sys.stderr)
        return 2

    committed = False
    commit_msg = None
    if staged:
        stamp = datetime.now(BJ).strftime("%Y-%m-%d %H:%M CST")
        commit_msg = f"exp({version}): {summary} [{stamp}]"
        run_git(repo, "commit", "-m", commit_msg)
        committed = True

    post_issues = check_unpushed_commits(repo, args.remote, branch, max_bytes)
    if post_issues:
        for item in sorted(set(post_issues)):
            print(f"[BLOCKED] {item}", file=sys.stderr)
        return 2

    pushed = False
    if not args.no_push:
        run_git(repo, "push", args.remote, f"HEAD:{branch}")
        pushed = True

    sha = run_git(repo, "rev-parse", "HEAD").stdout.strip()
    result = {
        "ok": True,
        "version": version,
        "branch": branch,
        "remote": args.remote,
        "committed": committed,
        "pushed": pushed,
        "files_staged": len(staged),
        "commit_message": commit_msg,
        "git_commit_sha": sha,
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        status = "committed & pushed" if (committed and pushed) else ("pushed existing HEAD" if pushed else "committed locally")
        print(f"[OK] {status} -> {args.remote}/{branch}")
        if commit_msg:
            print(f"COMMIT_MSG={commit_msg}")
        print(f"GIT_COMMIT_SHA={sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
