#!/usr/bin/env python3
"""Repository hygiene gate shared by pre-commit, CI, and pytest.

Enforces MySky's global-code-only policy across working trees, staged index blobs,
and full reachable git history (every historical path across renames/deletes,
blob sizes, binary files, commit messages, and text rules). History scanning runs
in O(1) git subprocesses and fails closed whenever git history or blob objects are
missing or unreadable. Diagnostics report only rule label, source, and line number
so sensitive values are never echoed in logs.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
MAX_TRACKED_FILE_BYTES = 512 * 1024
_ZERO_OID = "0" * 40
_LOCAL_IDENTITY_EMAIL_RE = re.compile(
    r"@(?:[a-z0-9-]+\.)*(?:local|localhost|localdomain|internal|lan)$",
    re.IGNORECASE,
)
_EXCLUDED_PAGES_REMOTE_REF_RE = re.compile(r"^refs/remotes/[^/]+/gh-pages$")

FORBIDDEN_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pem",
        ".key",
        ".p12",
        ".wav",
        ".mp3",
        ".m4a",
        ".flac",
        ".ogg",
        ".mp4",
        ".mov",
        ".avi",
        ".mkv",
        ".safetensors",
        ".onnx",
        ".pt",
        ".pth",
        ".ckpt",
        ".bin",
        ".log",
    }
)

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "non_loopback_ipv4",
        re.compile(
            r"\b(?!127\.0\.0\.1\b|0\.0\.0\.0\b)"
            r"(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
        ),
    ),
    ("machine_user_home_path", re.compile(r"/(?:home|Users)/[a-zA-Z0-9._-]+/")),
    ("server_mount_path", re.compile(r"/(?:data|mnt)/[a-zA-Z0-9._-]+/")),
    (
        "hardcoded_secret_prefix",
        re.compile(
            r"\b(?:sk-[a-zA-Z0-9]{20,}|ghp_[a-zA-Z0-9]{20,}|gho_[a-zA-Z0-9]{20,}|hf_[a-zA-Z0-9]{20,})\b"
        ),
    ),
    (
        "ephemeral_tunnel_domain",
        re.compile(r"trycloudflare\.com|localhost\.run|ngrok-free\.app|ngrok\.io", re.IGNORECASE),
    ),
    (
        "non_template_service_port",
        re.compile(r"(?:https?|wss?)://[^/\s]+:(?!8000\b|80\b|443\b)\d{1,5}\b"),
    ),
    (
        "non_template_port_assignment",
        re.compile(
            r"\bMYSKY_[A-Z0-9_]*PORT\s*=\s*(?P<q>['\"]?)"
            r"(?!8000(?P=q)(?:[\s#,);]|$)|80(?P=q)(?:[\s#,);]|$)|443(?P=q)(?:[\s#,);]|$))"
            r"\d{1,5}(?P=q)(?=[\s#,);]|$)"
        ),
    ),
    (
        "non_empty_credential_assignment",
        re.compile(
            r"\bMYSKY_[A-Z0-9_]*(?:API_KEY|TOKEN|SECRET|PASSWORD)\s*=\s*['\"]?[^\s'\"#]{3,}"
        ),
    ),
]


def _is_self_rule_line(rel_posix: str, line: str) -> bool:
    """Allow regex definitions and doc comments inside this hygiene checker itself."""
    if rel_posix != "scripts/check_hygiene.py":
        return False
    stripped = line.strip()
    return stripped.startswith("#") or "re.compile(" in stripped or 'r"' in stripped


def check_filename(rel: pathlib.Path) -> str | None:
    name = rel.name
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return f"{rel.as_posix()}: [forbidden_env_file] local .env files must not be committed"
    if rel.suffix.lower() in FORBIDDEN_EXTENSIONS:
        return (
            f"{rel.as_posix()}: [forbidden_binary_or_media_ext] "
            f"extension {rel.suffix!r} is disallowed"
        )
    return None


def scan_text(source_label: str, text: str, *, rel_posix: str = "") -> list[str]:
    """Scan multi-line text against hygiene rules; emit only rule, source, and line number."""
    violations: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if rel_posix and _is_self_rule_line(rel_posix, line):
            continue
        for label, pat in FORBIDDEN_PATTERNS:
            if pat.search(line):
                violations.append(f"{source_label}:{lineno}: [{label}] policy violation")
    return violations


def scan_bytes(rel: pathlib.Path, raw: bytes, *, prefix: str = "") -> list[str]:
    """Check one file's name, size, binary status, and text contents."""
    rel_posix = rel.as_posix()
    label = f"{prefix}{rel_posix}"
    violations: list[str] = []
    fname_err = check_filename(rel)
    if fname_err:
        violations.append(f"{prefix}{fname_err}")
        return violations
    if len(raw) > MAX_TRACKED_FILE_BYTES:
        violations.append(
            f"{label}: [file_too_large] {len(raw)} bytes exceeds limit ({MAX_TRACKED_FILE_BYTES})"
        )
        return violations
    if b"\x00" in raw:
        violations.append(f"{label}: [binary_file] NUL byte found in tracked file")
        return violations

    text = raw.decode("utf-8", errors="ignore")
    violations.extend(scan_text(label, text, rel_posix=rel_posix))
    return violations


def list_repo_files(root: pathlib.Path) -> list[pathlib.Path]:
    """List git-tracked files when inside a git repo, else walk non-ignored workspace files."""
    if (root / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return [
                root / rel.decode("utf-8")
                for rel in proc.stdout.split(b"\x00")
                if rel and (root / rel.decode("utf-8")).is_file()
            ]
    skip_dirs = {
        ".git",
        ".venv",
        "venv",
        ".pytest_cache",
        "__pycache__",
        "build",
        "dist",
        ".mypy_cache",
        ".ruff_cache",
    }
    return [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file() and not any(part in skip_dirs for part in path.parts)
    ]


def scan_directory(root: pathlib.Path) -> list[str]:
    violations: list[str] = []
    for fpath in list_repo_files(root):
        rel = fpath.relative_to(root)
        violations.extend(scan_bytes(rel, fpath.read_bytes()))
    return violations


def scan_staged(root: pathlib.Path) -> list[str]:
    """Inspect only git-staged files (reads exact index blobs via `git show :path`)."""
    proc = subprocess.run(
        ["git", "-C", str(root), "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    violations: list[str] = []
    for raw_rel in proc.stdout.split(b"\x00"):
        if not raw_rel:
            continue
        rel_str = raw_rel.decode("utf-8")
        blob = subprocess.run(
            ["git", "-C", str(root), "show", f":{rel_str}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
        ).stdout
        violations.extend(scan_bytes(pathlib.Path(rel_str), blob))
    return violations


def _collect_history_blob_paths(
    root: pathlib.Path, rev_args: list[str]
) -> tuple[dict[str, set[str]], list[str]]:
    """Collect every historical `(blob_oid, path)` pair across all reachable commits in 1 git call.

    Using `--raw --no-renames --no-abbrev -z` splits content-preserving renames into explicit
    delete + add records so forbidden historical names (e.g. `.env -> .env.example`) are always
    observed while scaling in O(1) subprocesses regardless of commit count.
    """
    raw_proc = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "log",
            *rev_args,
            "-m",
            "--root",
            "--raw",
            "--no-renames",
            "--no-abbrev",
            "--format=",
            "-z",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if raw_proc.returncode != 0:
        return {}, [
            f"git-history: [git_history_unreadable] git log --raw failed (exit {raw_proc.returncode})"
        ]

    blob_paths: dict[str, set[str]] = {}
    tokens = raw_proc.stdout.split(b"\x00")
    idx = 0
    while idx < len(tokens):
        meta = tokens[idx].lstrip(b"\n")
        idx += 1
        if not meta:
            continue
        if not meta.startswith(b":") or idx >= len(tokens):
            continue
        path_str = tokens[idx].decode("utf-8", errors="replace")
        idx += 1
        parts = meta[1:].decode("utf-8", errors="ignore").split()
        if len(parts) < 5:
            continue
        old_mode, new_mode, old_oid, new_oid = parts[0], parts[1], parts[2], parts[3]
        for mode, oid in ((old_mode, old_oid), (new_mode, new_oid)):
            if oid != _ZERO_OID and mode.startswith(("100", "120")):
                blob_paths.setdefault(oid, set()).add(path_str)
    return blob_paths, []


def scan_git_history(root: pathlib.Path) -> list[str]:
    """Inspect reachable commit messages, historical paths, and blobs; fail closed on missing data."""
    if not (root / ".git").exists():
        return []
    violations: list[str] = []

    # Resolve all named refs plus HEAD (covers detached-HEAD checkouts with zero named refs,
    # while distinguishing a brand-new empty repo from unreadable/corrupted git metadata).
    refs_proc = subprocess.run(
        ["git", "-C", str(root), "show-ref", "--head"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if refs_proc.returncode == 1 and not refs_proc.stdout.strip() and not refs_proc.stderr.strip():
        return []
    if refs_proc.returncode != 0:
        return [
            f"git-history: [git_history_unreadable] git show-ref --head failed (exit {refs_proc.returncode})"
        ]
    ref_names = {
        parts[1]
        for line in refs_proc.stdout.splitlines()
        if len(parts := line.split(maxsplit=1)) == 2
    }
    # Exclude exact static-site deployment refs rather than globbing `refs/remotes/*/gh-pages`,
    # because Git's `--exclude` wildcard matches `/` and would skip refs like `origin/feat/gh-pages`.
    excluded_refs = sorted(
        ref
        for ref in ref_names
        if ref == "refs/heads/gh-pages" or _EXCLUDED_PAGES_REMOTE_REF_RE.fullmatch(ref)
    )
    rev_args = [*(f"--exclude={ref}" for ref in excluded_refs), "--all"]
    if "HEAD" in ref_names:
        rev_args.append("HEAD")

    # 1. Scan every reachable commit message and author/committer identity (fail closed if git log fails).
    msg_proc = subprocess.run(
        ["git", "-C", str(root), "log", *rev_args, "--format=%H%x1f%ae%x1f%ce%x1f%B%x1e"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if msg_proc.returncode != 0:
        return [
            f"git-history: [git_history_unreadable] git log failed (exit {msg_proc.returncode})"
        ]
    for record in msg_proc.stdout.split("\x1e"):
        parts = record.split("\x1f", 3)
        if len(parts) < 4:
            continue
        sha, author_email, committer_email, body = parts
        sha = sha.strip()
        if not sha:
            continue
        for role, email in (
            ("author", author_email.strip()),
            ("committer", committer_email.strip()),
        ):
            if not email or _LOCAL_IDENTITY_EMAIL_RE.search(email):
                violations.append(
                    f"git-commit-identity:{sha[:8]}:{role}: [local_commit_identity] policy violation"
                )
        violations.extend(scan_text(f"git-commit-msg:{sha[:8]}", body))

    # 2. Enumerate every historical (blob_oid, path) pair in one subprocess.
    blob_paths, collect_errors = _collect_history_blob_paths(root, rev_args)
    violations.extend(collect_errors)
    if not blob_paths:
        return violations

    # 3. Check ALL historical filenames first (even if underlying blob objects are missing).
    valid_paths_by_oid: dict[str, list[str]] = {}
    for oid, paths in blob_paths.items():
        valid_paths: list[str] = []
        for path_str in sorted(paths):
            fname_err = check_filename(pathlib.Path(path_str))
            if fname_err:
                violations.append(f"git-history:{oid[:8]}:{fname_err}")
            else:
                valid_paths.append(path_str)
        if valid_paths:
            valid_paths_by_oid[oid] = valid_paths

    # 4. Batch-verify every historical blob object exists and inspect sizes (fail closed if missing).
    all_oids = list(blob_paths.keys())
    meta_proc = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "cat-file",
            "--batch-check=%(objectname) %(objecttype) %(objectsize)",
        ],
        input="\n".join(all_oids) + "\n",
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    if meta_proc.returncode != 0:
        violations.append(
            f"git-history: [unreadable_git_object] git cat-file --batch-check failed (exit {meta_proc.returncode})"
        )
        return violations

    blob_sizes: dict[str, int] = {}
    for line in meta_proc.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] == "blob" and parts[2].isdigit():
            blob_sizes[parts[0]] = int(parts[2])

    content_targets: list[tuple[str, pathlib.Path]] = []
    for oid in all_oids:
        rep_all = sorted(blob_paths[oid])[0]
        if oid not in blob_sizes:
            violations.append(
                f"git-history:{oid[:8]}:{rep_all}: [unreadable_git_object] "
                "historical blob object is missing or unreadable"
            )
            continue
        valid_paths = valid_paths_by_oid.get(oid)
        if not valid_paths:
            continue
        # Prefer any non-self path so renaming scripts/check_hygiene.py cannot bypass rule scanning.
        non_self = [p for p in valid_paths if p != "scripts/check_hygiene.py"]
        rep_path = non_self[0] if non_self else valid_paths[0]
        size = blob_sizes[oid]
        if size > MAX_TRACKED_FILE_BYTES:
            violations.append(
                f"git-history:{oid[:8]}:{rep_path}: [file_too_large] "
                f"{size} bytes exceeds limit ({MAX_TRACKED_FILE_BYTES})"
            )
            continue
        content_targets.append((oid, pathlib.Path(rep_path)))

    if not content_targets:
        return violations

    batch_input = ("\n".join(oid for oid, _ in content_targets) + "\n").encode("ascii")
    batch_proc = subprocess.run(
        ["git", "-C", str(root), "cat-file", "--batch"],
        input=batch_input,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if batch_proc.returncode != 0:
        violations.append(
            f"git-history: [unreadable_git_object] git cat-file --batch failed (exit {batch_proc.returncode})"
        )
        return violations

    raw_batch = batch_proc.stdout
    pos = 0
    target_map = dict(content_targets)
    scanned_oids: set[str] = set()
    while pos < len(raw_batch):
        nl = raw_batch.index(b"\n", pos)
        header = raw_batch[pos:nl].decode("utf-8", errors="ignore").split()
        pos = nl + 1
        if len(header) < 3 or header[1] != "blob" or not header[2].isdigit():
            bad_oid = header[0] if header else "unknown"
            violations.append(
                f"git-history:{bad_oid[:8]}: [unreadable_git_object] unreadable historical blob header"
            )
            continue
        oid = header[0]
        size = int(header[2])
        blob = raw_batch[pos : pos + size]
        pos += size + 1
        rel = target_map.get(oid)
        if rel is not None:
            scanned_oids.add(oid)
            violations.extend(scan_bytes(rel, blob, prefix=f"git-history:{oid[:8]}:"))

    for oid, rel in content_targets:
        if oid not in scanned_oids:
            violations.append(
                f"git-history:{oid[:8]}:{rel.as_posix()}: [unreadable_git_object] "
                "historical blob missing from cat-file batch output"
            )

    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MySky repository hygiene scanner")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--staged", action="store_true", help="Scan staged git index files only")
    group.add_argument("--all", action="store_true", help="Scan all tracked files and git history")
    parser.add_argument("--dir", type=pathlib.Path, default=REPO_ROOT, help="Repository directory")
    args = parser.parse_args(argv)

    root = args.dir.resolve()
    violations: list[str] = []
    if args.staged:
        violations.extend(scan_staged(root))
    else:
        violations.extend(scan_directory(root))
        if args.all:
            violations.extend(scan_git_history(root))

    if violations:
        print("MySky hygiene check FAILED:", file=sys.stderr)
        for item in violations:
            print(f"  - {item}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
