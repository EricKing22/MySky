"""Automated repository hygiene tests delegating to `scripts/check_hygiene.py`."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_hygiene_module() -> Any:
    script_path = REPO_ROOT / "scripts" / "check_hygiene.py"
    spec = importlib.util.spec_from_file_location("mysky_check_hygiene", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_machine_specific_or_secret_leakage() -> None:
    hygiene = _load_hygiene_module()
    violations = hygiene.scan_directory(REPO_ROOT)
    assert not violations, "Repository hygiene violations found:\n" + "\n".join(violations)


def test_git_history_has_no_leakage() -> None:
    hygiene = _load_hygiene_module()
    violations = hygiene.scan_git_history(REPO_ROOT)
    assert not violations, "Git history hygiene violations found:\n" + "\n".join(violations)


def test_hygiene_scanner_catches_leakage_quoted_ports_and_never_echoes_secrets(
    tmp_path: pathlib.Path,
) -> None:
    hygiene = _load_hygiene_module()
    fake_tok = "sk-" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    fake_env_key = "MYSKY_GATEWAY_" + "AUTH_TOKEN"
    fake_ui_tok_key = "MYSKY_UI_" + "TOKEN"
    fake_port_key = "MYSKY_GATEWAY_" + "PORT"
    fake_url = "http://" + "198.51." + "100.10" + ":" + "9090"
    fake_cred_url = "https://" + "fixture:" + fake_tok + "@example.invalid" + ":" + "4567/v1"
    fake_path = "/" + "home" + "/alice/secret"

    (tmp_path / ".env").write_text(f"{fake_env_key}=demo\n", encoding="utf-8")
    (tmp_path / "sample.wav").write_bytes(b"RIFF\x00\x00\x00\x00")
    (tmp_path / "oversized.txt").write_text(
        "x" * (hygiene.MAX_TRACKED_FILE_BYTES + 16), encoding="utf-8"
    )
    # Test 3-digit custom ports (caught) alongside allowed template ports 80/443/8000.
    fake_port3_url = "http://" + "127.0.0.1" + ":" + "900/v1"
    (tmp_path / "bad.md").write_text(
        f"Connect to {fake_url} or {fake_path}\n"
        f"Custom port URL {fake_port3_url}\n"
        f"{fake_port_key}=900\n"
        f"{fake_port_key}=9090\n"
        f'{fake_port_key}="4567"\n'
        f"export {fake_port_key}='4568'\n"
        f"{fake_env_key}=supersecret123\n"
        f"{fake_ui_tok_key}=ui_secret_value_xyz\n"
        f"MYSKY_MODEL_BASE_URL={fake_cred_url}\n",
        encoding="utf-8",
    )
    (tmp_path / "ok.env.example").write_text(
        f'{fake_port_key}="8000"\n{fake_port_key}=8000\n{fake_port_key}=80\n{fake_port_key}=443\n',
        encoding="utf-8",
    )

    findings = hygiene.scan_directory(tmp_path)
    joined = "\n".join(findings)
    assert "[forbidden_env_file]" in joined
    assert "[forbidden_binary_or_media_ext]" in joined
    assert "[file_too_large]" in joined
    assert "[non_loopback_ipv4]" in joined
    assert joined.count("[non_template_service_port]") == 3
    assert joined.count("[non_template_port_assignment]") == 4
    assert joined.count("[non_empty_credential_assignment]") == 2
    assert "[hardcoded_secret_prefix]" in joined
    assert "[machine_user_home_path]" in joined
    assert "ok.env.example" not in joined
    # Diagnostic output must NEVER echo any secret or matched substring even on overlapping rules.
    assert fake_tok not in joined
    assert "supersecret123" not in joined
    assert "ui_secret_value_xyz" not in joined
    assert "example.invalid" not in joined


def test_git_history_scanner_catches_deleted_renamed_artifacts_and_commit_messages(
    tmp_path: pathlib.Path,
) -> None:
    hygiene = _load_hygiene_module()
    repo = tmp_path / "hist_repo"
    repo.mkdir()
    git = lambda *args: subprocess.run(  # noqa: E731
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    git("init", "-b", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")

    # Commit forbidden files, then rename them with identical content (same blob SHA).
    (repo / ".env").write_text("MYSKY_MAX_FPS=4.0\n", encoding="utf-8")
    (repo / "clip.wav").write_text("simulated audio header\n", encoding="utf-8")
    (repo / "big.txt").write_text("z" * (hygiene.MAX_TRACKED_FILE_BYTES + 32), encoding="utf-8")
    git("add", "-A")
    git("commit", "-m", "init with leaked artifacts")

    git("mv", ".env", ".env.example")
    git("mv", "clip.wav", "note.txt")
    (repo / "big.txt").unlink()
    git("add", "-A")
    leaked_ip = "198.51." + "100.42"
    git("commit", "-m", f"cleanup old host {leaked_ip}")

    # Working tree is clean, but historical scan must catch every renamed/deleted artifact and message.
    assert hygiene.scan_directory(repo) == []
    hist_joined = "\n".join(hygiene.scan_git_history(repo))
    assert "[forbidden_env_file]" in hist_joined
    assert "[forbidden_binary_or_media_ext]" in hist_joined
    assert "[file_too_large]" in hist_joined
    assert "[non_loopback_ipv4]" in hist_joined


def test_git_history_scanner_fails_closed_on_missing_objects_or_unreadable_log(
    tmp_path: pathlib.Path,
) -> None:
    from unittest.mock import patch

    hygiene = _load_hygiene_module()
    repo = tmp_path / "missing_repo"
    repo.mkdir()

    def git(*args: str, stdin: str | None = None) -> str:
        raw_out = subprocess.run(
            ["git", "-C", str(repo), *args],
            input=stdin.encode("utf-8") if stdin is not None else None,
            capture_output=True,
            check=True,
        ).stdout
        return raw_out.decode("utf-8", errors="replace").strip()

    git("init", "-b", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    unknown_oid = "a" * 40
    tree = git("mktree", "--missing", stdin=f"100644 blob {unknown_oid}\t.env\n")
    old = git("commit-tree", tree, stdin="historical missing blob")
    clean = git("mktree", stdin="")
    head = git("commit-tree", clean, "-p", old, stdin="clean current")
    git("update-ref", "refs/heads/main", head)

    missing_joined = "\n".join(hygiene.scan_git_history(repo))
    assert "[forbidden_env_file]" in missing_joined
    assert "[unreadable_git_object]" in missing_joined

    orig_run = subprocess.run

    def _fail_log(args: list[str], *a: Any, **kw: Any) -> Any:
        if "log" in args:
            return subprocess.CompletedProcess(args, 128, stdout="", stderr="")
        return orig_run(args, *a, **kw)

    with patch.object(hygiene.subprocess, "run", side_effect=_fail_log):
        err_violations = hygiene.scan_git_history(repo)
    assert any("[git_history_unreadable]" in v for v in err_violations)


def test_git_history_scanner_covers_detached_head_with_zero_named_refs(
    tmp_path: pathlib.Path,
) -> None:
    hygiene = _load_hygiene_module()
    origin = tmp_path / "origin_repo"
    detached = tmp_path / "detached_repo"
    origin.mkdir()
    detached.mkdir()

    def git(cwd: pathlib.Path, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(cwd), *args],
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()

    git(origin, "init", "-b", "main")
    git(origin, "config", "user.name", "Test")
    git(origin, "config", "user.email", "test@example.invalid")
    (origin / ".env").write_text("MYSKY_MAX_FPS=4.0\n", encoding="utf-8")
    git(origin, "add", "-f", ".env")
    leaked_ip = "198.51." + "100.77"
    git(origin, "commit", "-m", f"seed {leaked_ip}")
    git(origin, "mv", ".env", ".env.example")
    git(origin, "commit", "-m", "clean current tree")
    head_sha = git(origin, "rev-parse", "HEAD")

    git(detached, "init", "-b", "main")
    git(detached, "fetch", "--no-tags", str(origin), head_sha)
    git(detached, "checkout", "--detach", "FETCH_HEAD")
    assert git(detached, "for-each-ref") == ""

    joined = "\n".join(hygiene.scan_git_history(detached))
    assert "[forbidden_env_file]" in joined
    assert "[non_loopback_ipv4]" in joined


def test_git_history_scanner_catches_local_committer_identity_without_echoing_host(
    tmp_path: pathlib.Path,
) -> None:
    hygiene = _load_hygiene_module()
    repo = tmp_path / "id_repo"
    repo.mkdir()

    def git(*args: str, env: dict[str, str] | None = None) -> None:
        subprocess.run(
            ["git", "-C", str(repo), *args],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

    git("init", "-b", "main")
    (repo / "readme.txt").write_text("hello\n", encoding="utf-8")
    git("add", "readme.txt")
    bad_host = "sub.dev-laptop" + ".local"
    bad_env = {
        "PATH": "/usr/bin:/bin",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": f"user@{bad_host}",
    }
    git("commit", "-m", "clean message with local committer", env=bad_env)

    joined = "\n".join(hygiene.scan_git_history(repo))
    assert "[local_commit_identity]" in joined
    assert bad_host not in joined


def test_git_history_scanner_excludes_gh_pages_branch(tmp_path: pathlib.Path) -> None:
    hygiene = _load_hygiene_module()
    repo = tmp_path / "pages_repo"
    repo.mkdir()

    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-C", str(repo), *args],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

    git("init", "-b", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    (repo / "README.md").write_text("# MySky\n", encoding="utf-8")
    git("add", "README.md")
    git("commit", "-m", "clean main")

    # An orphan gh-pages deployment branch carrying demo media must not break main history hygiene.
    git("checkout", "--orphan", "gh-pages")
    git("rm", "-rf", ".")
    (repo / "demo.mp4").write_bytes(b"fake-mp4-bytes")
    git("add", "demo.mp4")
    git("commit", "-m", "publish static pages")
    git("checkout", "main")

    assert hygiene.scan_git_history(repo) == []


def test_git_history_scanner_still_scans_remote_only_nested_gh_pages_branch(
    tmp_path: pathlib.Path,
) -> None:
    hygiene = _load_hygiene_module()
    upstream = tmp_path / "upstream_repo"
    clone = tmp_path / "fresh_clone"
    upstream.mkdir()

    def git(cwd: pathlib.Path, *args: str) -> None:
        subprocess.run(
            ["git", "-C", str(cwd), *args],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

    git(upstream, "init", "-b", "main")
    git(upstream, "config", "user.name", "Test")
    git(upstream, "config", "user.email", "test@example.invalid")
    (upstream / "README.md").write_text("# MySky\n", encoding="utf-8")
    git(upstream, "add", "README.md")
    git(upstream, "commit", "-m", "clean main")

    # 1. Legitimate orphan gh-pages deployment branch.
    git(upstream, "checkout", "--orphan", "gh-pages")
    git(upstream, "rm", "-rf", ".")
    (upstream / "site-demo.mp4").write_bytes(b"fake-mp4-bytes")
    git(upstream, "add", "site-demo.mp4")
    git(upstream, "commit", "-m", "publish static pages")

    # 2. Regular feature branch branched from main whose name ends in `/gh-pages`.
    git(upstream, "checkout", "main")
    git(upstream, "checkout", "-b", "feat/gh-pages")
    fake_path = "/" + "home" + "/alice/secret"
    (upstream / "leaked.mp4").write_bytes(b"fake-feature-mp4")
    (upstream / "note.txt").write_text(f"path={fake_path}\n", encoding="utf-8")
    git(upstream, "add", "leaked.mp4", "note.txt")
    git(upstream, "commit", "-m", "add temporary artifacts on nested branch")
    (upstream / "leaked.mp4").unlink()
    (upstream / "note.txt").unlink()
    git(upstream, "add", "-A")
    git(upstream, "commit", "-m", "remove artifacts from tip")
    git(upstream, "checkout", "main")

    # Fresh clone checks out only `main`; `feat/gh-pages` exists solely as a remote-tracking ref.
    subprocess.run(
        ["git", "clone", "-q", str(upstream), str(clone)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    findings = "\n".join(hygiene.scan_git_history(clone))
    assert "[forbidden_binary_or_media_ext]" in findings
    assert "[machine_user_home_path]" in findings

    # Removing the remote-tracking feature branch leaves only `origin/gh-pages`, which is excluded.
    git(clone, "update-ref", "-d", "refs/remotes/origin/feat/gh-pages")
    assert hygiene.scan_git_history(clone) == []

    # Explicitly checking out `gh-pages` makes `HEAD` scan it instead of silently bypassing.
    git(clone, "checkout", "-q", "-b", "gh-pages", "refs/remotes/origin/gh-pages")
    checked_out_findings = "\n".join(hygiene.scan_git_history(clone))
    assert "[forbidden_binary_or_media_ext]" in checked_out_findings
