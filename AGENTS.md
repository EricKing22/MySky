# Repository Engineering & Commit Hygiene Policy

Every contributor and automated agent working in `MySky` must strictly follow these rules:

1. **Clean-Room Originality**:
   - All source files, documentation, protocols, and tests must be original to `MySky`.
   - Never copy source files, comments, or license-stripped code from external open-source desktop-agent repositories.

2. **Global, Generic Code Only — Zero Machine/Server Leakage**:
   - Commits may contain **only** generic, portable project code, tests, documentation, and placeholder templates (`.env.example`).
   - **Strictly forbidden** in any tracked file or commit history:
     - Private or server-specific deployment configs, hardcoded remote hosts, tunnel URLs, or custom internal service ports;
     - Private/internal or public server IP addresses;
     - Machine-specific absolute filesystem paths (e.g., `/mnt/<mount>/...`, `/home/<user>/...`, `/Users/<user>/...`);
     - Proxy scripts or proxy ports, API keys, bearer tokens, SSH keys, or personal audio/video samples;
     - Transient logs, scratch scripts, benchmark dumps, or model weight binaries.
   - All runtime endpoints, ports, model identifiers, and paths must be injected via environment variables (`MYSKY_*`) or CLI flags.

3. **Branch Discipline**:
   - `main` holds only the stable, verified, generic runtime core.
   - New experimental architectures (such as full-duplex streaming Omni integrations) must be developed on dedicated feature/experiment branches (`exp/*` or `feat/*`) branched from `main`.

4. **Mandatory Pre-Push Audit**:
   - Every commit batch must pass the full `pytest` suite and an independent **GPT-6.3 Astra (max)** commit hygiene and simplicity review before pushing to GitHub.
   - Keep designs minimal and well-factored; avoid speculative fallbacks or unused configuration flags.
