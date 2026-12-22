## Summary

<!-- Briefly describe what this PR changes and why. -->

## Related Issue

<!-- Link any related issue, e.g. Fixes #123 -->

## Checklist

- [ ] Code follows the repository architecture and keeps `SafetyGuard` local-only
- [ ] No hardcoded IPs, personal paths, credentials, `.env` files, or binary/media weights
- [ ] `ruff check .`, `ruff format --check .`, and `mypy src` pass
- [ ] `python scripts/check_hygiene.py --all` passes
- [ ] `pytest` and (if touching `desktop/`) `npm test && npm run typecheck && npm run build:web` pass
