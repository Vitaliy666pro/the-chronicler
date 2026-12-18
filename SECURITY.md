# Security notes

- Keys are read only from environment variables or the local, git-ignored `.env`;
  `.env.example` contains empty placeholders. No credentials are committed.
- The local FastAPI app has no authentication, rate limit, Turnstile or daily budget.
  Bind it to localhost. Add an external gate before any public deployment.
- `query_dataset` accepts only one `SELECT`/`WITH` statement, opens DuckDB read-only,
  disables external access and locks the configuration; it also limits rows and time.

On 2026-12-18 the prepared tree was scanned with `detect-secrets 1.5.0
--all-files`. The scanner reported only false positives: the SHA-256 values in
`results/manifest.json` (high-entropy hex) and the four variable-name/test-placeholder
strings for `DEEPSEEK_API_KEY` and `VOYAGE_API_KEY`. After reviewing those lines, no
credential was found. The scan is a checkpoint, not a guarantee about future commits.
