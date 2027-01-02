# Contributing to A-PAT

Create a focused branch from the latest `main`. Describe the problem, expected behavior and verification steps in the pull request. For interface changes, describe what you checked in a browser. Use synthetic inputs and keep private uploads, model weights, credentials and generated reports outside the commit.

## Local checks

Use Python 3.12, uv and Node.js. These checks use a separate environment so they leave the installed inference dependencies alone.

```powershell
$env:UV_PROJECT_ENVIRONMENT = Join-Path $env:TEMP "apat-checks"
uv sync --locked --only-group checks
uv run --locked --only-group checks ruff check app tests/test_ingestion.py
uv run --locked --only-group checks python -m unittest discover -s tests -p test_ingestion.py -v
python -m compileall -q app
node --check app/script.js
Remove-Item Env:UV_PROJECT_ENVIRONMENT
```

When changing dependencies, edit `pyproject.toml`, regenerate `uv.lock` with `uv lock` and review the resolved versions. Check `git diff --cached --stat` before committing. Open a pull request against `main` and check the workflow results before merging.
