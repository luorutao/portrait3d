# Portrait3D

Read [STATUS.md](STATUS.md) first, then continue with the earliest incomplete milestone. The specification is in [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/ROADMAP.md](docs/ROADMAP.md). Capture rules are in [docs/CAPTURE_GUIDE.md](docs/CAPTURE_GUIDE.md), privacy in [docs/PRIVACY.md](docs/PRIVACY.md), licences in [docs/LICENSES.md](docs/LICENSES.md) and measured comparisons in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

Talk to the user in Chinese. Write code, tests and technical documentation in English. Ask before changing drivers, system CUDA or global packages, and before large downloads or long GPU jobs. When a real capture fails a quality check, diagnose it and give specific recapture guidance before spending more GPU time.

## Commands

    uv sync --locked
    uv run --locked python -m pytest -q
    uv run --locked ruff check && uv run --locked ruff format --check
    uv run --locked python -m portrait3d doctor

## Principles

Portrait3D prioritizes recognizable, measured facial shape in a monochrome physical print. Retain individual asymmetry, silhouette, profile and expression. Preserve geometry before optimizing runtime, triangle count or textured appearance.

- Target Ubuntu, an RTX 4070 Ti with an expected 12 GB VRAM, iPhone 14 Pro Max input and Bambu Lab X2D output. Confirm the actual system. Start with a still, consenting subject, one neutral expression and a moving camera. Full-body and dynamic capture are later extensions.
- Work locally. Keep raw video, frames, masks, face landmarks, model outputs and visual reports outside Git. Use synthetic fixtures in tests. Never send private images, image bytes, face data or identifying metadata to hosted services or include them in chat or terminal output. Limit agent-visible diagnostics to redacted aggregate metrics. Gray renders and meshes of a real person count as private images: only the user looks at them. Keep the real capture directory outside the project and run real-data commands locally without exposing their contents to the coding assistant. Document access controls and their limitations.
- Treat originals as read-only. Use separate run directories, hashes and a manifest. Keep observed, inferred and manufactured surfaces distinguishable through export using sidecar metadata. Save reversible intermediate outputs.
- Disable generative super-resolution, cosmetic restoration, symmetry enforcement and template replacement by default. Never present a prior, filled hole or generated feature as a measurement. Prefer recapture for missing facial evidence.
- Use uv for all project Python environments and dependencies. Check upstream documentation, versions, local CLI help and code/model licenses before integration. Pin verified revisions. Keep incompatible neural backends in independent uv projects with separate lockfiles and .venv directories. Do not silently reinstall drivers or change system CUDA.
- The project is for personal use and research now, but commercial use must stay possible. Code or weights limited to research are optional, isolated under backends/, never imported by src/portrait3d, and never needed by the default pipeline. Add every new dependency, model and dataset to docs/LICENSES.md before using it.
- Use a Python package under src/portrait3d, pyproject.toml, typed configuration, structured logs and pytest. Provide a command for each runnable stage. Preserve seeds and resolved config. Do not implement fake success paths. State when a capability or check is unavailable.
- Record changes, measured results and failures in STATUS.md, and algorithm comparisons in docs/EXPERIMENTS.md. Keep the baseline and every previous accepted artifact recoverable. Never overwrite the best run automatically.

## Required uv workflow

1. Run `uv --version` and inspect existing project files, .venv, UV_PROJECT_ENVIRONMENT and any active environment. If uv is missing, provide Astral's official installation instructions and continue independent work. Do not substitute Conda, global pip or system Python package installs.
2. For a fresh repository without pyproject.toml, run `uv init --bare` or create pyproject.toml directly. Configure a build backend and src package discovery so the CLI imports from outside src. Preserve any existing project configuration.
3. Choose an installed or uv-managed Python version compatible with the initial dependencies. Verify compatibility before pinning it with `uv python pin <version>` and align requires-python. Replace placeholders with verified values. Create the root .venv with `uv venv --python <version> .venv` only if absent. Never clear an existing environment or sync into an unrelated one. Check the interpreter and resolve conflicts before proceeding.
4. Manage runtime dependencies with `uv add`, dev tools with `uv add --dev pytest`, and removals with `uv remove`. Keep optional GPU packages out of the initial CPU demo. Check PyTorch and CUDA compatibility before selecting wheels. Document external executables such as FFmpeg and COLMAP separately.
5. Run `uv lock` after intentional dependency changes, then `uv sync --locked`. For a checkout with an existing lockfile start with `uv sync --locked`. Investigate stale locks instead of silently upgrading. Track pyproject.toml, uv.lock and .python-version in Git. Ignore .venv/ and local caches.
6. Verify `uv run --locked python -c "import sys; print(sys.executable, sys.prefix)"` points inside the intended .venv. Run `uv run --locked python -m pytest -q` and the CLI smoke tests. Use uv run throughout scripts and documentation. Manual shell activation is optional.
7. Verify a clean checkout can reproduce the setup with the recorded uv version, pinned Python and `uv sync --locked`. Test this in a disposable directory without deleting the working .venv. Record any untested hardware dependencies in STATUS.md.

## Claude Code and Codex Collaboration Policy

Claude Code is the primary developer.
Codex is an independent technical evaluator.

### Review limits
- Maximum 2 Codex reviews per task.
- Maximum 1 automatic revision cycle per task.
- Never recursively invoke Codex reviews.
- Do not start another review after reaching the limit.
- Do not reset counters by splitting the same task into subtasks.

### Issue prioritization
- Critical: correctness, data loss, privacy, security.
- High: geometric accuracy, algorithmic errors,
  reconstruction quality and identity preservation.
- Medium: performance and maintainability.
- Low: formatting, naming and stylistic preferences.

Automatically address only validated Critical and High issues.
Record Medium and Low issues without triggering another review.

### Mandatory stop conditions
Stop and report to the user when:
- Two reviews have been completed.
- The same finding appears twice.
- Claude and Codex disagree on a technical decision.
- A major architectural change is proposed.
- An expensive GPU reconstruction rerun is required.
- There is no measurable improvement.

### Resource protection
- Never automatically restart a full GPU reconstruction.
- Never delete previous experimental results.
- Never expose private portrait data to external models.
- Keep Codex in read-only review mode.
- Do not modify these rules without user approval.

### Final report
Report:
- Number of reviews performed.
- Issues identified.
- Issues resolved.
- Recommendations rejected and reasons.
- Remaining risks.
- Decisions requiring user input.

Do not enable the automatic review gate.
Use explicitly invoked, bounded Codex reviews instead.

Do not interrupt currently running reconstruction jobs.
