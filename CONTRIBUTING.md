# Contributing to DraftForge

## Commit Standards

All commits must follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <subject>
```

**Types:**
- `feat`: New feature or phase
- `fix`: Bug fix
- `perf`: Performance improvement
- `test`: Test additions or fixes
- `docs`: Documentation or phase notes
- `refactor`: Code refactoring without behavioral change
- `bench`: Benchmark changes
- `ci`: CI/CD pipeline changes

**Subject:**
- Imperative mood ("add" not "added")
- No period at end
- ≤72 characters
- Lowercase

## Code Quality

All code must pass:

```bash
# Formatting
ruff format .

# Linting
ruff check .

# Type checking
mypy train ablate serve eval release data

# Testing (≥60% coverage)
pytest tests/ --cov-fail-under=60
```

## Pull Request Process

1. **Branch:** Create from `main` with name `phase-N/description` (e.g., `phase-2/data-pipeline`)
2. **Commits:** Atomic, conventional format
3. **Tests:** All new code must have tests
4. **Coverage:** Do not decrease coverage
5. **CI:** All workflows must pass (lint, type, test, conventional-commits)
6. **Description:** Clear problem, approach, tradeoffs

## Code Style

- Python 3.12+
- Type hints required on public APIs
- Minimal docstrings (one-line unless complex)
- No `TODO` comments without issue reference
- Pydantic v2 for configs

## Testing

Tests should cover:
- Core data pipeline logic
- Training configuration validation
- Integration points (vLLM/SGLang)
- Ablation setup

Use `pytest` fixtures for common setup. GPU-intensive tests marked with `@pytest.mark.slow`.
Coverage floor:
- Core modules (`train/`, `ablate/`, `serve/`, `eval/`, `release/`, `data/`): ≥75%
- New modules: ≥75% (pin the public API shape with at least 3 tests)

## Hardware

- Local development: CPU tests pass without GPU
- Full training/eval: RunPod H100 spot ($30-50/hr)
- All results committed to `results/` with hardware metadata

## Release

Releases follow [semantic versioning](https://semver.org/). Use an annotated
`vMAJOR.MINOR.PATCH` tag and sign it when possible. Keep ordinary changes under
`Unreleased` until preparing a versioned release. Branch and PR checks use
the most recent published tag to validate the released snapshot, so routine
development on `main` can continue between releases.

1. Prepare the versioned changelog entry and matching versions in
   `pyproject.toml` and `CITATION.cff`. Merge the reviewed release commit into
   `main`. Create the tag for that commit and push it to the canonical
   repository.
2. From a clean, full checkout of that tag, run
   `python -m release.provenance --tag vX.Y.Z` with the release version and
   run `make audit`. The peeled tag must
   equal the checkout's commit, the changelog and package/citation versions
   must match the tag, and the tagged commit must be reachable from the
   canonical remote's `main`. Verify the tag identity against the tag
   advertised by the canonical remote. Check the tagged audit before
   publishing a GitHub release.
3. Open a draft in GitHub Releases using the existing verified tag. Review
   the release notes against the changelog and attach only reviewed artifacts
   for that version. Keep demo, placeholder, and unmeasured status explicit.
   Publish after the tagged audit passes and the draft is ready. A Git tag
   and a published GitHub release are separate steps.
4. Preserve published tags. Correct a released mistake with a new version
   and tag, and link the correction in the release notes.

CI validates tag pushes and GitHub release publications. The release-drafter
configuration is a notes template. Publishing a GitHub release and uploading
any Hugging Face or PyPI artifacts are manual steps.

## Phases

Follow the 6-week phase plan in project CLAUDE.md:
- W1: Data pipeline
- W2-3: Training
- W4-5: Integration + profiling
- W6: Analysis + HF release

## Questions?

Open an issue or discussion on GitHub.
