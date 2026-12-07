"""Exercise release provenance using local Git repositories."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from release.provenance import event_tag, verify_release

OLD_TAG = "v1.9.0"
NEW_TAG = "v1.10.0"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _write_release(repo: Path, version: str, changelog: str) -> None:
    (repo / "pyproject.toml").write_text(
        f'[project]\nname = "draftforge"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    (repo / "CITATION.cff").write_text(
        f'cff-version: 1.2.0\nversion: "{version}"\n',
        encoding="utf-8",
    )
    (repo / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
    _git(repo, "add", "pyproject.toml", "CITATION.cff", "CHANGELOG.md")
    _git(repo, "commit", "-m", f"Release {version}")


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "--bare", "--initial-branch=main", str(origin))

    work = tmp_path / "draftforge"
    work.mkdir()
    _git(work, "init", "--initial-branch=main")
    _git(work, "config", "user.name", "Release Test")
    _git(work, "config", "user.email", "release-test@example.invalid")
    _git(work, "remote", "add", "origin", str(origin))

    old_entry = "## [1.9.0] - 2026-12-01\n"
    _write_release(work, "1.9.0", old_entry)
    _git(work, "tag", "-a", OLD_TAG, "-m", f"Release {OLD_TAG}")
    _write_release(work, "1.10.0", "## [Unreleased]\n\n## [1.10.0] — 2026-12-03\n" + old_entry)
    _git(work, "tag", "-a", NEW_TAG, "-m", f"Release {NEW_TAG}")

    (work / "README.md").write_text("An ordinary change after the release.\n", encoding="utf-8")
    _git(work, "add", "README.md")
    _git(work, "commit", "-m", "Improve README")
    _git(work, "push", "-u", "origin", "main", OLD_TAG, NEW_TAG)
    return work


def test_ordinary_build_can_be_ahead_of_latest_release(repo: Path) -> None:
    assert _git(repo, "rev-list", "--count", f"{NEW_TAG}..HEAD") == "1"
    assert verify_release(repo, None) == NEW_TAG


def test_tag_build_uses_exact_older_public_annotated_tag(repo: Path) -> None:
    _git(repo, "checkout", "--detach", OLD_TAG)
    assert _git(repo, "cat-file", "-t", OLD_TAG) == "tag"
    assert verify_release(repo, OLD_TAG) == OLD_TAG


def test_tag_build_rejects_head_at_different_release(repo: Path) -> None:
    _git(repo, "checkout", "--detach", NEW_TAG)
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        verify_release(repo, OLD_TAG)


@pytest.mark.parametrize(
    ("filename", "metadata"),
    [
        ("pyproject.toml", '[project]\nname = "draftforge"\nversion = "1.11.0"\n'),
        ("CITATION.cff", 'cff-version: 1.2.0\nversion: "1.11.0"\n'),
        ("CHANGELOG.md", "## [Unreleased]\n\n## [1.11.0] - 2026-12-04\n"),
    ],
)
def test_ordinary_build_rejects_tampered_published_metadata(
    repo: Path, filename: str, metadata: str
) -> None:
    (repo / filename).write_text(metadata, encoding="utf-8")
    _git(repo, "add", filename)
    _git(repo, "commit", "-m", f"Publish mismatched {filename}")
    _git(repo, "tag", "-fa", NEW_TAG, "-m", "Publish the malformed release")
    _git(repo, "push", "origin", "main", f"+refs/tags/{NEW_TAG}")
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        verify_release(repo, None)


def test_tag_build_rejects_tag_missing_from_public_origin(repo: Path) -> None:
    _git(repo, "checkout", "--detach", NEW_TAG)
    _git(repo, "push", "origin", f":refs/tags/{NEW_TAG}")
    assert _git(repo, "cat-file", "-t", NEW_TAG) == "tag"
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        verify_release(repo, NEW_TAG)


def test_retagging_same_commit_locally_cannot_replace_published_object(repo: Path) -> None:
    commit = _git(repo, "rev-parse", f"{NEW_TAG}^{{commit}}")
    published_object = _git(repo, "rev-parse", NEW_TAG)
    _git(repo, "checkout", "--detach", commit)
    _git(repo, "tag", "-fa", NEW_TAG, "-m", "Different annotation", commit)
    assert _git(repo, "rev-parse", NEW_TAG) != published_object
    with pytest.raises(ValueError, match="tag object"):
        verify_release(repo, NEW_TAG)


@pytest.mark.parametrize(
    ("event", "ref", "payload", "expected"),
    [
        ("push", "refs/heads/main", {}, None),
        ("push", f"refs/tags/{OLD_TAG}", {}, OLD_TAG),
        ("pull_request", "refs/pull/1/merge", {}, None),
        ("release", f"refs/tags/{NEW_TAG}", {"release": {"tag_name": NEW_TAG}}, NEW_TAG),
    ],
)
def test_event_context(
    event: str,
    ref: str,
    payload: dict[str, object],
    expected: str | None,
) -> None:
    assert event_tag(event, ref, payload) == expected


def test_release_event_rejects_a_payload_tag_different_from_the_ref() -> None:
    with pytest.raises(ValueError, match=r"(?i)ref|tag"):
        event_tag("release", f"refs/tags/{OLD_TAG}", {"release": {"tag_name": NEW_TAG}})
