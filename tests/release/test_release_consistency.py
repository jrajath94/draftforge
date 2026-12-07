"""The current development tree may prepare a new version before a tag is published."""

import re
import tomllib
from pathlib import Path

import yaml

from release.provenance import changelog_version

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_release_heading_separators() -> None:
    for separator in ("-", "—"):
        text = (
            f"## [1.10.0] {separator} 2026-07-18\n"
            "## [1.9.0] - 2026-07-12\n"
            "## [Unreleased]\n"
            "An inline [3.0.0] - example\n"
            "### [4.0.0] - nested heading\n"
        )
        assert changelog_version(text) == "1.10.0"


def test_development_metadata_is_internally_consistent() -> None:
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    citation = yaml.safe_load((REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert not re.search(r"^##[ \t]+\[v\d+\.\d+\.\d+\]", changelog, re.MULTILINE)
    assert project["project"]["version"] == citation["version"] == changelog_version(changelog)
