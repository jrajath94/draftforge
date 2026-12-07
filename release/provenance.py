"""Verify the published Git snapshot independently of untagged development."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tomllib
from pathlib import Path

import yaml

TAG = re.compile(r"v(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def changelog_version(text: str) -> str:
    versions = re.findall(r"^##[ \t]+\[(\d+\.\d+\.\d+)\][ \t]+[-—][ \t]+", text, re.MULTILINE)
    if not versions:
        raise ValueError("CHANGELOG.md has no released version heading")
    return max(versions, key=lambda version: tuple(map(int, version.split("."))))


def event_tag(event: str, ref: str, payload: dict) -> str | None:
    """Select the event tag, including older releases published after a newer one."""
    if event == "release":
        tag = payload.get("release", {}).get("tag_name")
        if not isinstance(tag, str) or ref != f"refs/tags/{tag}":
            raise ValueError("release payload tag does not match the event ref")
    elif event == "push" and ref.startswith("refs/tags/"):
        tag = ref.removeprefix("refs/tags/")
    else:
        return None
    if not TAG.fullmatch(tag):
        raise ValueError(f"invalid release tag: {tag!r}")
    return tag


def verify_release(repo: Path, event_tag: str | None) -> str:
    """Require the published tag object, reachable commit and versioned metadata to agree."""
    remote = {}
    for line in git(repo, "ls-remote", "--tags", "--refs", "origin", "refs/tags/v*").splitlines():
        oid, ref = line.split()
        tag = ref.removeprefix("refs/tags/")
        if TAG.fullmatch(tag):
            remote[tag] = oid
    if not remote:
        raise ValueError("origin advertises no stable release tags")
    tag = (
        event_tag
        if event_tag is not None
        else max(remote, key=lambda name: tuple(map(int, name[1:].split("."))))
    )
    if tag not in remote:
        raise ValueError(f"release tag {tag!r} is not published on origin")
    ref = f"refs/tags/{tag}"
    if git(repo, "rev-parse", ref) != remote[tag]:
        raise ValueError(f"local tag object differs from origin for {tag}")
    commit = git(repo, "rev-parse", f"{ref}^{{commit}}")
    git(repo, "merge-base", "--is-ancestor", commit, "refs/remotes/origin/main")
    if event_tag is not None and git(repo, "rev-parse", "HEAD") != commit:
        raise ValueError(f"checked-out HEAD differs from {tag}'s commit")
    project = tomllib.loads(git(repo, "show", f"{commit}:pyproject.toml"))["project"]["version"]
    citation = yaml.safe_load(git(repo, "show", f"{commit}:CITATION.cff"))["version"]
    changelog = changelog_version(git(repo, "show", f"{commit}:CHANGELOG.md"))
    if not (project == citation == changelog == tag[1:]):
        raise ValueError(
            f"{tag} metadata mismatch: project={project}, citation={citation}, changelog={changelog}"
        )
    return tag


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--tag", help="require HEAD to equal this published tag")
    args = parser.parse_args()
    event = os.environ.get("GITHUB_EVENT_NAME", "")
    payload = (
        json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()) if event == "release" else {}
    )
    tag = event_tag(event, os.environ.get("GITHUB_REF", ""), payload)
    if tag is not None and args.tag is not None and args.tag != tag:
        parser.error("--tag differs from the GitHub event tag")
    verified = verify_release(args.repo, tag if tag is not None else args.tag)
    print(f"Verified published release {verified}")


if __name__ == "__main__":
    main()
