"""Check the actual published Git object and metadata on development and release builds."""

import json
import os
from pathlib import Path

from release.provenance import event_tag, verify_release


def test_published_release_provenance() -> None:
    event = os.environ.get("GITHUB_EVENT_NAME", "")
    payload = (
        json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()) if event == "release" else {}
    )
    tag = event_tag(event, os.environ.get("GITHUB_REF", ""), payload)
    verify_release(Path(__file__).resolve().parents[2], tag)
