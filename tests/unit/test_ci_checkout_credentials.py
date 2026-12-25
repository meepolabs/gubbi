"""Contract tests: every ``actions/checkout`` step sets ``persist-credentials: false``.

No CI step runs a git command that needs authentication, so no checkout keeps
its credentials. Offline: these tests parse the committed workflow and action
files.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import yaml

pytestmark = pytest.mark.unit

_GITHUB = Path(__file__).resolve().parents[2] / ".github"

# Checkout steps per job. A job that gains or loses a checkout updates its count.
_CHECKOUTS = {
    "ci.yml:lint": 1,
    "ci.yml:image-closure": 1,
    "ci.yml:required": 1,
    "security-tests.yml:env-contract-lint": 1,
    "security-tests.yml:unit-tests": 1,
    "security-tests.yml:testdb-config": 1,
    "security-tests.yml:security-tests": 1,
    "security.yml:security-floor": 1,
}


class _Checkout(NamedTuple):
    owner: str
    step: dict[str, Any]


def _yaml_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*") if path.suffix in {".yml", ".yaml"})


def _checkouts(github: Path) -> list[_Checkout]:
    """Checkout steps of every workflow job (``<file>:<job id>``) and local action."""
    steps_by_owner: dict[str, list[dict[str, Any]]] = {}
    for path in _yaml_files(github / "workflows"):
        for job_id, job in yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"].items():
            steps_by_owner[f"{path.name}:{job_id}"] = job.get("steps") or []
    for path in _yaml_files(github / "actions"):
        action = yaml.safe_load(path.read_text(encoding="utf-8"))
        steps_by_owner[str(path.relative_to(github))] = action["runs"].get("steps") or []
    return [
        _Checkout(owner, step)
        for owner, steps in steps_by_owner.items()
        for step in steps
        if str(step.get("uses", "")).split("@", 1)[0].casefold() == "actions/checkout"
    ]


def _persisting(checkouts: list[_Checkout]) -> list[str]:
    """Owners of the checkouts that do not set the YAML boolean ``false``."""
    return [
        checkout.owner
        for checkout in checkouts
        if (checkout.step.get("with") or {}).get("persist-credentials") is not False
    ]


def test_the_scan_finds_every_known_checkout() -> None:
    assert Counter(checkout.owner for checkout in _checkouts(_GITHUB)) == _CHECKOUTS


def test_every_checkout_sets_persist_credentials_false() -> None:
    assert _persisting(_checkouts(_GITHUB)) == []


@pytest.mark.parametrize(
    ("settings", "accepted"),
    [
        pytest.param("{persist-credentials: false}", True, id="false"),
        pytest.param("{persist-credentials: true}", False, id="true"),
        pytest.param("{persist-credentials: 'false'}", False, id="string"),
        pytest.param("{path: sibling}", False, id="missing-key"),
        pytest.param("", False, id="empty-with"),
    ],
)
def test_only_the_boolean_false_is_accepted_in_workflows_and_actions(
    tmp_path: Path, settings: str, accepted: bool
) -> None:
    steps = f"steps: [{{uses: actions/checkout@v5, with: {settings}}}]"
    workflow = tmp_path / "workflows" / "ci.yaml"
    action = tmp_path / "actions" / "fetch" / "action.yml"
    for path, content in (
        (workflow, f"jobs: {{build: {{{steps}}}}}"),
        (action, f"runs: {{using: composite, {steps}}}"),
    ):
        path.parent.mkdir(parents=True)
        path.write_text(content, encoding="utf-8")

    checkouts = _checkouts(tmp_path)

    owners = ["ci.yaml:build", "actions/fetch/action.yml"]
    assert [checkout.owner for checkout in checkouts] == owners
    assert _persisting(checkouts) == ([] if accepted else owners)
