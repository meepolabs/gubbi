"""Contract test: every CI job gets Poetry from the local install-poetry action.

The action installs the hash-pinned closure in ``deployment/poetry-requirements.txt``,
the same file the production image installs from. Workflows and actions are parsed
with PyYAML, so a commented-out step does not count. The action's script is scanned,
then run with stand-ins for ``python`` and ``pip`` and with every path it is given
under ``tmp_path``, which shows what it asks pip for.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import yaml

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_GITHUB = _ROOT / ".github"
_ACTION_DIR = _GITHUB / "actions" / "install-poetry"
_ACTION_USES = "./.github/actions/install-poetry"
_REQUIREMENTS = _ROOT / "deployment" / "poetry-requirements.txt"
_IN_PROJECT_INPUT = "virtualenvs-in-project"

_POETRY_JOBS = {
    "ci.yml:lint",
    "security-tests.yml:env-contract-lint",
    "security-tests.yml:unit-tests",
    "security-tests.yml:security-tests",
}

_CALLS_POETRY = re.compile(
    r"(?<![\w./-])poetry\s+(?:-|(?:add|build|check|config|env|export|install|lock|remove|run|self|show|sync|update|version)\b)"
    r"|tools/run_db_suites\.py"
)
_PIP_INSTALLS_POETRY_BY_NAME = re.compile(
    r"\bpip(?:x|[\d.]+)?\b[^\n;&|]*\binstall\b[^\n;&|]*(?<![\w./-])poetry(?![\w./-])"
)
# A path that continues a variable, substitution or relative path is not absolute.
_ABSOLUTE_PATH = re.compile(r"(?<![\w.})])/(?!dev/null\b)")

Step = dict[str, Any]


def _yaml_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.suffix in {".yml", ".yaml"})


def _load(path: Path) -> dict[str, Any]:
    parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict), f"{path} did not parse as a mapping"
    return parsed


def _job_steps() -> dict[str, list[Step]]:
    return {
        f"{path.name}:{job_id}": job.get("steps", [])
        for path in _yaml_files(_GITHUB / "workflows")
        for job_id, job in _load(path)["jobs"].items()
    }


def _action_steps() -> dict[str, list[Step]]:
    return {
        str(path.relative_to(_GITHUB)): _load(path)["runs"].get("steps", [])
        for path in _yaml_files(_GITHUB / "actions")
    }


def _script(step: Step) -> str:
    """The step's shell text with backslash-continued lines joined."""
    return re.sub(r"\\\n\s*", " ", str(step.get("run", "")))


def _uses(step: Step) -> str:
    return str(step.get("uses", ""))


def _bypasses_the_action(step: Step) -> bool:
    script = _script(step)
    return (
        _uses(step).startswith("snok/install-poetry")
        or "install.python-poetry.org" in script
        or _PIP_INSTALLS_POETRY_BY_NAME.search(script) is not None
    )


def _names_an_absolute_path(step: Step) -> bool:
    return _ABSOLUTE_PATH.search(_script(step)) is not None


def _poetry_jobs() -> dict[str, list[Step]]:
    return {
        where: steps
        for where, steps in _job_steps().items()
        if any(_CALLS_POETRY.search(_script(step)) for step in steps)
    }


def _first(steps: list[Step], uses_prefix: str) -> int:
    found = [i for i, step in enumerate(steps) if _uses(step).startswith(uses_prefix)]
    assert found, f"no step uses {uses_prefix}"
    return found[0]


# ---------------------------------------------------------------------------
# No other way of installing Poetry
# ---------------------------------------------------------------------------


def test_no_step_installs_poetry_another_way() -> None:
    scanned = {**_job_steps(), **_action_steps()}
    assert "actions/install-poetry/action.yml" in scanned

    offenders = [
        f"{where}: {step.get('name', _uses(step))}"
        for where, steps in scanned.items()
        for step in steps
        if _bypasses_the_action(step)
    ]

    assert offenders == [], f"install Poetry with {_ACTION_USES} instead"


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        pytest.param({"uses": "snok/install-poetry@v1"}, True, id="third-party-action"),
        pytest.param(
            {"run": "curl -sSL https://install.python-poetry.org | python3 -"},
            True,
            id="installer-script",
        ),
        pytest.param({"run": "pip install poetry==2.4.1"}, True, id="pip-pinned"),
        pytest.param({"run": "python -m pip install -U 'poetry>=2'"}, True, id="pip-quoted"),
        pytest.param({"run": "pip install --upgrade \\\n  poetry"}, True, id="pip-continued-line"),
        pytest.param({"run": "pipx install poetry"}, True, id="pipx"),
        pytest.param({"uses": _ACTION_USES}, False, id="local-action"),
        pytest.param(
            {"run": "pip install -r deployment/poetry-requirements.txt"}, False, id="hashed-file"
        ),
        pytest.param({"run": "pip install poetry-core"}, False, id="another-package"),
        pytest.param({"run": "pip install wheel\npoetry install"}, False, id="separate-commands"),
    ],
)
def test_the_scan_tells_other_installers_from_the_action(step: Step, expected: bool) -> None:
    assert _bypasses_the_action(step) is expected


# ---------------------------------------------------------------------------
# Every job that needs Poetry installs it first
# ---------------------------------------------------------------------------


def test_the_scan_finds_every_job_that_calls_poetry() -> None:
    """Positive control: a job the scan misses would skip the ordering check below."""
    assert set(_poetry_jobs()) == _POETRY_JOBS


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        pytest.param("poetry run pytest", True, id="subcommand"),
        pytest.param("poetry --version", True, id="option"),
        pytest.param("python3 tools/run_db_suites.py --ci", True, id="suite-runner"),
        pytest.param("/opt/poetry/bin/poetry --version", False, id="its-own-install"),
        pytest.param("echo 'the poetry pin differs'", False, id="prose"),
    ],
)
def test_the_scan_recognises_a_poetry_call(script: str, expected: bool) -> None:
    assert (_CALLS_POETRY.search(script) is not None) is expected


@pytest.mark.parametrize("where", sorted(_POETRY_JOBS))
def test_poetry_is_installed_after_python_and_before_its_first_use(where: str) -> None:
    steps = _job_steps()[where]
    install = _first(steps, _ACTION_USES)
    first_call = next(i for i, step in enumerate(steps) if _CALLS_POETRY.search(_script(step)))

    # A local action exists only once the repository is checked out.
    assert _first(steps, "actions/checkout@") < install
    assert _first(steps, "actions/setup-python@") < install
    assert install < first_call


def test_a_job_that_caches_dot_venv_has_poetry_create_it_there() -> None:
    """Otherwise the cache step saves nothing, and no job fails."""
    in_project = {
        where: steps[_first(steps, _ACTION_USES)].get("with", {}).get(_IN_PROJECT_INPUT)
        for where, steps in _poetry_jobs().items()
        if any(step.get("with", {}).get("path") == ".venv" for step in steps)
    }

    assert in_project == dict.fromkeys(
        _POETRY_JOBS - {"security-tests.yml:env-contract-lint"}, "true"
    )


# ---------------------------------------------------------------------------
# What the action does
# ---------------------------------------------------------------------------

# Stands in for `python -m venv <dir>`: a venv whose pip records its arguments.
_FAKE_PYTHON = """#!/bin/sh
set -eu
test "$1 $2" = "-m venv"
mkdir -p "$3/bin"
printf '#!/bin/sh\\nprintf "%%s\\\\n" "$@" > "$PIP_ARGS"\\n' > "$3/bin/pip"
printf '#!/bin/sh\\n' > "$3/bin/poetry"
cp "$3/bin/poetry" "$3/bin/python"
chmod +x "$3/bin/pip" "$3/bin/poetry" "$3/bin/python"
"""


# What the action's script and the stand-in above call besides shell builtins.
_LINKED_TOOLS = ("chmod", "cp", "ln", "mkdir")


class ActionRun(NamedTuple):
    pip_args: list[str]
    path_entries: list[str]
    exported: list[str]


def _tool_dir(tmp_path: Path) -> Path:
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "python").write_text(_FAKE_PYTHON, encoding="utf-8")
    (tools / "python").chmod(0o755)
    for name in _LINKED_TOOLS:
        real = shutil.which(name)
        assert real is not None, f"{name} is required to run the action's script"
        (tools / name).symlink_to(real)
    return tools


def _run_script(
    tmp_path: Path, script: str, in_project: str = "false"
) -> subprocess.CompletedProcess[str]:
    """Scan ``script``, then run it as the action's step with its environment under ``tmp_path``."""
    step = {"run": script}
    assert not _bypasses_the_action(step), "not run: the script installs Poetry another way"
    assert not _names_an_absolute_path(step), "not run: the script names an absolute path"
    bash = shutil.which("bash")
    assert bash is not None

    directories = {
        "HOME": tmp_path / "home",
        "TMPDIR": tmp_path / "tmp",
        "RUNNER_TEMP": tmp_path / "runner-temp",
        "GITHUB_ACTION_PATH": tmp_path / "checkout" / _ACTION_DIR.relative_to(_ROOT),
    }
    for directory in directories.values():
        directory.mkdir(parents=True)
    return subprocess.run(  # noqa: S603
        [bash, "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        cwd=tmp_path / "checkout",
        env={
            # Links to single tools, because a system directory would also bring its
            # network clients, package installers and python.
            "PATH": str(_tool_dir(tmp_path)),
            **{name: str(directory) for name, directory in directories.items()},
            "GITHUB_PATH": str(tmp_path / "path"),
            "GITHUB_ENV": str(tmp_path / "env"),
            "VIRTUALENVS_IN_PROJECT": in_project,
            "PIP_ARGS": str(tmp_path / "pip-args"),
        },
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _run_action(tmp_path: Path, in_project: str) -> ActionRun:
    steps = _load(_ACTION_DIR / "action.yml")["runs"]["steps"]
    assert len(steps) == 1
    assert steps[0]["env"] == {
        "VIRTUALENVS_IN_PROJECT": f"${{{{ inputs.{_IN_PROJECT_INPUT} }}}}",
    }
    _run_script(tmp_path, steps[0]["run"], in_project)
    return ActionRun(
        *(
            (tmp_path / name).read_text(encoding="utf-8").splitlines()
            for name in ("pip-args", "path", "env")
        )
    )


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        pytest.param("/usr/bin/true", True, id="command"),
        pytest.param('"/usr/bin/true"', True, id="quoted"),
        pytest.param("tool=/usr/bin/true", True, id="assigned"),
        pytest.param('PATH="$PATH:/usr/bin"', True, id="path-entry"),
        pytest.param('"$home/bin/poetry" --version', False, id="under-a-variable"),
        pytest.param('"${home}/bin/poetry" --version', False, id="under-a-braced-variable"),
        pytest.param('ls "$(pwd)/bin"', False, id="under-a-substitution"),
        pytest.param('ls "$home/../../deployment"', False, id="parent-directories"),
        pytest.param("true >/dev/null", False, id="dev-null"),
    ],
)
def test_the_scan_recognises_an_absolute_path(script: str, expected: bool) -> None:
    assert _names_an_absolute_path({"run": script}) is expected


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        pytest.param(": install.python-poetry.org", "another way", id="other-installer"),
        pytest.param(": /usr/bin/true", "absolute path", id="absolute-path"),
    ],
)
def test_a_script_the_scan_rejects_is_not_run(tmp_path: Path, line: str, reason: str) -> None:
    with pytest.raises(AssertionError, match=reason):
        _run_script(tmp_path, f'echo ran > "$GITHUB_ENV"\n{line}\n')

    assert not (tmp_path / "env").exists()


def test_the_script_finds_only_the_linked_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    absent = ["curl", "wget", "pip", "pipx", "uv", "python3", "poetry"]
    caller_bin = tmp_path / "caller-bin"
    caller_bin.mkdir()
    for name in absent:
        (caller_bin / name).write_text("#!/bin/sh\n", encoding="utf-8")
        (caller_bin / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(caller_bin), prepend=os.pathsep)
    names = " ".join([*absent, *_LINKED_TOOLS, "python"])

    found = _run_script(
        tmp_path, f'for name in {names}; do command -v "$name" || true; done'
    ).stdout.splitlines()

    assert found == [str(tmp_path / "tools" / name) for name in (*_LINKED_TOOLS, "python")]


def test_the_script_environment_holds_only_paths_under_tmp_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SET_BY_THE_CALLER", "1")
    set_by_bash = {"SHLVL", "_"}

    lines = _run_script(
        tmp_path, 'for name in $(compgen -e); do echo "$name=${!name}"; done'
    ).stdout.splitlines()
    env = dict(line.split("=", 1) for line in lines)

    assert {"HOME", "TMPDIR", "PATH", "PWD"} <= set(env)
    assert "SET_BY_THE_CALLER" not in env
    outside = {
        name: value
        for name, value in env.items()
        if name not in set_by_bash and not Path(value).is_relative_to(tmp_path)
    }
    assert outside == {"VIRTUALENVS_IN_PROJECT": "false"}


def test_the_action_installs_only_hashed_wheels_from_the_image_requirements(
    tmp_path: Path,
) -> None:
    args = _run_action(tmp_path, "false").pip_args

    assert args[0] == "install"
    assert {"--require-hashes", "--only-binary=:all:"} <= set(args)
    assert args.count("-r") == 1
    requirements = Path(args[args.index("-r") + 1]).resolve()
    checkout = (tmp_path / "checkout").resolve()
    assert requirements.relative_to(checkout) == _REQUIREMENTS.relative_to(_ROOT)
    assert [a for a in args[1:] if not a.startswith("-")] == [args[args.index("-r") + 1]]


def test_the_action_puts_only_the_poetry_command_on_path(tmp_path: Path) -> None:
    """The venv's own python on PATH would shadow the one setup-python selected."""
    entries = _run_action(tmp_path, "false").path_entries

    assert [sorted(p.name for p in Path(entry).iterdir()) for entry in entries] == [["poetry"]]


@pytest.mark.parametrize("in_project", ["true", "false"])
def test_the_action_exports_where_poetry_creates_virtualenvs(
    tmp_path: Path, in_project: str
) -> None:
    exported = _run_action(tmp_path, in_project).exported

    assert exported == [f"POETRY_VIRTUALENVS_IN_PROJECT={in_project}"]


def test_the_action_leaves_virtualenvs_out_of_the_project_by_default() -> None:
    inputs = _load(_ACTION_DIR / "action.yml")["inputs"]

    assert inputs[_IN_PROJECT_INPUT]["default"] == "false"
