"""CLI subcommand and quickstart example smoke tests."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dsp_graph.cli import main as cli_main


def test_cli_commands() -> None:
    assert cli_main(["list"]) == 0
    assert cli_main(["inspect", "vca_glue_clip"]) == 0
    assert cli_main(["audit"]) == 0
    assert cli_main(["emit", "--all", "--check", "--out-dir", str(REPO_ROOT / "jsfx")]) == 0


def test_quickstart_example() -> None:
    with tempfile.TemporaryDirectory() as td:
        res = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "examples" / "quickstart_compile.py"),
                "--out-dir",
                td,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "custom_eq_sat.jsfx" in res.stdout
        assert (Path(td) / "custom_eq_sat.jsfx").is_file()
