import json
import os
import subprocess
import sys
from pathlib import Path


def test_headless_cli_outputs_valid_summary() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ant_foraging",
            "--headless",
            "--steps",
            "120",
            "--max-ants",
            "20",
            "--spawn-rate",
            "20",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=Path(__file__).parents[1],
        env={**os.environ, "PYGAME_HIDE_SUPPORT_PROMPT": "1"},
    )
    summary = json.loads(result.stdout)
    assert summary["ants"] == 20
    assert summary["simulation_time"] == 2.0


def test_cli_loads_and_saves_configuration(tmp_path) -> None:
    source = tmp_path / "source.json"
    target = tmp_path / "effective.json"
    source.write_text('{"max_ants": 12, "spawn_rate": 6, "seed": 9}', encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ant_foraging",
            "--config",
            str(source),
            "--seed",
            "10",
            "--save-config",
            str(target),
            "--headless",
            "--steps",
            "60",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=Path(__file__).parents[1],
        env={**os.environ, "PYGAME_HIDE_SUPPORT_PROMPT": "1"},
    )
    summary = json.loads(result.stdout)
    saved = json.loads(target.read_text(encoding="utf-8"))
    assert summary["seed"] == 10
    assert summary["ants"] == 6
    assert saved["max_ants"] == 12
    assert saved["seed"] == 10
