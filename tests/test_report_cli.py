"""Unit tests for edt_deorbit_sim.report and edt_deorbit_sim.cli."""

import json

import yaml

from edt_deorbit_sim.cli import main
from edt_deorbit_sim.config import MissionConfig
from edt_deorbit_sim.report import (
    EdtComplianceReport,
    format_summary,
    run_lint,
)

CONFIG_PATH = "configs/default_bare_edt_leo.yaml"


def _load_config():
    return MissionConfig.from_yaml(CONFIG_PATH)


def test_run_lint_and_to_dict_roundtrip():
    config = _load_config()
    report = run_lint(config)
    assert isinstance(report, EdtComplianceReport)
    assert report.lint.status == "COMPLIANT"

    data = report.to_dict()
    # Round-trip through JSON with allow_nan=False.
    text = json.dumps(data, allow_nan=False)
    loaded = json.loads(text)
    assert loaded["lint"]["status"] == "COMPLIANT"
    assert loaded["lint"]["deorbit"]["reached_target"] is True
    rec_len = loaded["lint"]["recommended_min_length_m"]
    assert rec_len is not None
    assert 700.0 < rec_len < 2000.0


def test_to_dict_non_finite_mapped_to_none():
    config = _load_config()
    report = run_lint(config, include_lorentz=False)
    data = report.to_dict()
    text = json.dumps(data, allow_nan=False)  # must not raise
    loaded = json.loads(text)

    de = loaded["lint"]["deorbit"]
    assert de["deorbit_time_days"] is None
    assert de["deorbit_time_years"] is None
    assert loaded["lint"]["deorbit_margin_years"] is None

    md = report.to_markdown()
    assert "inf" in md or "-inf" in md
    assert "N/A" in md  # recommended_min_length_m is None in passive mode


def test_to_markdown_sections_and_sample():
    config = _load_config()
    report = run_lint(config)
    md = report.to_markdown()

    assert config.mission_name in md
    assert config.spacecraft.name in md
    assert config.tether.material in md
    for section in (
        "Tether & Spacecraft Properties",
        "Deorbit Performance & Dynamics",
        "Compliance Gates, Sizing & Recommendations",
        "Altitude-Decay Sample",
    ):
        assert section in md

    # Count data rows in the Altitude-Decay Sample table (bounded to <= 11).
    in_sample = False
    data_rows = 0
    for line in md.splitlines():
        if line.startswith("## Altitude-Decay Sample"):
            in_sample = True
            continue
        if in_sample:
            if line.startswith("##"):
                break
            if line.startswith("|") and not line.startswith("| ---"):
                # skip header row
                if "time_days" in line:
                    continue
                data_rows += 1
    assert data_rows <= 11


def test_format_summary_ascii():
    config = _load_config()
    report = run_lint(config)
    summary = format_summary(report)
    summary.encode("ascii")  # must not raise


def test_cli_baseline_writes_outputs(tmp_path):
    json_out = tmp_path / "report.json"
    md_out = tmp_path / "report.md"
    code = main(
        [
            "--config",
            CONFIG_PATH,
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert code == 0
    assert json_out.exists()
    assert md_out.exists()

    # Valid JSON with allow_nan=False semantics.
    raw = json_out.read_text(encoding="utf-8")
    loaded = json.loads(raw)
    assert loaded["lint"]["status"] == "COMPLIANT"

    # UTF-8 Markdown contains mission name.
    md_text = md_out.read_text(encoding="utf-8")
    assert _load_config().mission_name in md_text


def test_cli_passive_noncompliant():
    code = main(["--config", CONFIG_PATH, "--passive"])
    assert code == 1


def test_cli_marginal_strict(tmp_path):
    # Build a MARGINAL config: max_deorbit_years = 1.4.
    config = _load_config()
    data = config.model_dump()
    data["compliance"]["max_deorbit_years"] = 1.4
    marginal_path = tmp_path / "marginal.yaml"
    marginal_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    code_loose = main(["--config", str(marginal_path)])
    assert code_loose == 0

    code_strict = main(["--config", str(marginal_path), "--strict"])
    assert code_strict == 1


def test_cli_missing_config():
    code = main(["--config", "does_not_exist.yaml"])
    assert code == 2


def test_cli_invalid_yaml(tmp_path):
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text("this: [unclosed yaml", encoding="utf-8")
    code = main(["--config", str(bad_path)])
    assert code == 2


def test_cli_invalid_config(tmp_path):
    bad_path = tmp_path / "bad_config.yaml"
    bad_path.write_text(
        yaml.safe_dump({"mission_name": "x", "spacecraft": {"name": "s"}}),
        encoding="utf-8",
    )
    code = main(["--config", str(bad_path)])
    assert code == 2
