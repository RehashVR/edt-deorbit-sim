"""Command-line interface for edt-deorbit-sim.

Runs the PMD compliance lint on a YAML mission config and prints an
ASCII-safe summary to stdout, with optional JSON and Markdown output
files and CI-friendly exit codes.

Exit codes:
    0 - COMPLIANT (or MARGINAL without --strict)
    1 - NON_COMPLIANT (or MARGINAL with --strict)
    2 - missing / unreadable / invalid YAML config
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from .config import MissionConfig
from .report import (
    EdtComplianceReport,
    format_summary,
    run_lint,
    write_json,
    write_markdown,
)

DEFAULT_CONFIG = "configs/default_bare_edt_leo.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="edt-deorbit-sim",
        description="Screen a LEO bare-tether deorbit mission against PMD compliance gates.",
    )
    parser.add_argument(
        "--config",
        "-c",
        default=DEFAULT_CONFIG,
        help="Path to YAML mission config (default: %(default)s)",
    )
    parser.add_argument(
        "--json-out",
        metavar="PATH",
        help="Write report.to_dict() as formatted JSON (allow_nan=False) to PATH",
    )
    parser.add_argument(
        "--md-out",
        metavar="PATH",
        help="Write report.to_markdown() as UTF-8 Markdown to PATH",
    )
    parser.add_argument(
        "--passive",
        action="store_true",
        help="Run atmospheric-drag-only baseline (include_lorentz=False) for comparison",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat MARGINAL status as exit code 1",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config_path = Path(args.config)
        with open(config_path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        config = MissionConfig(**data)
    except FileNotFoundError:
        print(f"error: config file not found: {args.config}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: cannot read config file: {exc}", file=sys.stderr)
        return 2
    except yaml.YAMLError as exc:
        print(f"error: invalid YAML config: {exc}", file=sys.stderr)
        return 2
    except ValidationError as exc:
        print(f"error: invalid mission config: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    include_lorentz = not args.passive
    report: EdtComplianceReport = run_lint(config, include_lorentz=include_lorentz)

    if args.json_out:
        write_json(report, args.json_out)
    if args.md_out:
        write_markdown(report, args.md_out)

    print(format_summary(report), end="")

    status = report.lint.status
    if status == "NON_COMPLIANT":
        return 1
    if status == "MARGINAL" and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
