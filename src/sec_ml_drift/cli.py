"""CLI entry point for running security ML robustness and drift benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path

from sec_ml_drift.evaluator import format_markdown_report, run_benchmark
from sec_ml_drift.schemas import GateConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sec-ml-bench", description="Security ML Drift & Robustness CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Evaluate baseline vs. adversarial-hardened models.")
    run_cmd.add_argument("--min-recall", type=float, default=0.85)
    run_cmd.add_argument("--max-fpr", type=float, default=0.05)
    run_cmd.add_argument("--min-auc", type=float, default=0.90)
    run_cmd.add_argument("--max-ece", type=float, default=0.12)
    run_cmd.add_argument("--output", type=Path, default=None)
    run_cmd.add_argument("--json-out", type=Path, default=None)
    run_cmd.add_argument("--enforce-hardened-gate", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "run":
        gate = GateConfig(
            min_recall=args.min_recall,
            max_fpr=args.max_fpr,
            min_roc_auc=args.min_auc,
            max_ece=args.max_ece,
        )
        report = run_benchmark(gate_config=gate)
        md = format_markdown_report(report)
        print(md)

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(md, encoding="utf-8")
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(report.model_dump_json(indent=2), encoding="utf-8")

        if args.enforce_hardened_gate:
            hardened_gates = [g for g in report.gate_results if g.model_name == "adversarial_hardened"]
            if not all(g.passed for g in hardened_gates):
                return 2
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
