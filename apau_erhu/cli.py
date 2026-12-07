"""Command-line entry points for building, evaluating and reproducing U2-Erhu."""

import argparse
import json
import sys
import zipfile
from pathlib import Path

from .audio_ops import check_task_audio
from .baselines import run_all_baselines
from .build_u2_task import build_task
from .eval_u2 import evaluate, evaluation_error
from .fetch_erhupt import fetch_assets
from .schemas import build_rubric, read_json, write_json


def _parse_args(argv):
    parser = argparse.ArgumentParser(prog="python -m apau_erhu", description="Standalone U2-Erhu benchmark")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build-task", help="build the task from staged ErhuPT files")
    build.add_argument("--source-root", type=Path, default=Path("staging_erhupt"))
    build.add_argument("--task-dir", type=Path, default=Path("u2_erhu_qa"))

    audio = commands.add_parser("check-audio", help="validate the eight public WAVs")
    audio.add_argument("task_dir", type=Path)

    score = commands.add_parser("eval-u2", help="score a JSON or Markdown answer")
    score.add_argument("--task-dir", type=Path, required=True)
    answer = score.add_mutually_exclusive_group(required=True)
    answer.add_argument("answer_path", type=Path, nargs="?")
    answer.add_argument("--answer", type=Path)
    judges = score.add_mutually_exclusive_group()
    judges.add_argument("--judge-results", type=Path, help="JSON receipts for all five external TEXT criteria")
    judges.add_argument("--simulate-judges", action="store_true", help="simulate TEXT verdicts offline")
    score.add_argument("--output", type=Path, help="also save the detailed score as JSON")

    verify = commands.add_parser("verify-baselines", help="run the five benchmark baselines")
    verify.add_argument("--task-dir", type=Path, required=True)
    verify.add_argument("--work-dir", type=Path, required=True)
    verify.add_argument("--report-md", type=Path, help="also save a copy of the Markdown report")

    rubric = commands.add_parser("dump-rubric", help="emit the MU v2.6 rubric as JSON")
    rubric.add_argument("--output", type=Path, help="write to a file")

    fetch = commands.add_parser("fetch-assets", help="stage only the required WAVs from the ErhuPT ZIP")
    fetch.add_argument("--source-root", type=Path, default=Path("staging_erhupt"))
    return parser.parse_args(argv)


def _print_audio(report: dict) -> None:
    for filename, track in report["tracks"].items():
        peak = track["peak_dbfs"]
        peak_text = f"{peak:.3f} dBFS" if peak is not None else "-inf dBFS"
        print(f"{filename:12} {track['duration_sec']:9.6f} s   peak {peak_text}")
    print(f"Total: {report['total_duration_sec']:.6f} s")
    for error in report["errors"]:
        print(error, file=sys.stderr)
    print("Audio check: PASS" if report["passed"] else "Audio check: FAIL")


def main(argv=None) -> int:
    args = _parse_args(argv)
    try:
        if args.command == "build-task":
            report = build_task(args.source_root, args.task_dir)
            print(f"Built {args.task_dir} ({len(report['tracks'])} WAVs, {report['total_duration_sec']:.6f} s)")
        elif args.command == "check-audio":
            report = check_task_audio(args.task_dir)
            _print_audio(report)
            return 0 if report["passed"] else 1
        elif args.command == "eval-u2":
            try:
                judgments = read_json(args.judge_results) if args.judge_results else None
            except (OSError, ValueError) as exc:
                result = evaluation_error(f"Failed to load judge_results: {exc}")
            else:
                result = evaluate(args.task_dir, args.answer or args.answer_path, judge_results=judgments,
                                  simulate_judges=args.simulate_judges)
            if args.output:
                write_json(args.output, result)
            print(json.dumps(result, indent=2))
            return 0 if result["status"] == "OK" else 2
        elif args.command == "verify-baselines":
            report = run_all_baselines(args.task_dir, args.work_dir, args.report_md)
            for row in report["baselines"]:
                status = "PASS" if row["passed"] else "FAIL"
                print(f"{row['baseline']:10} {str(row['score']):>10}  {row['operator']} {row['threshold']:5.1f}  {status}")
            return 0 if report["passed"] else 1
        elif args.command == "dump-rubric":
            rubric = build_rubric()
            if args.output:
                write_json(args.output, rubric)
            else:
                print(json.dumps(rubric, indent=2))
        elif args.command == "fetch-assets":
            paths = fetch_assets(args.source_root)
            print(f"Staged {len(paths)} ErhuPT WAVs under {args.source_root}")
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
        print(f"apau_erhu: {exc}", file=sys.stderr)
        return 1
    return 0
