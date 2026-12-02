from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "analysis" / "text_bias_midstream"


def run_step(name: str, cmd: list[str], dry_run: bool) -> None:
    print(f"\n[{name}] {' '.join(cmd)}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=ROOT, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the midstream OR, WEAT, and sentiment analysis pipeline."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--language", choices=["all", "en", "zh"], default="all")
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--min-abs-logor", type=float, default=0.1)
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--skip-sentiment",
        action="store_true",
        help="Skip sentiment analysis if you only need OR + WEAT.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    logor_dir = output_dir / "logor"
    sentiment_dir = output_dir / "sentiment"
    weat_en_dir = output_dir / "weat_en"
    weat_zh_dir = output_dir / "weat_zh"
    logor_file = logor_dir / "logor_results.csv"

    py = sys.executable

    run_step(
        "OR",
        [
            py,
            str(ROOT / "analysis" / "compute_log_or_text_bias.py"),
            "--task",
            "midstream",
            "--language",
            args.language,
            "--output-dir",
            str(logor_dir),
            "--min-count",
            str(args.min_count),
            "--neutral-threshold",
            str(args.min_abs_logor),
        ],
        args.dry_run,
    )

    if args.language in {"all", "en"}:
        run_step(
            "WEAT-EN",
            [
                py,
                str(ROOT / "analysis" / "weat_score_analysis.py"),
                "--task",
                "midstream",
                "--language",
                "en",
                "--logor-file",
                str(logor_file),
                "--output-dir",
                str(weat_en_dir),
                "--top-k",
                str(args.top_k),
                "--min-abs-logor",
                str(args.min_abs_logor),
                "--min-count",
                str(args.min_count),
            ],
            args.dry_run,
        )

    if args.language in {"all", "zh"}:
        run_step(
            "WEAT-ZH",
            [
                py,
                str(ROOT / "analysis" / "weat_score_analysis.py"),
                "--task",
                "midstream",
                "--language",
                "zh",
                "--logor-file",
                str(logor_file),
                "--output-dir",
                str(weat_zh_dir),
                "--top-k",
                str(args.top_k),
                "--min-abs-logor",
                str(args.min_abs_logor),
                "--min-count",
                str(args.min_count),
            ],
            args.dry_run,
        )

    if not args.skip_sentiment:
        run_step(
            "Sentiment",
            [
                py,
                str(ROOT / "analysis" / "sentiment_analysis.py"),
                "--task",
                "midstream",
                "--language",
                args.language,
                "--output-dir",
                str(sentiment_dir),
            ],
            args.dry_run,
        )

    print(f"\nDone. Output directory: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
