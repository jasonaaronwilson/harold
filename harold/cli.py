"""Command-line entry point for harold."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import chess.engine

from harold import __version__
from harold.pdf_report import compile_pdf
from harold.scout import analyze_pgn


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="harold",
        description="Minimalist chess narrative analyzer producing printable PDF game reports.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_p = subparsers.add_parser(
        "analyze",
        help="Analyze a PGN file with Stockfish and generate a PDF report.",
    )
    analyze_p.add_argument(
        "pgn",
        type=Path,
        help="Path to the input PGN file.",
    )
    analyze_p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Path to the output PDF report (default: <pgn_stem>_report.pdf).",
    )
    analyze_p.add_argument(
        "--engine",
        type=str,
        default=None,
        help="Path to Stockfish UCI binary (overrides STOCKFISH_PATH and PATH).",
    )
    analyze_p.add_argument(
        "--depth",
        type=int,
        default=12,
        help="Stockfish search depth per position (default: 12).",
    )
    analyze_p.add_argument(
        "--time",
        type=float,
        default=None,
        help="Stockfish time limit per position in seconds (overrides --depth if set).",
    )
    analyze_p.add_argument(
        "--swing-threshold",
        type=int,
        default=100,
        help="Minimum centipawn loss to flag an inflection point (default: 100).",
    )
    analyze_p.add_argument(
        "--fork-threshold",
        type=int,
        default=30,
        help="Maximum centipawn spread for a stylistic fork (default: 30).",
    )
    analyze_p.add_argument(
        "--max-moments",
        type=int,
        default=14,
        help="Maximum number of moments in the report (0 for unlimited, default: 14).",
    )
    analyze_p.add_argument(
        "--game-index",
        type=int,
        default=0,
        help="0-based game index if the PGN contains multiple games (default: 0).",
    )
    analyze_p.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        output_path = args.output or args.pgn.with_name(f"{args.pgn.stem}_report.pdf")
        max_moments = None if args.max_moments <= 0 else args.max_moments

        def progress(done: int, total: int) -> None:
            if not args.quiet:
                print(
                    f"\rAnalyzing position {done}/{total}...",
                    end="",
                    file=sys.stderr,
                    flush=True,
                )

        try:
            analysis = analyze_pgn(
                pgn_path=args.pgn,
                engine_path=args.engine,
                depth=args.depth,
                time_limit=args.time,
                swing_threshold_cp=args.swing_threshold,
                fork_threshold_cp=args.fork_threshold,
                max_moments=max_moments,
                game_index=args.game_index,
                progress_cb=progress,
            )
            if not args.quiet:
                print(file=sys.stderr)
                print("Compiling PDF report...", file=sys.stderr)

            pdf_path = compile_pdf(analysis, output_path)
            if not args.quiet:
                print(
                    f"Done: {pdf_path} ({len(analysis.moments)} key moments)",
                    file=sys.stderr,
                )
            return 0
        except (FileNotFoundError, ValueError, chess.engine.EngineError) as exc:
            if not args.quiet:
                print(file=sys.stderr)
            print(f"harold: error: {exc}", file=sys.stderr)
            return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
