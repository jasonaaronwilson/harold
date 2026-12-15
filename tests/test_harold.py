"""Unit and integration tests for harold."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import chess
import chess.engine
import pytest

from harold.cli import main
from harold.narrator import format_eval, format_move_label, narrate_moment
from harold.pdf_report import build_report_html, compile_pdf, render_board_svg
from harold.scout import (
    CandidateLine,
    GameAnalysis,
    Moment,
    analyze_pgn,
    find_stockfish,
)


class FakeEngine:
    """Deterministic in-memory UCI engine substitute for testing scout.analyze_pgn."""

    def __init__(self, script_fn=None) -> None:
        self.script_fn = script_fn
        self.id = {"name": "Stockfish 17-mock"}

    def __enter__(self) -> FakeEngine:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def analyse(
        self,
        board: chess.Board,
        limit: chess.engine.Limit,
        multipv: int = 4,
    ) -> list[dict]:
        legal = list(board.legal_moves)
        if not legal:
            return []
        if self.script_fn is not None:
            return self.script_fn(board, legal, multipv)

        # Default: return up to `multipv` legal moves with flat 15cp eval
        infos = []
        for idx, mv in enumerate(legal[:multipv]):
            infos.append(
                {
                    "pv": [mv],
                    "score": chess.engine.PovScore(chess.engine.Cp(15 - idx * 5), chess.WHITE),
                }
            )
        return infos


def test_find_stockfish_missing_explicit_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        find_stockfish(str(tmp_path / "nonexistent-stockfish"))


def test_find_stockfish_executable(tmp_path: Path) -> None:
    exe = tmp_path / "stockfish"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    assert find_stockfish(str(exe)) == str(exe)


def test_format_helpers() -> None:
    assert format_eval(125) == "+1.25"
    assert format_eval(-40) == "-0.40"
    assert format_eval(0) == "0.00"
    assert format_eval(10000, mate_in=3) == "+M3"
    assert format_eval(-10000, mate_in=-2) == "-M2"
    assert format_eval(10000, mate_in=0) == "#"

    assert format_move_label(14, chess.WHITE, "Qg4", "blunder") == "14. Qg4??"
    assert format_move_label(14, chess.BLACK, "Nxf2", "mistake") == "14... Nxf2?"
    assert format_move_label(14, chess.WHITE, "d5") == "14. d5"


def test_narrate_inflection_and_fork() -> None:
    # Position where White plays a move leaving a rook undefended
    board_before = chess.Board("4k3/8/8/8/8/8/4R3/4K3 w - - 0 20")
    played_mv = chess.Move.from_uci("e2e7")  # Moves rook to e7 (attacked by black king on e8, undefended)
    best_mv = chess.Move.from_uci("e2e1")
    board_after = board_before.copy()
    board_after.push(played_mv)

    inflection = Moment(
        ply=39,
        move_number=20,
        turn=chess.WHITE,
        kind="inflection",
        severity="blunder",
        fen_before=board_before.fen(),
        fen_after=board_after.fen(),
        played_uci=played_mv.uci(),
        played_san=board_before.san(played_mv),
        eval_before_cp=450,
        eval_after_cp=0,
        eval_swing_cp=450,
        mate_before=None,
        mate_after=None,
        candidates=[
            CandidateLine(1, best_mv.uci(), board_before.san(best_mv), 450, None, [board_before.san(best_mv)]),
            CandidateLine(2, played_mv.uci(), board_before.san(played_mv), 0, None, [board_before.san(played_mv)]),
        ],
    )
    narr = narrate_moment(inflection)
    assert narr.headline == "Blunder"
    assert "20. Re7+??" in narr.body
    assert "undefended" in narr.body
    assert "20. Re1+" in narr.body

    # Stylistic fork moment where played move is outside the fork list
    fork_board = chess.Board("rnbq1rk1/ppp1ppbp/5np1/3p4/2PP1B2/2N2N2/PP2PPPP/R2QKB1R w KQ - 2 6")
    m1 = chess.Move.from_uci("a1c1")  # Rc1
    m2 = chess.Move.from_uci("e2e3")  # e3
    played_outside = chess.Move.from_uci("d1b3")  # Qb3
    after_fork = fork_board.copy()
    after_fork.push(played_outside)

    fork_moment = Moment(
        ply=11,
        move_number=6,
        turn=chess.WHITE,
        kind="fork",
        severity="stylistic_fork",
        fen_before=fork_board.fen(),
        fen_after=after_fork.fen(),
        played_uci=played_outside.uci(),
        played_san=fork_board.san(played_outside),
        eval_before_cp=14,
        eval_after_cp=-10,
        eval_swing_cp=24,
        mate_before=None,
        mate_after=None,
        candidates=[
            CandidateLine(1, m1.uci(), "Rc1", 14, None, ["Rc1"]),
            CandidateLine(2, m2.uci(), "e3", -4, None, ["e3"]),
        ],
        fork_moves=[
            CandidateLine(1, m1.uci(), "Rc1", 14, None, ["Rc1"]),
            CandidateLine(2, m2.uci(), "e3", -4, None, ["e3"]),
        ],
    )
    fork_narr = narrate_moment(fork_moment)
    assert fork_narr.headline == "Stylistic Fork"
    assert "c-file" in fork_narr.candidate_notes[0][2]
    assert "supports the center on d4" in fork_narr.candidate_notes[1][2]
    assert fork_narr.candidate_notes[2][0] == "Qb3 [played]"
    assert "develops the queen actively to b3" in fork_narr.candidate_notes[2][2]
    assert "b7" in fork_narr.candidate_notes[2][2]
    svg = render_board_svg(fork_moment)
    assert "#d97706" in svg


def test_analyze_pgn_filters_inflections_and_forks(tmp_path: Path) -> None:
    sample_pgn = Path(__file__).parent / "sample.pgn"
    exe = tmp_path / "stockfish"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)

    def scripted_eval(board: chess.Board, legal: list[chess.Move], multipv: int) -> list[dict]:
        ply = board.ply()
        # Simulate an opening fork at ply 12 (should be skipped) and a middlegame fork at ply 18
        if ply in (12, 18):
            cands = []
            for idx, mv in enumerate(legal[:multipv]):
                cp = 30 - idx * 10  # All within 30cp
                cands.append({"pv": [mv], "score": chess.engine.PovScore(chess.engine.Cp(cp), chess.WHITE)})
            return cands
        if ply == 20:
            # 11. Bg5 (c1g5) is played at board.ply() == 20 (1-based ply 21, White to move)
            best = next(mv for mv in legal if mv.uci() != "c1g5")
            return [
                {"pv": [best], "score": chess.engine.PovScore(chess.engine.Cp(0), chess.WHITE)},
                {"pv": [chess.Move.from_uci("c1g5")], "score": chess.engine.PovScore(chess.engine.Cp(-220), chess.WHITE)},
            ]
        if ply == 21:
            # After 11. Bg5, eval dropped to -220 for White
            return [
                {"pv": [legal[0]], "score": chess.engine.PovScore(chess.engine.Cp(-220), chess.WHITE)},
            ]
        return [
            {"pv": [legal[0]], "score": chess.engine.PovScore(chess.engine.Cp(15), chess.WHITE)},
        ]

    with patch("harold.scout.chess.engine.SimpleEngine.popen_uci", return_value=FakeEngine(scripted_eval)):
        analysis = analyze_pgn(
            sample_pgn,
            engine_path=str(exe),
            depth=8,
            swing_threshold_cp=100,
            fork_threshold_cp=30,
        )

    assert analysis.total_plies == 82
    assert analysis.headers["White"] == "Donald Byrne"
    assert analysis.headers["Black"] == "Robert James Fischer"
    kinds = [(m.ply, m.kind) for m in analysis.moments]
    assert (19, "fork") in kinds
    assert (21, "inflection") in kinds
    # Opening plies (<= 16) must not be surfaced as stylistic forks
    assert not any(m.kind == "fork" and m.ply <= 16 for m in analysis.moments)


def test_pdf_compilation_end_to_end(tmp_path: Path) -> None:
    sample_pgn = Path(__file__).parent / "sample.pgn"
    exe = tmp_path / "stockfish"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    out_pdf = tmp_path / "byrne_fischer.pdf"

    def scripted_eval(board: chess.Board, legal: list[chess.Move], multipv: int) -> list[dict]:
        ply = board.ply()
        if ply == 14:
            return [
                {"pv": [mv], "score": chess.engine.PovScore(chess.engine.Cp(20 - i * 8), chess.WHITE)}
                for i, mv in enumerate(legal[:multipv])
            ]
        if ply == 32:
            # Simulate a major inflection point
            return [
                {"pv": [legal[0]], "score": chess.engine.PovScore(chess.engine.Cp(180), chess.WHITE)},
            ]
        if ply == 33:
            return [
                {"pv": [legal[0]], "score": chess.engine.PovScore(chess.engine.Cp(-250), chess.WHITE)},
            ]
        return [
            {"pv": [legal[0]], "score": chess.engine.PovScore(chess.engine.Cp(10), chess.WHITE)},
        ]

    with patch("harold.scout.chess.engine.SimpleEngine.popen_uci", return_value=FakeEngine(scripted_eval)):
        rc = main(
            [
                "analyze",
                str(sample_pgn),
                "-o",
                str(out_pdf),
                "--engine",
                str(exe),
                "--quiet",
            ]
        )

    assert rc == 0
    assert out_pdf.is_file()
    pdf_bytes = out_pdf.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 5_000


def test_render_board_svg_and_empty_report(tmp_path: Path) -> None:
    analysis = GameAnalysis(
        headers={"White": "Alice & Co", "Black": "Bob <GM>", "Result": "1/2-1/2"},
        total_plies=10,
        total_moves=5,
        moments=[],
        eval_history=[(0, 15), (10, 0)],
        engine_name="Stockfish 17",
    )
    html_str = build_report_html(analysis)
    assert "Alice &amp; Co" in html_str
    assert "Bob &lt;GM&gt;" in html_str
    assert "No major inflection points" in html_str
    assert "harold v0.2.0" in html_str
    assert "Engine: Stockfish 17" in html_str

    out = compile_pdf(analysis, tmp_path / "empty.pdf")
    assert out.is_file()
    assert out.read_bytes().startswith(b"%PDF-")
