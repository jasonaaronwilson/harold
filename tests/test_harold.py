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


def test_king_edge_square_not_centralized_and_critical_find() -> None:
    from harold.narrator import _describe_move_character

    king_board = chess.Board("6k1/8/8/8/8/8/7K/8 w - - 0 40")
    kh3 = chess.Move.from_uci("h2h3")
    desc = _describe_move_character(king_board, kh3)
    assert "centralizes" not in desc
    assert "steps the king to h3" in desc

    # Critical find moment
    crit_board = chess.Board("r2qr1k1/pp1nbppp/2p1bn2/3p4/3P4/2NBPN2/PPQ2PPP/R1B2RK1 b - - 0 11")
    m1 = chess.Move.from_uci("f6e4")
    m2 = chess.Move.from_uci("d8c7")
    after_crit = crit_board.copy()
    after_crit.push(m1)
    crit_moment = Moment(
        ply=22,
        move_number=11,
        turn=chess.BLACK,
        kind="critical",
        severity="critical_find",
        fen_before=crit_board.fen(),
        fen_after=after_crit.fen(),
        played_uci=m1.uci(),
        played_san=crit_board.san(m1),
        eval_before_cp=-180,
        eval_after_cp=-180,
        eval_swing_cp=0,
        mate_before=None,
        mate_after=None,
        candidates=[
            CandidateLine(1, m1.uci(), crit_board.san(m1), -180, None, [crit_board.san(m1)]),
            CandidateLine(2, m2.uci(), crit_board.san(m2), 40, None, [crit_board.san(m2)]),
        ],
    )
    crit_narr = narrate_moment(crit_moment)
    assert crit_narr.headline == "Critical Find"
    assert "only move" in crit_narr.body
    assert "2.20 pawns" in crit_narr.body
    assert "#16a34a" in render_board_svg(crit_moment)


def test_checkmate_not_flagged_and_mopup_cutoff(tmp_path: Path) -> None:
    sample_pgn = Path(__file__).parent / "sample.pgn"
    exe = tmp_path / "stockfish"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)

    def scripted_eval(board: chess.Board, legal: list[chess.Move], multipv: int) -> list[dict]:
        ply = board.ply()
        # Ply 44 (before 23. Kg1, in check at -449 cp): routine check evasion >350cp should be skipped
        if ply == 44:
            return [
                {"pv": [chess.Move.from_uci("f1g1")], "score": chess.engine.PovScore(chess.engine.Cp(-449), chess.WHITE)},
                {"pv": [chess.Move.from_uci("d1d3")], "score": chess.engine.PovScore(chess.engine.Cp(-700), chess.WHITE)},
            ]
        if ply == 45:
            return [
                {"pv": [legal[0]], "score": chess.engine.PovScore(chess.engine.Cp(-449), chess.WHITE)},
            ]
        # Ply 60: mop-up (-600 -> -500) should be skipped
        if ply == 60:
            best = next(mv for mv in legal if mv != chess.Move.from_uci("f3e5"))
            return [
                {"pv": [best], "score": chess.engine.PovScore(chess.engine.Cp(-600), chess.WHITE)},
                {"pv": [legal[0]], "score": chess.engine.PovScore(chess.engine.Cp(-500), chess.WHITE)},
            ]
        if ply == 61:
            return [
                {"pv": [legal[0]], "score": chess.engine.PovScore(chess.engine.Cp(-480), chess.WHITE)},
            ]
        # Ply 81 (before 41... Rc2#): mate in 1 for Black
        if ply == 81:
            return [
                {"pv": [legal[0]], "score": chess.engine.PovScore(chess.engine.Mate(-1), chess.WHITE)},
            ]
        return [
            {"pv": [legal[0]], "score": chess.engine.PovScore(chess.engine.Cp(10), chess.WHITE)},
        ]

    with patch("harold.scout.chess.engine.SimpleEngine.popen_uci", return_value=FakeEngine(scripted_eval)):
        analysis = analyze_pgn(sample_pgn, engine_path=str(exe), depth=8)

    # 41... Rc2# (ply 82) must never be flagged as a blunder/inflection
    assert not any(m.ply == 82 for m in analysis.moments)
    # Routine check evasion beyond +/-350 cp at ply 45 (23. Kg1) must be skipped
    assert not any(m.ply == 45 for m in analysis.moments)
    # Mop-up at ply 61 must be skipped
    assert not any(m.ply == 61 for m in analysis.moments)


def test_phase_balanced_selection_and_hanging_capture() -> None:
    from harold.narrator import _describe_move_character
    from harold.scout import _select_top_moments

    def make_dummy_moment(ply: int, move_num: int, swing: int) -> Moment:
        return Moment(
            ply=ply,
            move_number=move_num,
            turn=chess.WHITE,
            kind="inflection",
            severity="blunder",
            fen_before=chess.STARTING_FEN,
            fen_after=chess.STARTING_FEN,
            played_uci="e2e4",
            played_san="e4",
            eval_before_cp=0,
            eval_after_cp=-swing,
            eval_swing_cp=swing,
            mate_before=None,
            mate_after=None,
            candidates=[],
        )

    # 3 early moments (swing 250) and 6 endgame moments (swing 500) with max_moments=4
    pool = [
        make_dummy_moment(20, 10, 250),
        make_dummy_moment(22, 11, 240),
        make_dummy_moment(50, 25, 300),
        make_dummy_moment(72, 36, 500),
        make_dummy_moment(74, 37, 500),
        make_dummy_moment(76, 38, 500),
        make_dummy_moment(78, 39, 500),
    ]
    selected = _select_top_moments(pool, max_moments=4)
    move_nums = [m.move_number for m in selected]
    assert any(n <= 20 for n in move_nums)
    assert any(21 <= n <= 35 for n in move_nums)
    assert any(n >= 36 for n in move_nums)

    # Best move captures undefended rook on a8; played move fails to take it
    board_before = chess.Board("r3k3/8/8/8/8/8/8/R3K3 w - - 0 25")
    best_mv = chess.Move.from_uci("a1a8")
    played_mv = chess.Move.from_uci("e1e2")
    board_after = board_before.copy()
    board_after.push(played_mv)
    m = Moment(
        ply=49,
        move_number=25,
        turn=chess.WHITE,
        kind="inflection",
        severity="blunder",
        fen_before=board_before.fen(),
        fen_after=board_after.fen(),
        played_uci=played_mv.uci(),
        played_san="Ke2",
        eval_before_cp=500,
        eval_after_cp=0,
        eval_swing_cp=500,
        mate_before=None,
        mate_after=None,
        candidates=[
            CandidateLine(1, best_mv.uci(), "Rxa8+", 500, None, ["Rxa8+"]),
            CandidateLine(2, played_mv.uci(), "Ke2", 0, None, ["Ke2"]),
        ],
    )
    narr = narrate_moment(m)
    assert "misses the free rook on a8" in narr.body

    # Knight landing on an attacked, undefended square must not be praised for "forking"
    hang_board = chess.Board("4k3/8/r7/8/1b6/8/4N3/4K3 w - - 0 20")
    hang_mv = chess.Move.from_uci("e2c3")  # Attacks a6? no, let's check c3: attacks a4/b5/d5/e4; put pieces on d5/e4?
    # Better: knight on f3 -> d4 attacking c6 (rook) and e6 (queen), while d4 is attacked by c5 pawn and undefended
    hang_board = chess.Board("4k3/8/2r1q3/2p5/8/5N2/8/4K3 w - - 0 20")
    hang_mv = chess.Move.from_uci("f3d4")
    hang_desc = _describe_move_character(hang_board, hang_mv)
    assert "forks" not in hang_desc
