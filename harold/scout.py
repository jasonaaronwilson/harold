"""Stockfish UCI driver (MultiPV=4) and high-signal moment filtering."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

import chess
import chess.engine
import chess.pgn

MATE_SCORE_CP = 100_000
DEFAULT_STOCKFISH_PATHS = (
    "/usr/games/stockfish",
    "/usr/bin/stockfish",
    "/usr/local/bin/stockfish",
)


@dataclass(frozen=True)
class CandidateLine:
    """A single MultiPV candidate line from Stockfish."""

    rank: int
    uci: str
    san: str
    eval_cp: int  # White's perspective
    mate_in: int | None  # White's perspective (+ White mates, - Black mates)
    pv_san: list[str] = field(default_factory=list)


@dataclass
class Moment:
    """A filtered high-signal moment in the game."""

    ply: int
    move_number: int
    turn: chess.Color
    kind: Literal["inflection", "fork", "critical"]
    severity: str
    fen_before: str
    fen_after: str
    played_uci: str
    played_san: str
    eval_before_cp: int
    eval_after_cp: int
    eval_swing_cp: int  # Centipawn loss from the moving side's perspective
    mate_before: int | None
    mate_after: int | None
    candidates: list[CandidateLine]
    fork_moves: list[CandidateLine] = field(default_factory=list)


@dataclass
class GameAnalysis:
    """Complete analysis output for a single chess game."""

    headers: dict[str, str]
    total_plies: int
    total_moves: int
    moments: list[Moment]
    eval_history: list[tuple[int, int]]  # (ply, eval_cp from White's perspective)
    engine_name: str = "Unknown"


def find_stockfish(explicit_path: str | None = None) -> str:
    """Locate a Stockfish UCI binary or raise FileNotFoundError."""
    if explicit_path:
        p = Path(explicit_path).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        resolved = shutil.which(explicit_path)
        if resolved:
            return resolved
        raise FileNotFoundError(
            f"Stockfish binary not found or not executable at: {explicit_path}"
        )

    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path:
        p = Path(env_path).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        resolved = shutil.which(env_path)
        if resolved:
            return resolved

    which_path = shutil.which("stockfish")
    if which_path:
        return which_path

    for candidate in DEFAULT_STOCKFISH_PATHS:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate

    raise FileNotFoundError(
        "Could not find Stockfish binary. Install it (e.g. `sudo apt install stockfish`), "
        "set STOCKFISH_PATH, or pass --engine /path/to/stockfish."
    )


def _pv_to_san(board: chess.Board, pv: list[chess.Move], max_plies: int = 5) -> list[str]:
    """Convert a UCI move list into SAN strings without mutating the input board."""
    tmp = board.copy(stack=False)
    sans: list[str] = []
    for mv in pv[:max_plies]:
        if mv not in tmp.legal_moves:
            break
        sans.append(tmp.san(mv))
        tmp.push(mv)
    return sans


def _analyse_position(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    limit: chess.engine.Limit,
    multipv: int = 4,
) -> list[CandidateLine]:
    """Run MultiPV analysis on a position and return normalized CandidateLine objects."""
    if board.is_game_over():
        return []

    raw = engine.analyse(board, limit, multipv=multipv)
    infos = raw if isinstance(raw, list) else [raw]

    candidates: list[CandidateLine] = []
    for idx, info in enumerate(infos, start=1):
        pv = info.get("pv") or []
        score = info.get("score")
        if not pv or score is None:
            continue
        white_score = score.white()
        mate_in = white_score.mate()
        eval_cp = white_score.score(mate_score=MATE_SCORE_CP)
        if eval_cp is None:
            eval_cp = 0
        first_move = pv[0]
        if first_move not in board.legal_moves:
            continue
        candidates.append(
            CandidateLine(
                rank=idx,
                uci=first_move.uci(),
                san=board.san(first_move),
                eval_cp=int(eval_cp),
                mate_in=mate_in,
                pv_san=_pv_to_san(board, pv),
            )
        )
    return candidates


def _mover_eval(eval_cp: int, turn: chess.Color) -> int:
    """Return centipawn evaluation from the moving side's perspective."""
    return eval_cp if turn == chess.WHITE else -eval_cp


def _is_obvious_recapture(
    board_before: chess.Board,
    move: chess.Move,
    prev_move: chess.Move | None,
) -> bool:
    """Return True if move is a routine recapture on the square of the opponent's last move."""
    if prev_move is None or move.to_square != prev_move.to_square:
        return False
    if not board_before.is_capture(move):
        return False
    # If the recapturing piece is a pawn or recapturing on an undefended square, it's routine
    mover = board_before.turn
    if not board_before.attackers(not mover, move.to_square):
        return True
    piece = board_before.piece_at(move.from_square)
    captured = board_before.piece_at(move.to_square)
    if piece is not None and captured is not None:
        order = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}
        return order.get(piece.piece_type, 0) <= order.get(captured.piece_type, 0)
    return False


def _classify_inflection(
    loss_cp: int,
    eval_before_cp: int,
    eval_after_cp: int,
    mate_before: int | None,
    mate_after: int | None,
    turn: chess.Color,
    swing_threshold_cp: int,
) -> str | None:
    """Classify whether a move is a high-signal inflection point."""
    # Tighter mop-up cutoff: skip positions already beyond +/-450 cp unless
    # the played move swings the evaluation back inside +/-300 cp.
    if mate_before is None and abs(eval_before_cp) > 450:
        swung_back = mate_after is None and abs(eval_after_cp) <= 300
        if not swung_back:
            return None

    mover_sign = 1 if turn == chess.WHITE else -1
    blundered_mate = (
        mate_before is not None
        and mate_before * mover_sign > 0
        and (mate_after is None or (mate_after != 0 and mate_after * mover_sign <= 0))
    )
    walked_into_mate = (
        mate_after is not None
        and mate_after != 0
        and mate_after * mover_sign < 0
        and (mate_before is None or mate_before * mover_sign >= 0)
    )

    if blundered_mate or walked_into_mate or loss_cp >= max(200, swing_threshold_cp * 2):
        return "blunder"
    if loss_cp >= swing_threshold_cp:
        mover_before = _mover_eval(eval_before_cp, turn)
        if mover_before >= 150:
            return "missed_tactic"
        return "mistake"
    return None


def _select_top_moments(moments: list[Moment], max_moments: int | None) -> list[Moment]:
    """Keep high-signal moments balanced across game phases, preserving chronological order."""
    if max_moments is None or max_moments <= 0 or len(moments) <= max_moments:
        return moments

    def priority(m: Moment) -> tuple[int, int]:
        if m.kind == "inflection":
            rank = 3 if m.severity == "blunder" else 2
            return (rank, m.eval_swing_cp)
        if m.kind == "critical":
            gap = 0
            if len(m.candidates) >= 2:
                gap = abs(m.candidates[0].eval_cp - m.candidates[1].eval_cp)
            return (2, gap)
        return (1, len(m.fork_moves) * 100)

    # Bucket by game phase: early (<=20), late middlegame (21-35), endgame (36+)
    buckets: list[list[Moment]] = [[], [], []]
    for m in moments:
        if m.move_number <= 20:
            buckets[0].append(m)
        elif m.move_number <= 35:
            buckets[1].append(m)
        else:
            buckets[2].append(m)

    for b in buckets:
        b.sort(key=priority, reverse=True)

    selected: list[Moment] = []
    # Round-robin across non-empty phase buckets so no single phase crowds out the rest
    while len(selected) < max_moments and any(buckets):
        for b in buckets:
            if b and len(selected) < max_moments:
                selected.append(b.pop(0))

    return sorted(selected, key=lambda m: m.ply)


def analyze_pgn(
    pgn_path: str | Path,
    engine_path: str | None = None,
    depth: int | None = 12,
    time_limit: float | None = None,
    multipv: int = 4,
    swing_threshold_cp: int = 100,
    fork_threshold_cp: int = 30,
    fork_min_ply: int = 16,
    max_moments: int | None = 14,
    game_index: int = 0,
    progress_cb: Callable[[int, int], None] | None = None,
) -> GameAnalysis:
    """Parse a PGN file, run Stockfish MultiPV=4 analysis, and filter key moments."""
    pgn_file = Path(pgn_path)
    if not pgn_file.is_file():
        raise FileNotFoundError(f"PGN file not found: {pgn_path}")

    with pgn_file.open("r", encoding="utf-8", errors="replace") as fh:
        game = None
        for idx in range(game_index + 1):
            game = chess.pgn.read_game(fh)
            if game is None:
                raise ValueError(
                    f"Game index {game_index} not found in {pgn_path} "
                    f"(file contains {idx} game(s))."
                )

    assert game is not None
    moves = list(game.mainline_moves())
    if not moves:
        raise ValueError(f"No mainline moves found in {pgn_path}.")

    limit = (
        chess.engine.Limit(time=time_limit)
        if time_limit is not None
        else chess.engine.Limit(depth=depth or 12)
    )

    resolved_engine = find_stockfish(engine_path)
    total_plies = len(moves)

    board = game.board()
    positions: list[tuple[chess.Board, chess.Move | None]] = [(board.copy(), None)]
    for mv in moves:
        board.push(mv)
        positions.append((board.copy(), mv))

    analyses: list[list[CandidateLine]] = []
    engine_name = "Stockfish"
    with chess.engine.SimpleEngine.popen_uci(resolved_engine) as engine:
        raw_id = getattr(engine, "id", None)
        if isinstance(raw_id, dict) and raw_id.get("name"):
            engine_name = str(raw_id["name"])
        for idx, (pos_board, _mv) in enumerate(positions):
            analyses.append(_analyse_position(engine, pos_board, limit, multipv=multipv))
            if progress_cb is not None:
                progress_cb(idx + 1, len(positions))

    moments: list[Moment] = []
    eval_history: list[tuple[int, int]] = []

    if analyses[0]:
        eval_history.append((0, analyses[0][0].eval_cp))

    for ply_idx, mv in enumerate(moves):
        ply = ply_idx + 1
        move_number = (ply_idx // 2) + 1
        board_before, prev_move = positions[ply_idx]
        board_after, _ = positions[ply_idx + 1]
        turn = board_before.turn
        played_san = board_before.san(mv)
        played_uci = mv.uci()

        if board_after.is_checkmate():
            mate_val = MATE_SCORE_CP if turn == chess.WHITE else -MATE_SCORE_CP
            eval_history.append((ply, mate_val))
            continue

        cands_before = analyses[ply_idx]
        cands_after = analyses[ply_idx + 1]

        if not cands_before:
            continue

        best_before = cands_before[0]
        eval_before_cp = best_before.eval_cp
        mate_before = best_before.mate_in

        if cands_after:
            eval_after_cp = cands_after[0].eval_cp
            mate_after = cands_after[0].mate_in
        else:
            eval_after_cp = 0
            mate_after = None

        eval_history.append((ply, eval_after_cp))

        mover_before = _mover_eval(eval_before_cp, turn)
        mover_after = _mover_eval(eval_after_cp, turn)
        loss_cp = max(0, mover_before - mover_after)

        # If the player played the engine's #1 move, do not flag as an error.
        if played_uci == best_before.uci:
            severity = None
        else:
            severity = _classify_inflection(
                loss_cp=loss_cp,
                eval_before_cp=eval_before_cp,
                eval_after_cp=eval_after_cp,
                mate_before=mate_before,
                mate_after=mate_after,
                turn=turn,
                swing_threshold_cp=swing_threshold_cp,
            )

        if severity is not None:
            moments.append(
                Moment(
                    ply=ply,
                    move_number=move_number,
                    turn=turn,
                    kind="inflection",
                    severity=severity,
                    fen_before=board_before.fen(),
                    fen_after=board_after.fen(),
                    played_uci=played_uci,
                    played_san=played_san,
                    eval_before_cp=eval_before_cp,
                    eval_after_cp=eval_after_cp,
                    eval_swing_cp=loss_cp,
                    mate_before=mate_before,
                    mate_after=mate_after,
                    candidates=cands_before,
                )
            )
            continue

        # Check for Critical Find / Only Move in non-mop-up, non-trivial positions.
        played_cand = next((c for c in cands_before if c.uci == played_uci), None)
        if (
            board_before.legal_moves.count() > 1
            and mate_before is None
            and abs(eval_before_cp) <= 450
            and not (board_before.is_check() and abs(eval_before_cp) > 350)
            and played_cand is not None
            and (_mover_eval(best_before.eval_cp, turn) - _mover_eval(played_cand.eval_cp, turn)) <= 15
            and len(cands_before) >= 2
            and (_mover_eval(best_before.eval_cp, turn) - _mover_eval(cands_before[1].eval_cp, turn)) >= 150
            and not _is_obvious_recapture(board_before, mv, prev_move)
        ):
            moments.append(
                Moment(
                    ply=ply,
                    move_number=move_number,
                    turn=turn,
                    kind="critical",
                    severity="critical_find",
                    fen_before=board_before.fen(),
                    fen_after=board_after.fen(),
                    played_uci=played_uci,
                    played_san=played_san,
                    eval_before_cp=eval_before_cp,
                    eval_after_cp=eval_after_cp,
                    eval_swing_cp=loss_cp,
                    mate_before=mate_before,
                    mate_after=mate_after,
                    candidates=cands_before,
                )
            )
            continue

        # Check for "Nearly Equal" Stylistic Fork after the opening phase.
        if (
            ply > fork_min_ply
            and mate_before is None
            and abs(eval_before_cp) <= 200
            and len(cands_before) >= 2
        ):
            fork_moves = [
                c
                for c in cands_before
                if c.mate_in is None
                and (_mover_eval(best_before.eval_cp, turn) - _mover_eval(c.eval_cp, turn))
                <= fork_threshold_cp
            ]
            if len(fork_moves) >= 2:
                moments.append(
                    Moment(
                        ply=ply,
                        move_number=move_number,
                        turn=turn,
                        kind="fork",
                        severity="stylistic_fork",
                        fen_before=board_before.fen(),
                        fen_after=board_after.fen(),
                        played_uci=played_uci,
                        played_san=played_san,
                        eval_before_cp=eval_before_cp,
                        eval_after_cp=eval_after_cp,
                        eval_swing_cp=loss_cp,
                        mate_before=mate_before,
                        mate_after=mate_after,
                        candidates=cands_before,
                        fork_moves=fork_moves,
                    )
                )

    filtered_moments = _select_top_moments(moments, max_moments=max_moments)
    headers = {k: str(v) for k, v in game.headers.items()}

    return GameAnalysis(
        headers=headers,
        total_plies=total_plies,
        total_moves=(total_plies + 1) // 2,
        moments=filtered_moments,
        eval_history=eval_history,
        engine_name=engine_name,
    )
