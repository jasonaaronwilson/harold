"""Deterministic board-feature extraction and template-driven chess commentary."""

from __future__ import annotations

from dataclasses import dataclass

import chess

from harold.scout import CandidateLine, Moment

PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}

CENTRAL_SQUARES = chess.SquareSet(
    [chess.D4, chess.D5, chess.E4, chess.E5]
)
EXTENDED_CENTER = chess.SquareSet(
    [chess.C4, chess.C5, chess.D4, chess.D5, chess.E4, chess.E5, chess.F4, chess.F5]
)


@dataclass(frozen=True)
class MomentNarrative:
    """Human-readable commentary for a single filtered moment."""

    headline: str
    move_label: str
    eval_summary: str
    body: str
    candidate_notes: list[tuple[str, str, str]]


def format_eval(eval_cp: int, mate_in: int | None = None) -> str:
    """Format centipawn or mate score from White's perspective."""
    if mate_in is not None:
        if mate_in == 0:
            return "#"
        return f"+M{mate_in}" if mate_in > 0 else f"-M{abs(mate_in)}"
    if eval_cp == 0:
        return "0.00"
    return f"{eval_cp / 100:+.2f}"


def format_move_label(
    move_number: int,
    turn: chess.Color,
    san: str,
    severity: str | None = None,
) -> str:
    """Format move number and SAN with optional annotation glyph."""
    prefix = f"{move_number}." if turn == chess.WHITE else f"{move_number}..."
    suffix = ""
    if severity == "blunder":
        suffix = "??"
    elif severity in ("mistake", "missed_tactic"):
        suffix = "?"
    return f"{prefix} {san}{suffix}"


def _is_passed_pawn(board: chess.Board, sq: chess.Square, color: chess.Color) -> bool:
    """Return True if the pawn on sq has no opposing pawns ahead on same/adjacent files."""
    file_idx = chess.square_file(sq)
    rank_idx = chess.square_rank(sq)
    enemy_pawns = board.pieces(chess.PAWN, not color)

    for ep in enemy_pawns:
        ef = chess.square_file(ep)
        er = chess.square_rank(ep)
        if abs(ef - file_idx) <= 1:
            if color == chess.WHITE and er > rank_idx:
                return False
            if color == chess.BLACK and er < rank_idx:
                return False
    return True


def _king_zone_pressure(board: chess.Board, defender: chess.Color) -> int:
    """Count enemy attacks on the defender's king and its 8 adjacent squares."""
    king_sq = board.king(defender)
    if king_sq is None:
        return 0
    zone = chess.BB_KING_ATTACKS[king_sq] | chess.BB_SQUARES[king_sq]
    attacker = not defender
    pressure = 0
    for sq in chess.SquareSet(zone):
        if board.is_attacked_by(attacker, sq):
            pressure += 1
    return pressure


def _vulnerable_friendly_pieces(board: chess.Board, color: chess.Color) -> list[str]:
    """Identify friendly non-pawn pieces that are hanging or attacked by lesser pieces."""
    issues: list[str] = []
    for piece_type in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
        for sq in board.pieces(piece_type, color):
            attackers = board.attackers(not color, sq)
            if not attackers:
                continue
            defenders = board.attackers(color, sq)
            min_attacker_val = min(
                PIECE_VALUES[board.piece_at(a).piece_type]  # type: ignore[union-attr]
                for a in attackers
            )
            own_val = PIECE_VALUES[piece_type]
            sq_name = chess.square_name(sq)
            piece_name = chess.piece_name(piece_type)
            if not defenders:
                issues.append(f"leaves the {piece_name} on {sq_name} undefended")
            elif min_attacker_val < own_val:
                issues.append(
                    f"exposes the {piece_name} on {sq_name} to a lesser piece"
                )
    return issues


def _double_attack_targets(
    board_after: chess.Board,
    moved_to: chess.Square,
    mover: chess.Color,
) -> list[str]:
    """Return enemy high-value or undefended pieces attacked by the moved piece."""
    targets: list[str] = []
    for sq in board_after.attacks(moved_to):
        target = board_after.piece_at(sq)
        if target is None or target.color == mover or target.piece_type == chess.PAWN:
            continue
        is_undefended = not board_after.attackers(not mover, sq)
        is_valuable = PIECE_VALUES[target.piece_type] >= 5 or target.piece_type == chess.KING
        if is_undefended or is_valuable:
            targets.append(f"{chess.piece_name(target.piece_type)} on {chess.square_name(sq)}")
    return targets


def _newly_pinned_enemy_pieces(
    board_before: chess.Board,
    board_after: chess.Board,
    mover: chess.Color,
) -> list[str]:
    """Return enemy pieces that became pinned after the move."""
    enemy = not mover
    pinned: list[str] = []
    for piece_type in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
        for sq in board_after.pieces(piece_type, enemy):
            if board_after.is_pinned(enemy, sq) and not board_before.is_pinned(enemy, sq):
                pinned.append(f"{chess.piece_name(piece_type)} on {chess.square_name(sq)}")
    return pinned


def _is_knight_outpost(board: chess.Board, sq: chess.Square, color: chess.Color) -> bool:
    """Return True if sq is on ranks 4-6 (3-5 for Black), supported by a pawn, and safe from enemy pawns."""
    rank = chess.square_rank(sq)
    file_idx = chess.square_file(sq)
    if color == chess.WHITE and rank not in (3, 4, 5):
        return False
    if color == chess.BLACK and rank not in (2, 3, 4):
        return False

    supported_by_pawn = any(
        (p := board.piece_at(a)) is not None and p.piece_type == chess.PAWN
        for a in board.attackers(color, sq)
    )
    if not supported_by_pawn:
        return False

    for ep in board.pieces(chess.PAWN, not color):
        ef = chess.square_file(ep)
        er = chess.square_rank(ep)
        if abs(ef - file_idx) == 1:
            if color == chess.WHITE and er > rank:
                return False
            if color == chess.BLACK and er < rank:
                return False
    return True


def _targets_on_enemy_camp(
    board_after: chess.Board,
    moved_to: chess.Square,
    mover: chess.Color,
) -> list[str]:
    """Return notable enemy pawns/pieces attacked from moved_to."""
    enemy = not mover
    hits: list[str] = []
    pressured_pawns: list[str] = []
    for sq in board_after.attacks(moved_to):
        target = board_after.piece_at(sq)
        if target is None or target.color != enemy:
            continue
        is_undefended = not board_after.attackers(enemy, sq)
        if target.piece_type == chess.PAWN:
            sq_name = chess.square_name(sq)
            if is_undefended:
                hits.append(sq_name)
            elif sq_name in ("b7", "f7", "c7", "b2", "f2", "c2", "d5", "e5", "d4", "e4"):
                pressured_pawns.append(sq_name)
        elif target.piece_type in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT) and (
            is_undefended or PIECE_VALUES[target.piece_type] >= 5
        ):
            hits.append(f"{chess.piece_name(target.piece_type)} on {chess.square_name(sq)}")
    return hits or pressured_pawns


def _describe_move_character(board_before: chess.Board, move: chess.Move) -> str:
    """Return a concise, deterministic strategic/tactical description of a candidate move."""
    mover = board_before.turn
    piece = board_before.piece_at(move.from_square)
    board_after = board_before.copy(stack=False)
    board_after.push(move)

    if board_after.is_checkmate():
        return "delivers checkmate"

    if board_before.is_kingside_castling(move):
        return "castles kingside for king safety and rook connection"
    if board_before.is_queenside_castling(move):
        return "castles queenside, bringing the rook to the d-file"

    tags: list[str] = []

    if move.promotion:
        tags.append(f"promotes to a {chess.piece_name(move.promotion)}")

    if board_before.is_capture(move):
        captured = board_before.piece_at(move.to_square)
        cap_name = "pawn" if captured is None else chess.piece_name(captured.piece_type)
        tags.append(f"captures the {cap_name} on {chess.square_name(move.to_square)}")

    if board_after.is_check():
        tags.append("gives check")

    moved_sq_hanging = bool(board_after.attackers(not mover, move.to_square)) and not bool(
        board_after.attackers(mover, move.to_square)
    )
    targets = _double_attack_targets(board_after, move.to_square, mover)
    if len(targets) >= 2 and not moved_sq_hanging:
        tags.append(f"forks the {targets[0]} and {targets[1]}")

    pinned = _newly_pinned_enemy_pieces(board_before, board_after, mover)
    if pinned:
        tags.append(f"pins the {pinned[0]}")

    if piece is not None:
        from_rank = chess.square_rank(move.from_square)
        to_file = chess.square_file(move.to_square)
        to_rank = chess.square_rank(move.to_square)
        file_letter = chess.FILE_NAMES[to_file]
        back_rank = 0 if mover == chess.WHITE else 7

        if piece.piece_type in (chess.ROOK, chess.QUEEN):
            all_pawns_on_file = any(
                chess.square_file(sq) == to_file
                for sq in (board_after.pieces(chess.PAWN, chess.WHITE) | board_after.pieces(chess.PAWN, chess.BLACK))
            )
            own_pawns_on_file = any(
                chess.square_file(sq) == to_file
                for sq in board_after.pieces(chess.PAWN, mover)
            )
            if piece.piece_type == chess.ROOK:
                if not all_pawns_on_file:
                    tags.append(f"places the rook on the open {file_letter}-file")
                elif not own_pawns_on_file:
                    tags.append(f"places the rook on the half-open {file_letter}-file")
                else:
                    tags.append(f"places the rook behind the {file_letter}-pawn, eyeing the {file_letter}-file")
            else:
                if from_rank == back_rank and not board_before.is_capture(move):
                    tags.append(f"develops the queen actively to {chess.square_name(move.to_square)}")

            if piece.piece_type == chess.ROOK and (
                (mover == chess.WHITE and to_rank == 6)
                or (mover == chess.BLACK and to_rank == 1)
            ):
                tags.append("invades the seventh rank")

        elif piece.piece_type == chess.PAWN:
            if _is_passed_pawn(board_after, move.to_square, mover):
                tags.append(f"advances a passed {file_letter}-pawn")
            elif move.to_square in EXTENDED_CENTER:
                tags.append(f"claims central space on {chess.square_name(move.to_square)}")
            else:
                # Check if pawn supports a friendly central pawn
                supported_center = [
                    chess.square_name(sq)
                    for sq in (board_after.attacks(move.to_square) & CENTRAL_SQUARES)
                    if (p := board_after.piece_at(sq)) is not None
                    and p.color == mover
                    and p.piece_type == chess.PAWN
                ]
                if supported_center:
                    tags.append(f"supports the center on {supported_center[0]}")
                else:
                    # Check if pawn attacks an enemy pawn (pawn break / challenge)
                    challenged_pawns = [
                        chess.square_name(sq)
                        for sq in (board_after.attacks(move.to_square) & board_after.pieces(chess.PAWN, not mover))
                    ]
                    if challenged_pawns:
                        if any(sq in EXTENDED_CENTER for sq in (board_after.attacks(move.to_square) & board_after.pieces(chess.PAWN, not mover))):
                            tags.append("challenges the center")
                        else:
                            tags.append(f"challenges the {challenged_pawns[0]}-pawn")

        elif piece.piece_type == chess.KNIGHT:
            if _is_knight_outpost(board_after, move.to_square, mover):
                tags.append(f"establishes a knight outpost on {chess.square_name(move.to_square)}")
            elif not board_before.is_capture(move):
                if move.to_square in EXTENDED_CENTER:
                    tags.append(f"centralizes the knight on {chess.square_name(move.to_square)}")
                elif from_rank == back_rank or chess.square_file(move.from_square) in (0, 7):
                    tags.append(f"activates the knight to {chess.square_name(move.to_square)}")

        elif piece.piece_type == chess.BISHOP:
            fianchetto_sqs = (chess.G2, chess.B2) if mover == chess.WHITE else (chess.G7, chess.B7)
            if move.to_square in fianchetto_sqs:
                tags.append(f"fianchettoes the bishop on {chess.square_name(move.to_square)}")
            elif from_rank == back_rank and 1 <= to_file <= 6:
                tags.append(f"develops the bishop to {chess.square_name(move.to_square)}")
            else:
                diag_hits = [
                    chess.square_name(sq)
                    for sq in (board_after.attacks(move.to_square) & EXTENDED_CENTER)
                ]
                if diag_hits:
                    tags.append(f"targets the {diag_hits[0]} diagonal")

        if piece.piece_type != chess.PAWN and not board_before.is_capture(move):
            camp_targets = _targets_on_enemy_camp(board_after, move.to_square, mover)
            if camp_targets and len(targets) < 2:
                tags.append(f"creates pressure against {', '.join(camp_targets[:2])}")

    pressure_before = _king_zone_pressure(board_before, not mover)
    pressure_after = _king_zone_pressure(board_after, not mover)
    if pressure_after - pressure_before >= 2:
        tags.append("intensifies pressure on the enemy king")

    if not tags:
        if piece is not None:
            to_sq_name = chess.square_name(move.to_square)
            to_f = chess.square_file(move.to_square)
            to_r = chess.square_rank(move.to_square)
            if piece.piece_type == chess.KING:
                if to_r in (0, 7) and to_f in (0, 1, 2, 6, 7):
                    return f"tucks the king on {to_sq_name}"
                if 2 <= to_f <= 5 and 2 <= to_r <= 5:
                    return f"centralizes the king to {to_sq_name}"
                return f"steps the king to {to_sq_name}"
            if piece.piece_type == chess.PAWN:
                wing = "queenside" if to_f < 3 else ("kingside" if to_f > 4 else "central")
                return f"gains {wing} space with {to_sq_name}"
            return f"shifts the {chess.piece_name(piece.piece_type)} to {to_sq_name} for coordination"
        return f"plays to {chess.square_name(move.to_square)}"

    return ", ".join(tags[:2])


def _narrate_inflection(moment: Moment) -> MomentNarrative:
    """Build deterministic commentary for an Inflection Point."""
    board_before = chess.Board(moment.fen_before)
    played_move = chess.Move.from_uci(moment.played_uci)
    board_after = chess.Board(moment.fen_after)

    mover_name = "White" if moment.turn == chess.WHITE else "Black"
    opp_name = "Black" if moment.turn == chess.WHITE else "White"
    move_label = format_move_label(
        moment.move_number, moment.turn, moment.played_san, moment.severity
    )

    before_str = format_eval(moment.eval_before_cp, moment.mate_before)
    after_str = format_eval(moment.eval_after_cp, moment.mate_after)
    eval_summary = f"{before_str} -> {after_str}"

    headline_map = {
        "blunder": "Blunder",
        "mistake": "Mistake",
        "missed_tactic": "Missed Tactic",
    }
    headline = headline_map.get(moment.severity, "Inflection Point")

    sentences: list[str] = [
        f"{mover_name} played {move_label}, shifting the evaluation from {before_str} to {after_str}."
    ]

    # Explain concrete tactical/positional fallout
    reasons: list[str] = []
    if moment.mate_after is not None and moment.mate_before is None:
        reasons.append(f"allows {opp_name} to force mate in {abs(moment.mate_after)}")
    else:
        vuln = _vulnerable_friendly_pieces(board_after, moment.turn)
        if vuln:
            reasons.append(vuln[0])
        kp_before = _king_zone_pressure(board_before, moment.turn)
        kp_after = _king_zone_pressure(board_after, moment.turn)
        if kp_after - kp_before >= 2:
            reasons.append("weakens the king's defenses")

    if reasons:
        sentences.append(f"This { ' and '.join(reasons) }.")

    best = moment.candidates[0] if moment.candidates else None
    if best and best.uci != moment.played_uci:
        best_move = chess.Move.from_uci(best.uci)
        if board_before.is_capture(best_move):
            cap_piece = board_before.piece_at(best_move.to_square)
            if (
                cap_piece is not None
                and cap_piece.piece_type in (chess.QUEEN, chess.ROOK)
                and not board_before.attackers(not moment.turn, best_move.to_square)
            ):
                sentences.append(
                    f"This misses the free {chess.piece_name(cap_piece.piece_type)} "
                    f"on {chess.square_name(best_move.to_square)}."
                )
        best_desc = _describe_move_character(board_before, best_move)
        best_label = format_move_label(moment.move_number, moment.turn, best.san)
        best_eval = format_eval(best.eval_cp, best.mate_in)
        pv_tail = " ".join(best.pv_san[1:4])
        pv_note = f" (continuing {pv_tail})" if pv_tail else ""
        sentences.append(
            f"Stronger was {best_label} ({best_eval}), which {best_desc}{pv_note}."
        )

    cand_notes: list[tuple[str, str, str]] = []
    for cand in moment.candidates[:3]:
        mv = chess.Move.from_uci(cand.uci)
        cand_notes.append(
            (
                cand.san,
                format_eval(cand.eval_cp, cand.mate_in),
                _describe_move_character(board_before, mv),
            )
        )

    return MomentNarrative(
        headline=headline,
        move_label=move_label,
        eval_summary=eval_summary,
        body=" ".join(sentences),
        candidate_notes=cand_notes,
    )


def _narrate_fork(moment: Moment) -> MomentNarrative:
    """Build deterministic commentary for a Nearly Equal Stylistic Fork."""
    board_before = chess.Board(moment.fen_before)
    mover_name = "White" if moment.turn == chess.WHITE else "Black"
    move_label = format_move_label(moment.move_number, moment.turn, moment.played_san)

    fork_list = moment.fork_moves or moment.candidates[:2]
    evals = [c.eval_cp for c in fork_list]
    spread_cp = max(evals) - min(evals) if evals else 0
    eval_summary = f"{len(fork_list)} paths within {spread_cp / 100:.2f}"

    played_in_fork = any(c.uci == moment.played_uci for c in fork_list)
    choice_note = (
        f"{mover_name} chose {move_label}, keeping the balance."
        if played_in_fork
        else f"{mover_name} opted for {move_label} instead."
    )

    body = (
        f"At move {moment.move_number}, {mover_name} faces a genuine strategic crossroads "
        f"with {len(fork_list)} sound continuations separated by less than {spread_cp / 100:.2f} pawns. "
        f"{choice_note}"
    )

    cand_notes: list[tuple[str, str, str]] = []
    for cand in fork_list:
        mv = chess.Move.from_uci(cand.uci)
        marker = " [played]" if cand.uci == moment.played_uci else ""
        cand_notes.append(
            (
                f"{cand.san}{marker}",
                format_eval(cand.eval_cp, cand.mate_in),
                _describe_move_character(board_before, mv),
            )
        )

    if not played_in_fork:
        played_mv = chess.Move.from_uci(moment.played_uci)
        played_cand = next(
            (c for c in moment.candidates if c.uci == moment.played_uci),
            None,
        )
        played_eval = (
            format_eval(played_cand.eval_cp, played_cand.mate_in)
            if played_cand is not None
            else format_eval(moment.eval_after_cp, moment.mate_after)
        )
        cand_notes.append(
            (
                f"{moment.played_san} [played]",
                played_eval,
                _describe_move_character(board_before, played_mv),
            )
        )

    return MomentNarrative(
        headline="Stylistic Fork",
        move_label=move_label,
        eval_summary=eval_summary,
        body=body,
        candidate_notes=cand_notes,
    )


def _narrate_critical(moment: Moment) -> MomentNarrative:
    """Build deterministic commentary for a Critical Find / Only Move."""
    board_before = chess.Board(moment.fen_before)
    played_mv = chess.Move.from_uci(moment.played_uci)
    mover_name = "White" if moment.turn == chess.WHITE else "Black"
    move_label = format_move_label(moment.move_number, moment.turn, moment.played_san)

    best = moment.candidates[0]
    second = moment.candidates[1]
    mover_sign = 1 if moment.turn == chess.WHITE else -1
    gap_cp = (best.eval_cp - second.eval_cp) * mover_sign
    eval_summary = f"{format_eval(best.eval_cp, best.mate_in)} (next best {gap_cp / 100:+.2f} worse)"

    played_desc = _describe_move_character(board_before, played_mv)
    second_label = format_move_label(moment.move_number, moment.turn, second.san)
    second_eval = format_eval(second.eval_cp, second.mate_in)
    second_desc = _describe_move_character(board_before, chess.Move.from_uci(second.uci))

    body = (
        f"{mover_name} found the only move {move_label} ({format_eval(best.eval_cp, best.mate_in)}), "
        f"which {played_desc}. "
        f"Alternatives fall sharply behind: {second_label} ({second_eval}), which {second_desc}, "
        f"concedes {gap_cp / 100:.2f} pawns."
    )

    cand_notes: list[tuple[str, str, str]] = []
    for cand in moment.candidates[:3]:
        mv = chess.Move.from_uci(cand.uci)
        marker = " [played]" if cand.uci == moment.played_uci else ""
        cand_notes.append(
            (
                f"{cand.san}{marker}",
                format_eval(cand.eval_cp, cand.mate_in),
                _describe_move_character(board_before, mv),
            )
        )

    return MomentNarrative(
        headline="Critical Find",
        move_label=move_label,
        eval_summary=eval_summary,
        body=body,
        candidate_notes=cand_notes,
    )


def narrate_moment(moment: Moment) -> MomentNarrative:
    """Generate deterministic, human-readable commentary for a filtered Moment."""
    if moment.kind == "critical":
        return _narrate_critical(moment)
    if moment.kind == "fork":
        return _narrate_fork(moment)
    return _narrate_inflection(moment)
