"""Vector board diagram generator and HTML/CSS-to-PDF report compiler."""

from __future__ import annotations

import html
from pathlib import Path

import chess
import chess.svg
import weasyprint

from harold import __version__
from harold.narrator import MomentNarrative, narrate_moment
from harold.scout import GameAnalysis, Moment

FORK_ARROW_COLORS = ("#1f7a5c", "#2b6cb0", "#805ad5", "#b7791f")
BEST_ARROW_COLOR = "#1f7a5c"
BLUNDER_ARROW_COLOR = "#c0392b"
PLAYED_FORK_ARROW_COLOR = "#d97706"
CRITICAL_ARROW_COLOR = "#16a34a"


def render_board_svg(moment: Moment, size: int = 215) -> str:
    """Render an inline SVG diagram for a moment with move arrows."""
    board = chess.Board(moment.fen_before)
    arrows: list[chess.svg.Arrow] = []

    if moment.kind == "inflection":
        played_mv = chess.Move.from_uci(moment.played_uci)
        best_mv = (
            chess.Move.from_uci(moment.candidates[0].uci)
            if moment.candidates
            else None
        )
        if best_mv is not None and best_mv != played_mv:
            arrows.append(
                chess.svg.Arrow(
                    best_mv.from_square,
                    best_mv.to_square,
                    color=BEST_ARROW_COLOR,
                )
            )
        arrows.append(
            chess.svg.Arrow(
                played_mv.from_square,
                played_mv.to_square,
                color=BLUNDER_ARROW_COLOR,
            )
        )
    elif moment.kind == "critical":
        played_mv = chess.Move.from_uci(moment.played_uci)
        arrows.append(
            chess.svg.Arrow(
                played_mv.from_square,
                played_mv.to_square,
                color=CRITICAL_ARROW_COLOR,
            )
        )
    else:
        cands = moment.fork_moves or moment.candidates[:3]
        for idx, cand in enumerate(cands[:4]):
            mv = chess.Move.from_uci(cand.uci)
            if cand.uci == moment.played_uci and idx > 0:
                color = PLAYED_FORK_ARROW_COLOR
            else:
                color = FORK_ARROW_COLORS[idx % len(FORK_ARROW_COLORS)]
            arrows.append(chess.svg.Arrow(mv.from_square, mv.to_square, color=color))
        if not any(c.uci == moment.played_uci for c in cands[:4]):
            played_mv = chess.Move.from_uci(moment.played_uci)
            arrows.append(
                chess.svg.Arrow(
                    played_mv.from_square,
                    played_mv.to_square,
                    color=PLAYED_FORK_ARROW_COLOR,
                )
            )

    return chess.svg.board(
        board,
        arrows=arrows,
        size=size,
        coordinates=True,
    )


def render_eval_sparkline(analysis: GameAnalysis) -> str:
    """Render a compact inline SVG evaluation arc across the game."""
    history = analysis.eval_history
    if len(history) < 2:
        return ""

    width = 640
    height = 72
    pad_x = 8
    pad_y = 8
    plot_w = width - 2 * pad_x
    plot_h = height - 2 * pad_y
    mid_y = pad_y + plot_h / 2
    clamp_cp = 500.0

    max_ply = max(p for p, _ in history) or 1

    def to_xy(ply: int, cp: int) -> tuple[float, float]:
        x = pad_x + (ply / max_ply) * plot_w
        clamped = max(-clamp_cp, min(clamp_cp, float(cp)))
        y = mid_y - (clamped / clamp_cp) * (plot_h / 2)
        return x, y

    points = [to_xy(ply, cp) for ply, cp in history]
    polyline_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    area_pts = (
        f"{points[0][0]:.1f},{mid_y:.1f} "
        + polyline_pts
        + f" {points[-1][0]:.1f},{mid_y:.1f}"
    )

    markers: list[str] = []
    history_map = dict(history)
    for m in analysis.moments:
        cp = history_map.get(m.ply, m.eval_after_cp)
        mx, my = to_xy(m.ply, cp)
        if m.kind == "inflection":
            color = "#c0392b"
        elif m.kind == "critical":
            color = "#16a34a"
        else:
            color = "#2b6cb0"
        markers.append(
            f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="3.2" fill="{color}" stroke="#ffffff" stroke-width="1"/>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" height="{height}" class="sparkline">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="4" fill="#f8fafc" stroke="#e2e8f0"/>'
        f'<line x1="{pad_x}" y1="{mid_y:.1f}" x2="{width - pad_x}" y2="{mid_y:.1f}" '
        f'stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,3"/>'
        f'<polygon points="{area_pts}" fill="#94a3b8" fill-opacity="0.18"/>'
        f'<polyline points="{polyline_pts}" fill="none" stroke="#334155" stroke-width="1.6"/>'
        f'{"".join(markers)}'
        f"</svg>"
    )


def _render_moment_card(moment: Moment, narrative: MomentNarrative) -> str:
    """Render a single moment card as HTML."""
    board_svg = render_board_svg(moment)
    if moment.kind == "inflection":
        badge_cls = "badge-inflection"
    elif moment.kind == "critical":
        badge_cls = "badge-critical"
    else:
        badge_cls = "badge-fork"
    turn_label = "White to move" if moment.turn == chess.WHITE else "Black to move"

    cand_rows = []
    for san, ev, note in narrative.candidate_notes:
        cand_rows.append(
            f"<tr>"
            f'<td class="cand-san">{html.escape(san)}</td>'
            f'<td class="cand-eval">{html.escape(ev)}</td>'
            f'<td class="cand-note">{html.escape(note)}</td>'
            f"</tr>"
        )

    if moment.kind == "inflection":
        legend_html = (
            '<div class="arrow-legend">'
            '<span class="leg-best">Green: Best</span>'
            '<span class="leg-played">Red: Played</span>'
            "</div>"
        )
    elif moment.kind == "critical":
        legend_html = (
            '<div class="arrow-legend">'
            '<span class="leg-critical">Green: Critical Find</span>'
            "</div>"
        )
    else:
        fork_cands = (moment.fork_moves or moment.candidates[:3])[:4]
        played_distinct = bool(fork_cands) and moment.played_uci != fork_cands[0].uci
        extra = ' · <span class="leg-amber">Amber: Played</span>' if played_distinct else ""
        legend_html = (
            f'<div class="arrow-legend"><span class="leg-fork">Arrows: Top equal paths</span>{extra}</div>'
        )

    return f"""
    <section class="moment-card">
      <div class="moment-board">
        {board_svg}
        <div class="board-caption">{html.escape(turn_label)} · {legend_html}</div>
      </div>
      <div class="moment-body">
        <div class="moment-header">
          <span class="move-pill">{html.escape(narrative.move_label)}</span>
          <span class="badge {badge_cls}">{html.escape(narrative.headline)}</span>
          <span class="eval-pill">{html.escape(narrative.eval_summary)}</span>
        </div>
        <p class="narrative-text">{html.escape(narrative.body)}</p>
        <table class="cand-table">
          <tbody>
            {"".join(cand_rows)}
          </tbody>
        </table>
      </div>
    </section>
    """


def build_report_html(analysis: GameAnalysis) -> str:
    """Compile the full HTML document for a GameAnalysis."""
    h = analysis.headers
    white = h.get("White", "White")
    black = h.get("Black", "Black")
    white_elo = f" ({h['WhiteElo']})" if h.get("WhiteElo") else ""
    black_elo = f" ({h['BlackElo']})" if h.get("BlackElo") else ""
    result = h.get("Result", "*")
    event = h.get("Event", "Casual Game")
    date = h.get("Date", "")
    opening = h.get("Opening") or h.get("ECO", "")

    meta_parts = [p for p in (event, date, opening) if p and p != "?"]
    meta_line = " · ".join(meta_parts)

    inflections = sum(1 for m in analysis.moments if m.kind == "inflection")
    criticals = sum(1 for m in analysis.moments if m.kind == "critical")
    forks = sum(1 for m in analysis.moments if m.kind == "fork")
    sparkline_svg = render_eval_sparkline(analysis)

    if analysis.moments:
        cards_html = "\n".join(
            _render_moment_card(m, narrate_moment(m)) for m in analysis.moments
        )
    else:
        cards_html = (
            '<div class="empty-state">'
            "No major inflection points or stylistic forks met the configured thresholds."
            "</div>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(white)} vs {html.escape(black)} — Harold Report</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 15mm 17mm 15mm;
    @bottom-left {{
      content: "Generated by harold";
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 8pt;
      color: #64748b;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 8pt;
      color: #64748b;
    }}
  }}

  * {{
    box-sizing: border-box;
  }}

  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Liberation Sans", sans-serif;
    color: #0f172a;
    font-size: 9.5pt;
    line-height: 1.45;
    margin: 0;
  }}

  .report-header {{
    border-bottom: 2px solid #0f172a;
    padding-bottom: 10px;
    margin-bottom: 14px;
  }}

  .title-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
  }}

  h1 {{
    font-size: 16pt;
    margin: 0;
    letter-spacing: -0.01em;
  }}

  .result-badge {{
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 11pt;
    font-weight: 700;
    background: #0f172a;
    color: #ffffff;
    padding: 2px 8px;
    border-radius: 3px;
  }}

  .meta-line {{
    color: #475569;
    font-size: 8.8pt;
    margin-top: 4px;
  }}

  .stats-row {{
    display: flex;
    gap: 16px;
    margin-top: 8px;
    font-size: 8.5pt;
    color: #334155;
  }}

  .sparkline-wrap {{
    margin: 10px 0 16px 0;
  }}

  .sparkline-label {{
    font-size: 7.8pt;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748b;
    margin-bottom: 4px;
  }}

  .moment-card {{
    display: flex;
    gap: 14px;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 10px 12px;
    margin-bottom: 12px;
    background: #ffffff;
    break-inside: avoid;
    page-break-inside: avoid;
  }}

  .moment-board {{
    flex: 0 0 215px;
    text-align: center;
  }}

  .board-caption {{
    font-size: 7.5pt;
    color: #64748b;
    margin-top: 3px;
  }}

  .arrow-legend {{
    display: inline;
  }}

  .leg-best {{ color: #1f7a5c; font-weight: 600; margin-right: 6px; }}
  .leg-played {{ color: #c0392b; font-weight: 600; }}
  .leg-fork {{ color: #2b6cb0; font-weight: 600; }}
  .leg-amber {{ color: #d97706; font-weight: 600; }}
  .leg-critical {{ color: #16a34a; font-weight: 600; }}

  .moment-body {{
    flex: 1 1 auto;
    min-width: 0;
  }}

  .moment-header {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 7px;
  }}

  .move-pill {{
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-weight: 700;
    font-size: 10.5pt;
    color: #0f172a;
  }}

  .badge {{
    font-size: 7.5pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 2px 6px;
    border-radius: 3px;
  }}

  .badge-inflection {{
    background: #fee2e2;
    color: #991b1b;
  }}

  .badge-critical {{
    background: #dcfce7;
    color: #166534;
  }}

  .badge-fork {{
    background: #dbeafe;
    color: #1e40af;
  }}

  .eval-pill {{
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 8.5pt;
    color: #334155;
    background: #f1f5f9;
    padding: 2px 6px;
    border-radius: 3px;
  }}

  .narrative-text {{
    margin: 0 0 8px 0;
    color: #1e293b;
  }}

  .cand-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.3pt;
    border-top: 1px solid #e2e8f0;
  }}

  .cand-table td {{
    padding: 3.5px 4px;
    border-bottom: 1px solid #f1f5f9;
    vertical-align: top;
  }}

  .cand-san {{
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-weight: 600;
    white-space: nowrap;
    width: 72px;
    color: #0f172a;
  }}

  .cand-eval {{
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    white-space: nowrap;
    width: 48px;
    color: #475569;
  }}

  .cand-note {{
    color: #334155;
  }}

  .empty-state {{
    padding: 20px;
    border: 1px dashed #cbd5e1;
    border-radius: 6px;
    color: #475569;
    text-align: center;
  }}

  .report-footer {{
    margin-top: 16px;
    padding-top: 8px;
    border-top: 1px solid #cbd5e1;
    display: flex;
    justify-content: space-between;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 8pt;
    color: #64748b;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
</style>
</head>
<body>
  <header class="report-header">
    <div class="title-row">
      <h1>{html.escape(white)}{html.escape(white_elo)} vs. {html.escape(black)}{html.escape(black_elo)}</h1>
      <span class="result-badge">{html.escape(result)}</span>
    </div>
    <div class="meta-line">{html.escape(meta_line)}</div>
    <div class="stats-row">
      <span><strong>Moves:</strong> {analysis.total_moves}</span>
      <span><strong>Inflection Points:</strong> {inflections}</span>
      <span><strong>Critical Finds:</strong> {criticals}</span>
      <span><strong>Stylistic Forks:</strong> {forks}</span>
    </div>
  </header>

  {f'<div class="sparkline-wrap"><div class="sparkline-label">Evaluation Arc (White perspective · Red: Inflection · Green: Critical Find · Blue: Fork)</div>{sparkline_svg}</div>' if sparkline_svg else ''}

  <main>
    {cards_html}
  </main>

  <footer class="report-footer">
    <span>harold v{html.escape(__version__)}</span>
    <span>Engine: {html.escape(analysis.engine_name)}</span>
  </footer>
</body>
</html>
"""


def compile_pdf(analysis: GameAnalysis, output_path: str | Path) -> Path:
    """Render a GameAnalysis to a printable PDF file and return its Path."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    html_str = build_report_html(analysis)
    weasyprint.HTML(string=html_str).write_pdf(str(out))
    return out
