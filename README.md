# harold

A minimalist, deterministic CLI chess narrative analyzer. `harold` reads a PGN file, analyzes positions with Stockfish (`MultiPV=4`), filters out routine noise, and compiles a clean, printable PDF report with vector board diagrams.

## Features

- **High signal, zero fluff:** Surfaces only **Inflection Points** (blunders, mistakes, missed tactics) and **"Nearly Equal" Stylistic Forks** (2+ candidate moves within ~30 centipawns offering distinct strategic paths).
- **Deterministic & offline:** Board-feature extraction and template-driven commentary via `python-chess` — no external LLM APIs.
- **Print-ready PDF:** Inline `chess.svg` board diagrams, move arrows, evaluation sparkline, and candidate tables rendered with `weasyprint`.

## Installation

1. Install Stockfish (Debian/Ubuntu):

   ```bash
   sudo apt update && sudo apt install stockfish
   ```

   `harold` automatically checks `STOCKFISH_PATH`, `$PATH`, `/usr/games/stockfish`, `/usr/bin/stockfish`, and `/usr/local/bin/stockfish`.

2. Install `harold`:

   ```bash
   pip install -e .
   ```

## Usage

```bash
harold analyze tests/sample.pgn -o report.pdf
```

### Options

- `-o, --output PATH`: Output PDF path (default: `<pgn_stem>_report.pdf`)
- `--engine PATH`: Explicit path to Stockfish UCI binary
- `--depth N`: Search depth per position (default: `12`)
- `--time SEC`: Time limit per position in seconds (overrides `--depth`)
- `--swing-threshold CP`: Minimum centipawn loss for inflection points (default: `100`)
- `--fork-threshold CP`: Maximum centipawn spread for stylistic forks (default: `30`)
- `--max-moments N`: Cap on moments in the report, `0` for unlimited (default: `14`)
- `--game-index N`: 0-based game index for multi-game PGNs (default: `0`)
- `-q, --quiet`: Suppress progress output
