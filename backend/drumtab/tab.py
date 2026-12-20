"""Text drum tab: one line per drum, `|` between bars, `x`/`o` marks, `-` for rests."""
from .drums import LINES, MARK
from .grid import Bar


def bar_cells(bar: Bar, line: str) -> str:
    hit = bar.cells[line]
    return "".join(MARK[line] if i in hit else "-" for i in range(bar.n_steps))


def render_row(bars: list[Bar]) -> str:
    return "\n".join(f"{ln:<2}|" + "|".join(bar_cells(b, ln) for b in bars) + "|" for ln in LINES)


def render_tab(bars: list[Bar], bars_per_row: int = 4, header: str | None = None) -> str:
    rows = [render_row(bars[i:i + bars_per_row]) for i in range(0, len(bars), bars_per_row)]
    parts = ([header] if header else []) + rows
    return "\n\n".join(parts) + "\n"
