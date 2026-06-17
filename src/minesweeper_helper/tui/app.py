"""TUI 显示模块 - 基于 Textual 的扫雷盘面终端界面."""

from typing import Dict, Optional, Tuple

from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical, ScrollableContainer
from textual.widgets import Static, Header, Footer, Label
from textual.widget import Widget
from textual.reactive import reactive
from textual import events
from textual.strip import Strip
from rich.segment import Segment
from rich.text import Text, Span
from rich.style import Style
from rich.color import Color

from ..solver.board import Board


# 数字颜色映射 (经典 Windows 扫雷配色)
NUMBER_COLORS: Dict[int, str] = {
    0: "#c0c0c0",
    1: "#0000ff",  # 蓝
    2: "#008000",  # 绿
    3: "#ff0000",  # 红
    4: "#000080",  # 深蓝
    5: "#800000",  # 深红
    6: "#008080",  # 青
    7: "#000000",  # 黑
    8: "#808080",  # 灰
}


class GridCell:
    """TUI 中一个单元格的渲染数据."""

    __slots__ = ("text", "fg_color", "bg_color", "bold")

    def __init__(
        self,
        text: str = "",
        fg_color: str = "#ffffff",
        bg_color: str = "#404040",
        bold: bool = False,
    ) -> None:
        self.text = text
        self.fg_color = fg_color
        self.bg_color = bg_color
        self.bold = bold


class MinesweeperGrid(Widget):
    """扫雷网格自定义 Widget."""

    DEFAULT_CSS = """
    MinesweeperGrid {
        width: auto;
        height: auto;
        min-width: 20;
        min-height: 10;
    }
    """

    board: reactive[Optional[Board]] = reactive(None)
    probabilities: reactive[Dict[Tuple[int, int], float]] = reactive({})

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._cells: list[list[GridCell]] = []
        self._rows = 0
        self._cols = 0

    def watch_board(self, board: Optional[Board]) -> None:
        if board is not None:
            self._rows = board.rows
            self._cols = board.cols
        self.refresh()

    def watch_probabilities(self, probs: Dict[Tuple[int, int], float]) -> None:
        self.refresh()

    def _build_cells(self) -> None:
        """根据当前 board 状态构建渲染数据."""
        board = self.board
        if board is None:
            self._cells = []
            return

        probs = self.probabilities
        self._cells = []

        for r in range(board.rows):
            row: list[GridCell] = []
            for c in range(board.cols):
                cell = board.grid[r][c]
                gc = self._render_cell(cell, probs)
                row.append(gc)
            self._cells.append(row)

    def _render_cell(
        self,
        cell,
        probs: Dict[Tuple[int, int], float],
    ) -> GridCell:
        """渲染单个单元格."""
        pos = (cell.row, cell.col)

        if cell.is_flagged:
            return GridCell("⚑", fg_color="#ff0000", bg_color="#404040", bold=True)

        if cell.is_opened:
            val = cell.value
            if val == -2 or val == -5:  # 地雷或爆炸
                return GridCell("*", fg_color="#000000", bg_color="#ff0000", bold=True)
            color = NUMBER_COLORS.get(val, "#c0c0c0")
            text = str(val) if val > 0 else " "
            return GridCell(text, fg_color=color, bg_color="#808080")

        # 未打开格 - 显示概率
        prob = probs.get(pos, -1.0)
        if 0.0 <= prob <= 1.0:
            if prob == 0.0:
                return GridCell("✓", fg_color="#00ff00", bg_color="#505050")
            elif prob == 1.0:
                return GridCell("💣", fg_color="#ff0000", bg_color="#505050", bold=True)
            else:
                # 根据概率着色
                if prob < 0.15:
                    fg = "#00cc00"  # 安全绿
                elif prob < 0.30:
                    fg = "#cccc00"  # 黄色
                elif prob < 0.50:
                    fg = "#ff8800"  # 橙色
                elif prob < 0.70:
                    fg = "#ff4444"  # 浅红
                else:
                    fg = "#ff0000"  # 红色
                pct = int(prob * 100)
                text = f"{pct:2d}" if pct < 100 else "99"
                return GridCell(text, fg_color=fg, bg_color="#505050")

        return GridCell("·", fg_color="#888888", bg_color="#505050")

    def render_line(self, y: int) -> Strip:
        """渲染一行."""
        if not self._cells:
            self._build_cells()

        if y >= len(self._cells):
            return Strip.blank(self.size.width)

        row = self._cells[y]
        if not row:
            return Strip.blank(self.size.width)

        cell_width = 3
        max_cols = min(len(row), max(1, self.size.width // cell_width))

        # 直接拼接字符串，Textual 会自动处理宽度对齐
        parts: list[str] = []
        for c in range(max_cols):
            gc = row[c]
            parts.append(f"{gc.text:>2}")
            if c < max_cols - 1:
                parts.append(" ")

        line = "".join(parts)
        return Strip([Segment(line)])


class ProbabilityLegend(Static):
    """概率图例."""

    def render(self) -> Text:
        text = Text()
        text.append("  ", style=Style(bgcolor=Color.parse("#00cc00")))
        text.append(" 安全 ", style=Style(color=Color.parse("#000000"), bgcolor=Color.parse("#00cc00")))
        text.append("  ", style=Style(bgcolor=Color.parse("#cccc00")))
        text.append(" 低危 ", style=Style(color=Color.parse("#000000"), bgcolor=Color.parse("#cccc00")))
        text.append("  ", style=Style(bgcolor=Color.parse("#ff8800")))
        text.append(" 中危 ", style=Style(color=Color.parse("#000000"), bgcolor=Color.parse("#ff8800")))
        text.append("  ", style=Style(bgcolor=Color.parse("#ff0000")))
        text.append(" 高危 ", style=Style(color=Color.parse("#ffffff"), bgcolor=Color.parse("#ff0000")))
        return text


class StatusBar(Static):
    """状态栏."""

    status_text: reactive[str] = reactive("就绪")
    mine_count: reactive[str] = reactive("?")
    safe_count: reactive[str] = reactive("?")
    timer_text: reactive[str] = reactive("0s")

    def render(self) -> Text:
        text = Text()
        text.append(f" 状态: {self.status_text}  ", style=Style(color=Color.parse("#ffffff")))
        text.append(f"│ 雷: {self.mine_count}  ", style=Style(color=Color.parse("#ff4444")))
        text.append(f"│ 计时: {self.timer_text}  ", style=Style(color=Color.parse("#ffaa00")))
        text.append(f"│ 安全格: {self.safe_count}  ", style=Style(color=Color.parse("#44ff44")))
        return text


class MinesweeperTUI(App):
    """扫雷辅助 TUI 应用."""

    TITLE = "扫雷辅助 - Minesweeper Helper"
    SUB_TITLE = "纯视觉方案 · 概率分析"

    CSS = """
    Screen {
        background: #1a1a2e;
    }

    Header {
        background: #16213e;
        color: #e94560;
    }

    Footer {
        background: #16213e;
        color: #888888;
    }

    #main-container {
        width: 100%;
        height: auto;
    }

    #status-bar {
        width: 100%;
        height: 1;
        background: #0f3460;
        padding: 0 1;
    }

    #legend {
        width: 100%;
        height: 1;
        background: #16213e;
        padding: 0 1;
    }

    #grid-container {
        width: auto;
        height: auto;
        min-height: 20;
        background: #2a2a3e;
        padding: 1;
        border: solid #e94560;
    }

    MinesweeperGrid {
        width: auto;
        height: auto;
    }

    #info-panel {
        width: 100%;
        height: auto;
        min-height: 3;
        background: #16213e;
        padding: 0 1;
    }

    Label {
        color: #c0c0c0;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self._board: Optional[Board] = None
        self._probabilities: Dict[Tuple[int, int], float] = {}

    def compose(self) -> ComposeResult:
        yield Header()
        yield Container(
            StatusBar(id="status-bar"),
            ProbabilityLegend(id="legend"),
            ScrollableContainer(
                MinesweeperGrid(id="grid"),
                id="grid-container",
            ),
            Label(id="info-panel", markup=False),
            id="main-container",
        )
        yield Footer()

    def on_mount(self) -> None:
        """启动时设置定时器，周期性刷新盘面."""
        self.set_interval(1.0, self.refresh_board)

    def update_board(self, board: Board, probabilities: Dict[Tuple[int, int], float],
                     timer: int = 0) -> None:
        """从外部更新棋盘状态."""
        self._board = board
        self._probabilities = probabilities

        grid = self.query_one("#grid", MinesweeperGrid)
        grid.board = board
        grid.probabilities = probabilities

        # 更新状态栏
        status = self.query_one("#status-bar", StatusBar)
        total_mines = board.total_mines
        flagged = sum(
            1 for r in range(board.rows) for c in range(board.cols)
            if board.grid[r][c].is_flagged
        )
        status.mine_count = f"{total_mines - flagged}/{total_mines}"
        status.timer_text = f"{timer}s"

        safe_cells = sum(1 for p in probabilities.values() if p == 0.0)
        status.safe_count = str(safe_cells)
        status.status_text = "盘面已更新"

        # 更新信息面板
        info = self.query_one("#info-panel", Label)
        lines = [
            f"棋盘: {board.cols}×{board.rows}  |  总雷数: {total_mines}  |  计时: {timer}s",
            f"已标记: {flagged}  |  已打开: {sum(1 for r in range(board.rows) for c in range(board.cols) if board.grid[r][c].is_opened)}",
            f"前线格: {sum(1 for r in range(board.rows) for c in range(board.cols) if board.grid[r][c].is_frontier)}",
        ]
        info.update("\n".join(lines))

    def refresh_board(self) -> None:
        """定时刷新回调 - 子类或外部可覆盖."""
        pass  # 由 main.py 中的集成逻辑处理
