"""棋盘表示与约束管理."""

from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field


@dataclass
class Cell:
    """棋盘上的一个单元格."""
    row: int
    col: int
    value: int = -1        # -1 未打开, -2 地雷, -3 旗帜, -4 问号, 0-8 数字
    is_opened: bool = False
    is_flagged: bool = False
    is_frontier: bool = False   # 是否处于"前线"（与已打开数字格相邻的未打开格）
    mine_probability: float = -1.0

    def __repr__(self) -> str:
        if self.is_flagged:
            return "⚑"
        if self.value == -1:
            if self.mine_probability >= 0:
                return f"{self.mine_probability:.0%}"
            return "·"
        if self.value == -2:
            return "*"
        return str(self.value)


@dataclass
class Constraint:
    """地雷计数约束: 在 cells 集合中恰好有 mine_count 个地雷."""
    cells: Set[Tuple[int, int]]
    mine_count: int


class Board:
    """扫雷棋盘状态与约束系统."""

    def __init__(self, rows: int, cols: int, total_mines: int = 99) -> None:
        self.rows = rows
        self.cols = cols
        self.total_mines = total_mines
        self.grid: List[List[Cell]] = []
        self.constraints: List[Constraint] = []
        self._init_grid()

    def _init_grid(self) -> None:
        """初始化空棋盘."""
        self.grid = [
            [Cell(row=r, col=c) for c in range(self.cols)]
            for r in range(self.rows)
        ]

    # ── 状态更新 ─────────────────────────────────────────────

    def update_from_vision(self, cell_states: List[List[int]]) -> None:
        """从视觉模块的解析结果更新棋盘.
        
        Args:
            cell_states: rows x cols 的整数矩阵, 值含义同 Cell.value
        """
        for r in range(min(len(cell_states), self.rows)):
            for c in range(min(len(cell_states[r]), self.cols)):
                cell = self.grid[r][c]
                cell.value = cell_states[r][c]
                cell.is_opened = cell.value >= 0
                cell.is_flagged = cell.value == -3

    def get_cell(self, r: int, c: int) -> Optional[Cell]:
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return self.grid[r][c]
        return None

    def neighbors(self, r: int, c: int) -> List[Cell]:
        """获取 (r, c) 的 8 邻居."""
        result = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    result.append(self.grid[nr][nc])
        return result

    # ── 约束构建 ─────────────────────────────────────────────

    def build_constraints(self) -> None:
        """从当前已打开的数字格构建约束列表."""
        self.constraints = []

        for r in range(self.rows):
            for c in range(self.cols):
                cell = self.grid[r][c]
                if cell.is_opened and cell.value >= 0:
                    # 该数字格周围未打开且未标记的邻居
                    unopened_neighbors = []
                    for nb in self.neighbors(r, c):
                        if not nb.is_opened and not nb.is_flagged:
                            unopened_neighbors.append((nb.row, nb.col))

                    if not unopened_neighbors:
                        continue

                    # 减去已标记旗帜数
                    flagged_count = sum(
                        1 for nb in self.neighbors(r, c) if nb.is_flagged
                    )
                    effective_mines = cell.value - flagged_count

                    if effective_mines < 0:
                        effective_mines = 0

                    if unopened_neighbors:
                        self.constraints.append(Constraint(
                            cells=set(unopened_neighbors),
                            mine_count=effective_mines,
                        ))

    # ── 前线标记 ─────────────────────────────────────────────

    def mark_frontier(self) -> Set[Tuple[int, int]]:
        """标记所有 '前线' 单元格（与已打开数字格相邻的未打开格）并返回."""
        frontier: Set[Tuple[int, int]] = set()

        for constraint in self.constraints:
            frontier.update(constraint.cells)

        for r in range(self.rows):
            for c in range(self.cols):
                cell = self.grid[r][c]
                cell.is_frontier = (r, c) in frontier

        return frontier
