"""brute force 概率对比测试 - 枚举所有雷布局算真实概率,对比 Solver 输出.

用法:
    uv run python tests/test_solver_brute.py

验证 C1 修复: Solver 概率应与 brute force 枚举结果在容差内一致.
"""

import sys
from itertools import combinations
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "src"))

from minesweeper_helper.solver.board import Board
from minesweeper_helper.solver.solver import Solver

CELL_UNOPENED = -1
CELL_FLAG = -3


def brute_force_probabilities(
    grid: list[list[int]], rows: int, cols: int, total_mines: int
) -> dict[tuple[int, int], float]:
    """枚举全部雷布局,返回每格为雷的真实概率.

    旗格(-3)视为已确定的雷: 占用 total_mines 配额,排除出可放雷位置,
    约束的雷数减去旗格邻居数 (与 solver.build_constraints 一致).
    """
    flagged = [
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if grid[r][c] == CELL_FLAG
    ]
    n_flagged = len(flagged)
    available_mines = total_mines - n_flagged
    if available_mines < 0:
        return {}

    unopened = [
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if grid[r][c] == CELL_UNOPENED
    ]

    # 约束: 每个已开数字格 (r,c) 周围未开格中恰好 (v - 旗格邻居数) 个雷
    constraints: list[tuple[list[tuple[int, int]], int]] = []
    for r in range(rows):
        for c in range(cols):
            v = grid[r][c]
            if v < 0:
                continue
            nbrs: list[tuple[int, int]] = []
            flagged_nbrs = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        if grid[nr][nc] == CELL_UNOPENED:
                            nbrs.append((nr, nc))
                        elif grid[nr][nc] == CELL_FLAG:
                            flagged_nbrs += 1
            if nbrs:
                constraints.append((nbrs, v - flagged_nbrs))

    valid = 0
    mine_count: dict[tuple[int, int], int] = {pos: 0 for pos in unopened}

    for mines in combinations(unopened, available_mines):
        mineset = set(mines)
        ok = True
        for nbrs, v in constraints:
            if sum(1 for n in nbrs if n in mineset) != v:
                ok = False
                break
        if ok:
            valid += 1
            for m in mines:
                mine_count[m] += 1

    if valid == 0:
        return {}
    return {pos: mine_count[pos] / valid for pos in unopened}


def compare(
    grid: list[list[int]], rows: int, cols: int, total_mines: int, name: str
) -> tuple[float, bool]:
    """对比 solver 与 brute force,返回 (max_diff, truncated)."""
    b = Board(rows, cols, total_mines)
    b.update_from_vision(grid)
    s = Solver(b)
    probs = s.calculate_probabilities()
    truncated = bool(getattr(s, "last_truncated", False))

    bf = brute_force_probabilities(grid, rows, cols, total_mines)

    max_diff = 0.0
    worst: tuple[tuple[int, int], float, object] | None = None
    for pos, p_bf in bf.items():
        p_sv = probs.get(pos)
        diff = abs(p_bf - p_sv) if p_sv is not None else 1.0
        if diff > max_diff:
            max_diff = diff
            worst = (pos, p_bf, p_sv)

    flag = "PASS" if max_diff < 0.02 else "FAIL"
    print(f"  [{flag}] {name}: max_diff={max_diff:.4f} truncated={truncated}")
    if worst and max_diff >= 0.02:
        pos, p_bf, p_sv = worst
        sv_str = f"{p_sv:.4f}" if p_sv is not None else "MISSING"
        print(f"         worst {pos}: bf={p_bf:.4f} solver={sv_str}")
    return max_diff, truncated


def main() -> int:
    print("=" * 60)
    print("brute force 概率对比测试")
    print("=" * 60)

    results: list[tuple[float, bool]] = []

    # Case 1: 5x5, 3雷, 单约束群
    grid1 = [
        [-1, -1, -1, -1, -1],
        [-1,  1,  1, -1, -1],
        [-1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1],
    ]
    results.append(compare(grid1, 5, 5, 3, "5x5/3雷/1-1"))

    # Case 2: 5x5, 4雷, 2-2 约束
    grid2 = [
        [-1, -1, -1, -1, -1],
        [-1,  2,  2, -1, -1],
        [-1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1],
    ]
    results.append(compare(grid2, 5, 5, 4, "5x5/4雷/2-2"))

    # Case 3: 1-2-1 经典 - 前线确定, 非前线有权重差异
    grid3 = [
        [ 1,  2,  1, -1, -1],
        [-1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1],
    ]
    results.append(compare(grid3, 5, 5, 3, "1-2-1经典"))

    # Case 4: 带旗帜, 5x5, 3雷
    grid4 = [
        [-1, -1, -1, -1, -1],
        [-1,  1,  1, -1, -1],
        [-1, -1, -3, -1, -1],  # (2,2) 标旗
        [-1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1],
    ]
    results.append(compare(grid4, 5, 5, 3, "5x5/3雷/带旗"))

    # Case 5: 7x7, 6雷, 多约束群 (更大非前线)
    grid5 = [[-1] * 7 for _ in range(7)]
    grid5[3][1] = 2
    grid5[3][2] = 3
    grid5[3][3] = 2
    results.append(compare(grid5, 7, 7, 6, "7x7/6雷/2-3-2"))

    print()
    tol = 0.02
    all_ok = all(d < tol for d, _ in results)
    any_trunc = any(t for _, t in results)
    print(f"容差 {tol}: {'ALL PASS' if all_ok else 'SOME FAIL'}"
          + (" (含截断)" if any_trunc else ""))
    print("=" * 60)
    return 0 if all_ok else 1


def test_solver_brute() -> None:
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())