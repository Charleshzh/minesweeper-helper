"""扫雷求解器 - 约束推理与地雷概率计算.

算法参考: https://minesweepergame.com/math-papers.php
实现了基于约束传播和组合枚举的概率计算方法.
"""

from itertools import product
from typing import Dict, List, Set, Tuple
from .board import Board, Cell, Constraint


# 枚举上限，防止组合爆炸
MAX_ENUMERATIONS = 200_000


class Solver:
    """扫雷求解器."""

    def __init__(self, board: Board) -> None:
        self.board = board
        self._cell_index: Dict[Tuple[int, int], int] = {}
        self._index_cell: Dict[int, Tuple[int, int]] = {}

    # ── 简单规则推理 ────────────────────────────────────────

    def apply_trivial_rules(self) -> Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]]]:
        """应用简单确定性规则.
        
        Returns:
            (safe_cells, mine_cells): 确定的safe格和确定的雷格
        """
        safe_cells: Set[Tuple[int, int]] = set()
        mine_cells: Set[Tuple[int, int]] = set()

        for constraint in self.board.constraints:
            n_cells = len(constraint.cells)
            if n_cells == 0:
                continue

            if constraint.mine_count == 0:
                # 该约束下所有格都是安全的
                safe_cells.update(constraint.cells)

            elif constraint.mine_count == n_cells:
                # 该约束下所有格都是地雷
                mine_cells.update(constraint.cells)

        return safe_cells, mine_cells

    # ── 子集推理 ────────────────────────────────────────────

    def apply_subset_rules(self) -> Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]]]:
        """应用子集包含推理.
        
        如果 A ⊆ B 且 mine_count(B) - mine_count(A) = |B - A|，
        则 B - A 全是雷.
        如果 mine_count(B) - mine_count(A) = 0，则 B - A 全安全.
        """
        safe_cells: Set[Tuple[int, int]] = set()
        mine_cells: Set[Tuple[int, int]] = set()
        constraints = self.board.constraints

        for i, ci in enumerate(constraints):
            for j, cj in enumerate(constraints):
                if i == j:
                    continue
                if ci.cells.issubset(cj.cells):
                    diff = cj.cells - ci.cells
                    diff_mines = cj.mine_count - ci.mine_count
                    if diff_mines == 0:
                        safe_cells.update(diff)
                    elif diff_mines == len(diff) and len(diff) > 0:
                        mine_cells.update(diff)

        return safe_cells, mine_cells

    # ── 概率计算 ────────────────────────────────────────────

    def calculate_probabilities(self) -> Dict[Tuple[int, int], float]:
        """计算所有未打开单元格的地雷概率.
        
        Returns:
            {(r, c): probability} 字典
        """
        self.board.build_constraints()
        self.board.mark_frontier()

        # 先应用简单规则
        safe, mines = self.apply_trivial_rules()
        safe2, mines2 = self.apply_subset_rules()
        safe.update(safe2)
        mines.update(mines2)

        # 收集前线单元格和已确定的数量
        frontier = self.board.mark_frontier()
        frontier = frontier - safe - mines

        # 已标记的雷数
        flagged_count = sum(
            1 for r in range(self.board.rows)
            for c in range(self.board.cols)
            if self.board.grid[r][c].is_flagged
        )
        remaining_mines = self.board.total_mines - flagged_count - len(mines)
        if remaining_mines < 0:
            remaining_mines = 0

        # 非前线未打开格数量
        all_unopened = {
            (r, c)
            for r in range(self.board.rows)
            for c in range(self.board.cols)
            if not self.board.grid[r][c].is_opened
            and not self.board.grid[r][c].is_flagged
        }
        non_frontier = all_unopened - frontier - safe - mines

        result: Dict[Tuple[int, int], float] = {}

        # 确定性地雷 → 概率=1
        for pos in mines:
            result[pos] = 1.0

        # 确定安全 → 概率=0
        for pos in safe:
            result[pos] = 0.0

        if not frontier:
            # 没有前线，均匀分布
            uniform_prob = remaining_mines / max(len(non_frontier), 1)
            for pos in non_frontier:
                result[pos] = min(uniform_prob, 1.0)
            return result

        # 枚举前线配置
        frontier_list = list(frontier)
        # 过滤掉已被简单规则消除的约束
        active_constraints = self._filter_constraints(frontier, mines, safe)

        # 为前线单元格建立索引
        self._cell_index = {pos: idx for idx, pos in enumerate(frontier_list)}
        self._index_cell = {idx: pos for idx, pos in enumerate(frontier_list)}

        # 构建约束矩阵
        constraint_matrix = []
        for con in active_constraints:
            indices = [self._cell_index[cell] for cell in con.cells if cell in self._cell_index]
            if indices:
                constraint_matrix.append((indices, con.mine_count))

        if not constraint_matrix:
            # 没有有效约束，均匀分布
            uniform_prob = remaining_mines / max(len(frontier) + len(non_frontier), 1)
            for pos in frontier:
                result[pos] = min(uniform_prob, 1.0)
            for pos in non_frontier:
                result[pos] = min(uniform_prob, 1.0)
            return result

        n_frontier = len(frontier_list)

        # 组合枚举
        mine_counts = [0] * n_frontier
        total_configs = 0

        # 枚举前线中恰好有 k 个雷的所有配置
        min_frontier_mines = max(0, remaining_mines - len(non_frontier))
        max_frontier_mines = min(n_frontier, remaining_mines)

        for k in range(min_frontier_mines, max_frontier_mines + 1):
            if total_configs >= MAX_ENUMERATIONS:
                break
            configs = self._enumerate_configs(
                constraint_matrix, n_frontier, k, max_enum=MAX_ENUMERATIONS - total_configs
            )
            # 计算非前线部分组合权重
            non_frontier_count = len(non_frontier)
            non_frontier_mines = remaining_mines - k
            if non_frontier_mines < 0:
                continue
            if non_frontier_mines > non_frontier_count:
                continue

            weight = 1  # 简化：不乘组合数（非前线均匀概率）
            for config in configs:
                total_configs += 1
                for idx, is_mine in enumerate(config):
                    if is_mine:
                        mine_counts[idx] += weight

        # 计算概率
        if total_configs > 0:
            for idx, pos in enumerate(frontier_list):
                result[pos] = mine_counts[idx] / total_configs
        else:
            # 退化为均匀分布
            total_unopened = len(frontier) + len(non_frontier)
            uniform_prob = remaining_mines / max(total_unopened, 1)
            for pos in frontier:
                result[pos] = min(uniform_prob, 1.0)

        # 非前线均匀概率
        if non_frontier:
            non_frontier_prob = remaining_mines / max(
                len(frontier) + len(non_frontier), 1
            )
            for pos in non_frontier:
                result[pos] = min(non_frontier_prob, 1.0)

        return result

    def _filter_constraints(
        self,
        frontier: Set[Tuple[int, int]],
        mines: Set[Tuple[int, int]],
        safe: Set[Tuple[int, int]],
    ) -> List[Constraint]:
        """过滤约束：移除已经确定的部分."""
        filtered = []
        for con in self.board.constraints:
            # 只保留涉及前线单元格的约束
            remaining_cells = con.cells & frontier
            if not remaining_cells:
                continue
            # 减去安全=0雷, 减去雷=减1
            safe_in_con = con.cells & safe
            mine_in_con = con.cells & mines
            adjusted_mines = con.mine_count - len(mine_in_con)
            if adjusted_mines < 0:
                adjusted_mines = 0
            filtered.append(Constraint(cells=remaining_cells, mine_count=adjusted_mines))
        return filtered

    def _enumerate_configs(
        self,
        constraint_matrix: List[Tuple[List[int], int]],
        n_vars: int,
        total_mines: int,
        max_enum: int = MAX_ENUMERATIONS,
    ) -> List[Tuple[int, ...]]:
        """枚举满足所有约束的配置.
        
        使用回溯 + 剪枝.
        """
        results: List[Tuple[int, ...]] = []
        assignment = [0] * n_vars
        current_mines = [0]

        # 按约束涉及变量数排序（最少优先），提升剪枝效率
        constraint_matrix = sorted(constraint_matrix, key=lambda x: len(x[0]))

        def backtrack(var_idx: int) -> None:
            if len(results) >= max_enum:
                return

            if var_idx == n_vars:
                # 所有变量已赋值，检查总数
                if current_mines[0] == total_mines:
                    results.append(tuple(assignment))
                return

            # 分支：0（安全）和 1（地雷）
            for val in (0, 1):
                if current_mines[0] + val > total_mines:
                    continue
                # 剩余变量不够放雷
                remaining_vars = n_vars - var_idx
                if current_mines[0] + val + remaining_vars < total_mines:
                    continue

                assignment[var_idx] = val
                current_mines[0] += val

                if self._check_partial(constraint_matrix, assignment, var_idx):
                    backtrack(var_idx + 1)

                current_mines[0] -= val
                assignment[var_idx] = 0

        backtrack(0)
        return results

    def _check_partial(
        self,
        constraint_matrix: List[Tuple[List[int], int]],
        assignment: List[int],
        var_idx: int,
    ) -> bool:
        """检查部分赋值是否满足约束."""
        for indices, mine_count in constraint_matrix:
            if all(i <= var_idx for i in indices):
                # 该约束所有变量已赋值
                assigned_mines = sum(assignment[i] for i in indices)
                if assigned_mines != mine_count:
                    return False
            else:
                # 部分赋值，检查是否已超标
                assigned_mines = sum(assignment[i] for i in indices if i <= var_idx)
                unassigned = sum(1 for i in indices if i > var_idx)
                if assigned_mines > mine_count:
                    return False
                if assigned_mines + unassigned < mine_count:
                    return False
        return True
