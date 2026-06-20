"""扫雷求解器 - 约束推理与地雷概率计算.

算法参考: https://minesweepergame.com/math-papers.php
实现了基于约束传播、子集推理和分团组合枚举的概率计算方法.
"""

from math import comb
from typing import Dict, List, Set, Tuple

from .board import Board, Constraint


# 每个独立约束团的最大枚举数，防止组合爆炸
MAX_ENUMERATIONS_PER_COMPONENT = 200_000


class Solver:
    """扫雷求解器."""

    def __init__(self, board: Board) -> None:
        self.board = board
        self.last_truncated: bool = False

    # ── 简单规则推理 ────────────────────────────────────────

    def apply_trivial_rules(self) -> Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]]]:
        """应用简单确定性规则.

        Returns:
            (safe_cells, mine_cells): 确定的 safe 格和确定的雷格
        """
        safe_cells: Set[Tuple[int, int]] = set()
        mine_cells: Set[Tuple[int, int]] = set()

        for constraint in self.board.constraints:
            n_cells = len(constraint.cells)
            if n_cells == 0:
                continue

            if constraint.mine_count == 0:
                safe_cells.update(constraint.cells)
            elif constraint.mine_count == n_cells:
                mine_cells.update(constraint.cells)

        return safe_cells, mine_cells

    # ── 子集推理 ────────────────────────────────────────

    def apply_subset_rules(self) -> Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]]]:
        """应用子集包含推理."""
        safe_cells: Set[Tuple[int, int]] = set()
        mine_cells: Set[Tuple[int, int]] = set()
        constraints = self.board.constraints
        n = len(constraints)

        for i in range(n):
            ci = constraints[i]
            for j in range(n):
                if i == j:
                    continue
                cj = constraints[j]
                if ci.cells.issubset(cj.cells):
                    diff = cj.cells - ci.cells
                    diff_mines = cj.mine_count - ci.mine_count
                    if diff_mines == 0:
                        safe_cells.update(diff)
                    elif diff_mines == len(diff) and len(diff) > 0:
                        mine_cells.update(diff)

        return safe_cells, mine_cells

    # ── 概率计算 ────────────────────────────────────────

    def calculate_probabilities(self) -> Dict[Tuple[int, int], float]:
        """计算所有未打开单元格的地雷概率."""
        self.board.build_constraints()

        safe, mines = self.apply_trivial_rules()
        safe2, mines2 = self.apply_subset_rules()
        safe.update(safe2)
        mines.update(mines2)

        frontier = self.board.mark_frontier()
        frontier = frontier - safe - mines

        flagged_count = sum(
            1 for r in range(self.board.rows)
            for c in range(self.board.cols)
            if self.board.grid[r][c].is_flagged
        )
        remaining_mines = self.board.total_mines - flagged_count - len(mines)
        if remaining_mines < 0:
            remaining_mines = 0

        all_unopened = {
            (r, c)
            for r in range(self.board.rows)
            for c in range(self.board.cols)
            if not self.board.grid[r][c].is_opened
            and not self.board.grid[r][c].is_flagged
        }
        non_frontier = all_unopened - frontier - safe - mines
        non_frontier_count = len(non_frontier)

        result: Dict[Tuple[int, int], float] = {}
        for pos in mines:
            result[pos] = 1.0
        for pos in safe:
            result[pos] = 0.0

        if not frontier:
            uniform_prob = remaining_mines / max(len(non_frontier), 1)
            for pos in non_frontier:
                result[pos] = min(uniform_prob, 1.0)
            self.last_truncated = False
            return result

        active_constraints = self._filter_constraints(frontier, mines, safe)

        if not active_constraints:
            total_unopened = len(frontier) + len(non_frontier)
            uniform_prob = remaining_mines / max(total_unopened, 1)
            for pos in frontier:
                result[pos] = min(uniform_prob, 1.0)
            for pos in non_frontier:
                result[pos] = min(uniform_prob, 1.0)
            self.last_truncated = False
            return result

        components = self._split_components(frontier, active_constraints)

        # 对每个连通团单独枚举, 记录分布与单格计数
        component_data: List[Tuple[List[int], Dict[Tuple[int, int], List[int]], bool]] = []
        self.last_truncated = False
        for comp_vars, comp_constraints in components:
            dist, cell_dist, truncated = self._enumerate_component(
                comp_vars, comp_constraints
            )
            component_data.append((dist, cell_dist, truncated))
            if truncated:
                self.last_truncated = True

        # 合并所有团的雷数分布
        global_dist = [1]  # global_dist[k] = 各团共 k 个雷的方案数
        for dist, _, _ in component_data:
            new_dist = [0] * (len(global_dist) + len(dist) - 1)
            for i, vi in enumerate(global_dist):
                for j, vj in enumerate(dist):
                    new_dist[i + j] += vi * vj
            global_dist = new_dist

        # 计算分母: Σ_k global_dist[k] * C(N_nf, R-k)
        denom = 0.0
        for k, count in enumerate(global_dist):
            if k > remaining_mines:
                break
            nf = remaining_mines - k
            if nf < 0 or nf > non_frontier_count:
                continue
            denom += count * comb(non_frontier_count, nf)

        if denom <= 0:
            total_unopened = len(frontier) + len(non_frontier)
            uniform_prob = remaining_mines / max(total_unopened, 1)
            for pos in frontier:
                result[pos] = min(uniform_prob, 1.0)
            for pos in non_frontier:
                result[pos] = min(uniform_prob, 1.0)
            return result

        # 计算前线格概率
        for comp_idx, (dist, cell_dist, _) in enumerate(component_data):
            # 其他团的合并分布
            other_dist = self._convolve_except(component_data, comp_idx)

            for pos, pos_counts in cell_dist.items():
                numerator = 0.0
                for k_i, cell_count in enumerate(pos_counts):
                    if cell_count == 0:
                        continue
                    for k_other, other_count in enumerate(other_dist):
                        total_k = k_i + k_other
                        if total_k > remaining_mines:
                            break
                        nf = remaining_mines - total_k
                        if nf < 0 or nf > non_frontier_count:
                            continue
                        numerator += cell_count * other_count * comb(non_frontier_count, nf)
                result[pos] = min(max(numerator / denom, 0.0), 1.0)

        # 非前线概率 = (R - E[k]) / N_nf
        if non_frontier:
            expected_k = 0.0
            for k, count in enumerate(global_dist):
                if k > remaining_mines:
                    break
                nf = remaining_mines - k
                if nf < 0 or nf > non_frontier_count:
                    continue
                expected_k += k * count * comb(non_frontier_count, nf)
            expected_k /= denom
            nf_prob = (remaining_mines - expected_k) / max(non_frontier_count, 1)
            nf_prob = min(max(nf_prob, 0.0), 1.0)
            for pos in non_frontier:
                result[pos] = nf_prob

        return result

    # ── 组件分割 ────────────────────────────────────────

    def _filter_constraints(
        self,
        frontier: Set[Tuple[int, int]],
        mines: Set[Tuple[int, int]],
        safe: Set[Tuple[int, int]],
    ) -> List[Constraint]:
        """过滤约束：移除已经确定的部分."""
        filtered: List[Constraint] = []
        for con in self.board.constraints:
            remaining_cells = con.cells & frontier
            if not remaining_cells:
                continue
            mine_in_con = con.cells & mines
            adjusted_mines = con.mine_count - len(mine_in_con)
            if adjusted_mines < 0:
                adjusted_mines = 0
            filtered.append(Constraint(cells=remaining_cells, mine_count=adjusted_mines))
        return filtered

    def _split_components(
        self,
        frontier: Set[Tuple[int, int]],
        constraints: List[Constraint],
    ) -> List[Tuple[List[Tuple[int, int]], List[Constraint]]]:
        """按约束连通性把前线变量分成独立团."""
        adj: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {p: set() for p in frontier}
        for con in constraints:
            cells = list(con.cells)
            for i in range(len(cells)):
                for j in range(i + 1, len(cells)):
                    adj[cells[i]].add(cells[j])
                    adj[cells[j]].add(cells[i])

        visited: Set[Tuple[int, int]] = set()
        components: List[Tuple[List[Tuple[int, int]], List[Constraint]]] = []
        for start in frontier:
            if start in visited:
                continue
            comp_vars: List[Tuple[int, int]] = []
            queue = [start]
            visited.add(start)
            while queue:
                cur = queue.pop()
                comp_vars.append(cur)
                for nb in adj[cur]:
                    if nb not in visited:
                        visited.add(nb)
                        queue.append(nb)

            comp_set = set(comp_vars)
            comp_constraints = [con for con in constraints if con.cells & comp_set]
            components.append((comp_vars, comp_constraints))

        return components

    # ── 单团枚举 ────────────────────────────────────────

    def _enumerate_component(
        self,
        vars_list: List[Tuple[int, int]],
        constraints: List[Constraint],
    ) -> Tuple[List[int], Dict[Tuple[int, int], List[int]], bool]:
        """枚举单个连通团的所有有效配置.

        Returns:
            dist[k]: 团内恰好 k 个雷的方案数
            cell_dist[pos][k]: 团内恰好 k 个雷且 pos 为雷的方案数
            truncated: 是否因枚举上限而截断
        """
        n_vars = len(vars_list)
        var_index = {pos: idx for idx, pos in enumerate(vars_list)}

        # 约束转换为局部索引
        local_constraints: List[Tuple[List[int], int, int]] = []
        for con in constraints:
            indices = sorted(var_index[c] for c in con.cells if c in var_index)
            if indices:
                local_constraints.append((indices, con.mine_count, len(indices)))

        # 按约束长度排序, 短约束先检查以提升剪枝
        local_constraints.sort(key=lambda x: x[2])

        # 建立变量到约束的索引, 增量检查只扫相关约束
        var_to_constraints: List[List[Tuple[List[int], int]]] = [[] for _ in range(n_vars)]
        for indices, count, _ in local_constraints:
            con_entry = (indices, count)
            for idx in indices:
                var_to_constraints[idx].append(con_entry)

        dist = [0] * (n_vars + 1)
        cell_dist: Dict[Tuple[int, int], List[int]] = {pos: [0] * (n_vars + 1) for pos in vars_list}
        assignment = [0] * n_vars
        current_mines = [0]
        counted = [0]
        truncated = [False]
        max_enum = MAX_ENUMERATIONS_PER_COMPONENT

        def is_valid(var_idx: int) -> bool:
            """检查涉及当前变量的约束是否仍有可能满足."""
            for indices, count in var_to_constraints[var_idx]:
                assigned = 0
                unassigned = 0
                for i in indices:
                    if assignment[i] == 1:
                        assigned += 1
                    elif i > var_idx:
                        unassigned += 1
                if assigned > count:
                    return False
                if assigned + unassigned < count:
                    return False
            return True

        def backtrack(var_idx: int) -> None:
            if counted[0] >= max_enum:
                truncated[0] = True
                return
            if var_idx == n_vars:
                k = current_mines[0]
                dist[k] += 1
                for idx, val in enumerate(assignment):
                    if val:
                        cell_dist[vars_list[idx]][k] += 1
                counted[0] += 1
                return

            # 分支 0/1
            for val in (0, 1):
                if current_mines[0] + val > n_vars:
                    continue
                assignment[var_idx] = val
                current_mines[0] += val
                if is_valid(var_idx):
                    backtrack(var_idx + 1)
                current_mines[0] -= val
                assignment[var_idx] = 0
                if truncated[0]:
                    return

        backtrack(0)
        return dist, cell_dist, truncated[0]

    @staticmethod
    def _convolve_except(
        component_data: List[Tuple[List[int], Dict[Tuple[int, int], List[int]], bool]],
        skip_idx: int,
    ) -> List[int]:
        """计算除 skip_idx 外所有团的雷数分布卷积."""
        result = [1]
        for idx, (dist, _, _) in enumerate(component_data):
            if idx == skip_idx:
                continue
            new_result = [0] * (len(result) + len(dist) - 1)
            for i, vi in enumerate(result):
                for j, vj in enumerate(dist):
                    new_result[i + j] += vi * vj
            result = new_result
        return result
