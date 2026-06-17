"""网格检测与单元格分类模块 - 纯视觉方案识别扫雷盘面."""

from typing import List, Optional, Tuple
from collections import Counter
import cv2
import numpy as np


# ── 单元格状态常量 ────────────────────────────────────────────
CELL_UNOPENED = -1
CELL_MINE = -2
CELL_FLAG = -3
CELL_QUESTION = -4
CELL_EXPLODED = -5
# 0-8 表示已打开单元格的数字


class CellState:
    """单元格状态."""

    __slots__ = ("value", "is_opened", "is_flagged")
    value: int
    is_opened: bool
    is_flagged: bool

    def __init__(self, value: int = CELL_UNOPENED) -> None:
        self.value = value
        self.is_opened = value >= 0
        self.is_flagged = value == CELL_FLAG

    def __repr__(self) -> str:
        if self.value == CELL_UNOPENED:
            return "·"
        if self.value == CELL_FLAG:
            return "F"
        if self.value == CELL_QUESTION:
            return "?"
        if self.value == CELL_MINE:
            return "*"
        if self.value == CELL_EXPLODED:
            return "X"
        return str(self.value)


class BoardDetector:
    """扫雷盘面检测器 - 从截图中识别网格和单元格状态."""

    # HSV 颜色范围（用于区分单元格状态）
    UNOPENED_HSV_LOW = np.array([0, 0, 140])
    UNOPENED_HSV_HIGH = np.array([180, 30, 255])
    OPENED_HSV_LOW = np.array([0, 0, 100])
    OPENED_HSV_HIGH = np.array([180, 20, 170])
    RED_LOW1 = np.array([0, 100, 80])
    RED_HIGH1 = np.array([10, 255, 255])
    RED_LOW2 = np.array([160, 100, 80])
    RED_HIGH2 = np.array([180, 255, 255])
    BLUE_LOW = np.array([100, 100, 80])
    BLUE_HIGH = np.array([130, 255, 255])
    GREEN_LOW = np.array([40, 100, 80])
    GREEN_HIGH = np.array([80, 255, 255])
    CYAN_LOW = np.array([85, 100, 80])
    CYAN_HIGH = np.array([100, 255, 255])
    FLAG_LOW1 = np.array([0, 120, 80])
    FLAG_HIGH1 = np.array([10, 255, 255])
    FLAG_LOW2 = np.array([160, 120, 80])
    FLAG_HIGH2 = np.array([180, 255, 255])

    def __init__(self) -> None:
        self._grid_left: int = 0
        self._grid_top: int = 0
        self._cell_size: int = 16
        self._rows: int = 0
        self._cols: int = 0

    # ── 网格定位 ─────────────────────────────────────────────

    def find_grid(self, img: np.ndarray) -> bool:
        """定位扫雷棋盘网格。

        完全基于像素能量分析，不使用 HoughLines ——
        避免被窗口装饰线干扰。

        流程:
        A. 灰度阈值 → 最大灰色矩形 → 游戏面板
        B. 面板内行/列差分 → 能量投影
        C. 能量自相关 → 单元格周期
        D. 滑动窗口周期性评分 → 网格边界
        E. 相位对齐 → 第一条网格线
        F. 按周期生成全部网格线
        """
        if img is None or img.size == 0:
            return False

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_h, img_w = gray.shape

        # ── A. 找灰色面板 ──────────────────────────────────
        panel_mask = cv2.inRange(gray, np.array(135), np.array(220))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        panel_mask = cv2.morphologyEx(panel_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            panel_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return False

        largest = max(contours, key=cv2.contourArea)
        px, py, pw, ph = cv2.boundingRect(largest)
        if pw < 80 or ph < 80:
            return False

        panel = gray[py:py + ph, px:px + pw]
        ph_in, pw_in = panel.shape

        # ── B. 差分能量投影 ────────────────────────────────
        row_diff = np.abs(np.diff(panel.astype(np.float32), axis=0))
        col_diff = np.abs(np.diff(panel.astype(np.float32), axis=1))
        row_energy = row_diff.mean(axis=1)
        col_energy = col_diff.mean(axis=0)

        # ── C. 自相关得周期 ────────────────────────────────
        cell_size = self._autocorr_period(row_energy, col_energy)
        if cell_size < 8:
            return False

        # ── D. 周期边界 ────────────────────────────────────
        gt, gb = self._periodic_bounds(row_energy, cell_size)
        gl, gr = self._periodic_bounds(col_energy, cell_size)

        if (gb - gt) < cell_size * 3 or (gr - gl) < cell_size * 3:
            return False

        # ── E. 相位对齐 ────────────────────────────────────
        # 尝试所有偏移，选产生最多等间距线的那个
        h_phase = self._best_grid_phase(
            row_energy[gt:gb], cell_size, gt, gb
        )
        v_phase = self._best_grid_phase(
            col_energy[gl:gr], cell_size, gl, gr
        )

        # ── F. 生成网格线 ──────────────────────────────────
        lines_h = self._gen_lines(h_phase, cell_size, gt, gb)
        lines_v = self._gen_lines(v_phase, cell_size, gl, gr)

        # ── G. 能量过滤：剔除面板边框等弱能量伪网格线 ──────
        lines_h = self._trim_weak_edges(lines_h, row_energy, cell_size)
        lines_v = self._trim_weak_edges(lines_v, col_energy, cell_size)

        if len(lines_h) < 3 or len(lines_v) < 3:
            return False

        self._grid_left = px + lines_v[0]
        self._grid_top = py + lines_h[0]
        self._cell_size = cell_size
        self._rows = len(lines_h) - 1
        self._cols = len(lines_v) - 1

        # ── 尺寸校正：Arbiter 标准尺寸 ────────────────────
        self._snap_standard_size()

        return 2 <= self._rows <= 50 and 2 <= self._cols <= 50

    def _snap_standard_size(self) -> None:
        """如果检测尺寸非常接近标准扫雷尺寸，校正到标准值.

        面板边框可能与网格同周期对齐，导致多检测 1 行/列。
        Arbiter 标准尺寸: 初级 8/9, 中级 16, 高级 16×30.
        自定义模式允许 8~30 任意组合，但整十数(10/20/30)和 8/9/16 最常见。
        """
        # 优先匹配常见标准尺寸，否则允许 8~30 范围
        preferred = {8, 9, 16, 30}
        full_range = set(range(8, 31))

        def _snap(val: int) -> int:
            if val in preferred:
                return val
            # ±1 修正到 preferred
            if val - 1 in preferred:
                return val - 1
            if val + 1 in preferred:
                return val + 1
            # 放宽到 full_range
            if val in full_range:
                return val
            if val - 1 in full_range:
                return val - 1
            if val + 1 in full_range:
                return val + 1
            return val

        self._rows = _snap(self._rows)
        self._cols = _snap(self._cols)

    # ── 子方法 ──────────────────────────────────────────────

    @staticmethod
    def _autocorr_period(row_e: np.ndarray, col_e: np.ndarray) -> int:
        """自相关求棋盘单元格周期 (px)。"""
        periods: list[int] = []
        for energy in (row_e, col_e):
            n = len(energy)
            if n < 32:
                continue
            s = energy - energy.mean()
            corr = np.correlate(s, s, mode='full')
            corr = corr[len(corr) // 2:]
            limit = min(n, 300)
            corr = corr[:limit]
            if len(corr) < 16:
                continue
            lo, hi = 8, min(50, limit)
            if hi <= lo:
                continue
            seg = corr[lo:hi]
            idx = int(np.argmax(seg)) + lo
            if idx > 0 and corr[idx] > corr[0] * 0.1:
                periods.append(idx)

        if not periods:
            for energy in (row_e, col_e):
                p = BoardDetector._peaks_period(energy)
                if p >= 8:
                    periods.append(p)

        return int(round(np.median(periods))) if periods else 0

    @staticmethod
    def _peaks_period(energy: np.ndarray) -> int:
        """从能量曲线的峰值间距估算周期（后备方案）。"""
        n = len(energy)
        if n < 16:
            return 0
        t = float(energy.mean()) + float(energy.std()) * 0.5
        peaks: list[int] = []
        for i in range(2, n - 2):
            if energy[i] > t:
                if (energy[i] >= energy[i - 1] and
                        energy[i] >= energy[i + 1] and
                        (energy[i] > energy[i - 2] or
                         energy[i] > energy[i + 2])):
                    peaks.append(i)
        if len(peaks) < 3:
            return 0
        gaps = [peaks[i + 1] - peaks[i] for i in range(len(peaks) - 1)]
        c = Counter(round(g) for g in gaps if 8 <= g <= 50)
        return c.most_common(1)[0][0] if c else 0

    @staticmethod
    def _periodic_bounds(energy: np.ndarray, period: int) -> Tuple[int, int]:
        """通过周期性评分找到网格的起止位置。

        原理：网格线在固定周期位置有高能量。对所有相位偏移评分，
        选能量最高的相位，然后找该相位下的连续高能量段。
        """
        n = len(energy)
        if n < period * 3:
            return 0, n

        # 对每个相位计算 period 位置的平均能量
        phase_scores = np.zeros(period, dtype=np.float32)
        for offset in range(period):
            vals = energy[offset:n:period]
            phase_scores[offset] = float(vals.mean())

        best_phase = int(np.argmax(phase_scores))

        # 在该相位上取所有 period 位置的能量
        positions = list(range(best_phase, n, period))
        line_energy = np.array([float(energy[i]) for i in positions])

        if len(line_energy) < 4:
            return 0, n

        # 阈值：网格线能量远高于非网格线（~100 vs ~5）
        # 使用最高能量值的 40% 作为阈值，只保留真正的强网格线
        threshold = float(line_energy.max()) * 0.4

        # 找连续高能量段
        mask = line_energy >= threshold
        best_start, best_len = 0, 0
        cur_start, cur_len = 0, 0
        for i, v in enumerate(mask):
            if v:
                if cur_len == 0:
                    cur_start = i
                cur_len += 1
            else:
                if cur_len > best_len:
                    best_len, best_start = cur_len, cur_start
                cur_len = 0
        if cur_len > best_len:
            best_len, best_start = cur_len, cur_start

        if best_len < 3:
            return 0, n

        # ── 修剪首尾极弱线 ───────────────────────────────
        # 网格线能量均匀，边框线显著偏弱（通常 < 网格均值×0.55）
        seg_energies = line_energy[best_start:best_start + best_len]
        grid_mean = float(np.mean(seg_energies))
        weak_threshold = grid_mean * 0.75

        # 只修剪两端，且不超过 2 条（避免误伤网格线）
        trimmed_start = 0
        while (trimmed_start < 2 and best_start + trimmed_start < best_start + best_len - 1
               and line_energy[best_start + trimmed_start] < weak_threshold):
            trimmed_start += 1

        trimmed_end = 0
        while (trimmed_end < 2 and best_len - trimmed_start - trimmed_end > 1):
            idx = best_start + best_len - 1 - trimmed_end
            if line_energy[idx] >= weak_threshold:
                break
            trimmed_end += 1

        best_start += trimmed_start
        best_len -= trimmed_start + trimmed_end

        if best_len < 3:
            return 0, n

        start = positions[best_start]
        end = positions[best_start + best_len - 1]
        return max(0, start), min(n - 1, end)

    @staticmethod
    def _best_grid_phase(energy: np.ndarray, period: int,
                         lo: int, hi: int) -> int:
        """找最佳相位偏移——使网格线在 [lo, hi] 内最多且能量最高."""
        n = len(energy)
        best_phase = lo
        best_lines = 0
        best_score = -1e9
        # 尝试 period 范围内的所有偏移
        for offset in range(period):
            phase = lo + offset
            lines = 0
            score = 0.0
            for p in range(phase, hi + 1, period):
                idx = p - lo
                if 0 <= idx < n:
                    lines += 1
                    score += float(energy[idx])
            # 优先选线数多的，同线数选分数高的
            if lines > best_lines or (lines == best_lines and score > best_score):
                best_lines = lines
                best_score = score
                best_phase = phase
        return best_phase

    @staticmethod
    def _gen_lines(phase: int, step: int, lo: int, hi: int) -> list[int]:
        """生成等间距网格线，限制在 [lo, hi]."""
        lines: list[int] = []
        p = phase
        while p <= hi:
            if p >= lo:
                lines.append(p)
            p += step
        return lines

    @staticmethod
    def _trim_weak_edges(lines: list[int], energy: np.ndarray,
                         step: int) -> list[int]:
        """剔除两端能量显著低于主网格线的伪边界线.

        面板边框可能和网格同周期对齐，被误识别为网格线。
        真正的网格线能量高且均匀，伪线能量偏低。
        """
        if len(lines) < 5:
            return lines

        n = len(energy)
        # 收集每条候选线的能量
        line_energies = [
            float(energy[p]) if 0 <= p < n else 0.0
            for p in lines
        ]

        # 网格线的能量阈值 = 最高能量线的 50%
        max_e = max(line_energies)
        if max_e <= 0:
            return lines
        threshold = max_e * 0.5

        # 从两端向内收缩，直到遇到足够强的线
        # 前端收缩
        start = 0
        for i in range(len(lines)):
            if line_energies[i] >= threshold:
                start = i
                break
        # 后端收缩
        end = len(lines) - 1
        for i in range(len(lines) - 1, -1, -1):
            if line_energies[i] >= threshold:
                end = i
                break

        # 对齐到 step 的整数倍（确保间距一致）
        trimmed = lines[start:end + 1]

        # 安全检查：保证至少 3 条线且间距一致
        if len(trimmed) < 3:
            return lines

        return trimmed

    # ── 单元格分类 ───────────────────────────────────────────

    def classify_cell(self, cell_img: np.ndarray) -> int:
        """分类单个单元格图像.

        判决链: 旗 → 未开 → 空白 → 数字 → 雷
        mss 截图为亮图(R≈176)，适用 HSV 阈值。
        """
        if cell_img is None or cell_img.size == 0:
            return CELL_UNOPENED

        gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(cell_img, cv2.COLOR_BGR2HSV)
        hh, ww = cell_img.shape[:2]
        m = max(1, min(hh, ww) // 6)
        inner = cell_img[m:-m, m:-m] if hh > m * 2 and ww > m * 2 else cell_img
        gray_in = gray[m:-m, m:-m] if hh > m * 2 and ww > m * 2 else gray

        # 1. 旗帜 — 红色像素比例
        if self._has_flag(hsv):
            return CELL_FLAG

        # 2. 未打开 — 凸起按钮: 顶/左边比内部亮
        if self._is_unopened(gray):
            return CELL_UNOPENED

        # 3. 空白 — 均匀灰且无彩色
        if gray_in.size > 0:
            mu, sd = float(gray_in.mean()), float(gray_in.std())
            if sd < 25 and not self._has_color(inner):
                return 0

        # 4. 数字 — 通道差值法
        n = self._detect_number(inner, hsv)
        if n >= 0:
            return n

        # 5. 地雷 — 暗色区域
        if gray_in.size > 0 and np.count_nonzero(gray_in < 50) / gray_in.size > 0.10:
            return CELL_MINE

        return CELL_UNOPENED

    def _is_unopened(self, gray: np.ndarray) -> bool:
        h, w = gray.shape
        if h < 4 or w < 4:
            return False
        # 顶部2行 vs 内层2行
        top = gray[0:2, 2:w-2].mean() if h >= 4 else 0
        mid = gray[2:4, 2:w-2].mean() if h >= 6 else 0
        return bool((top - mid) > 4)

    def _has_flag(self, hsv: np.ndarray) -> bool:
        m1 = cv2.inRange(hsv, np.array([0, 120, 80]), np.array([10, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([160, 120, 80]), np.array([180, 255, 255]))
        return bool(np.count_nonzero(cv2.bitwise_or(m1, m2)) / m1.size > 0.05)

    def _has_color(self, bgr: np.ndarray) -> bool:
        if bgr.size == 0: return False
        r = bgr[:,:,2].astype(np.float32)
        g = bgr[:,:,1].astype(np.float32)
        b = bgr[:,:,0].astype(np.float32)
        return bool(((np.abs(r-g)>25)|(np.abs(r-b)>25)|(np.abs(g-b)>25)).mean() > 0.005)

    def _detect_number(self, bgr: np.ndarray, hsv: np.ndarray) -> int:
        if bgr.size == 0: return -1
        r = bgr[:,:,2].astype(np.float32)
        g = bgr[:,:,1].astype(np.float32)
        b = bgr[:,:,0].astype(np.float32)
        n = r.size
        red_p = float(((r-g>25)&(r-b>25)).sum()/n)
        blue_p = float(((b-r>20)&(b-g>15)).sum()/n)
        green_p = float(((g-r>25)&(g-b>20)).sum()/n)
        dark_p = float((cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)<60).sum()/n)
        tests = [(blue_p,0.01,1),(green_p,0.01,2),(red_p,0.01,3),
                 (blue_p,0.05,4),(red_p,0.04,5),(dark_p,0.03,7),(dark_p,0.01,8)]
        best,bc=-1,0.005
        for px,th,num in tests:
            if px>th and px>bc: bc=px;best=num
        return best

    # ── 盘面解析 ─────────────────────────────────────────────

    def parse_board(self, img: np.ndarray
                    ) -> Tuple[Optional[List[List[CellState]]], int, int, int, int]:
        """解析整个盘面。

        Returns:
            (grid | None, rows, cols, grid_left, grid_top)
        """
        if not self.find_grid(img):
            return None, 0, 0, 0, 0

        rows, cols = self._rows, self._cols
        if rows <= 0 or cols <= 0 or rows > 50 or cols > 50:
            return None, 0, 0, 0, 0

        cs = self._cell_size
        inner = max(2, cs - 4)
        off = (cs - inner) // 2

        grid: List[List[CellState]] = []
        for r in range(rows):
            row_cells: List[CellState] = []
            for c in range(cols):
                x = self._grid_left + c * cs + off
                y = self._grid_top + r * cs + off
                if (y < 0 or x < 0 or
                        y + inner > img.shape[0] or
                        x + inner > img.shape[1]):
                    row_cells.append(CellState(CELL_UNOPENED))
                    continue
                cell_img = img[y:y + inner, x:x + inner]
                row_cells.append(CellState(self.classify_cell(cell_img)))
            grid.append(row_cells)

        return grid, rows, cols, self._grid_left, self._grid_top

    def update_cell(self, img: np.ndarray, r: int, c: int) -> CellState:
        cs = self._cell_size
        inner = max(2, cs - 4)
        off = (cs - inner) // 2
        x = self._grid_left + c * cs + off
        y = self._grid_top + r * cs + off
        if (y < 0 or x < 0 or
                y + inner > img.shape[0] or
                x + inner > img.shape[1]):
            return CellState(CELL_UNOPENED)
        cell_img = img[y:y + inner, x:x + inner]
        return CellState(self.classify_cell(cell_img))

    @property
    def grid_offset(self) -> Tuple[int, int]:
        return (self._grid_left, self._grid_top)

    @property
    def cell_size(self) -> int:
        return self._cell_size

    @property
    def dimensions(self) -> Tuple[int, int]:
        return (self._rows, self._cols)
