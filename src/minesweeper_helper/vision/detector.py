"""网格检测与单元格分类模块 - 纯视觉方案识别扫雷盘面."""

from typing import List, Optional, Tuple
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

    def __init__(self) -> None:
        self._grid_left = 0
        self._grid_top = 0
        self._cell_size = 0
        self._rows = 0
        self._cols = 0
        self._panel_h = 0
        self._panel_w = 0

    # ── 网格定位 ─────────────────────────────────────────────

    def find_grid(self, img: np.ndarray) -> bool:
        """定位扫雷棋盘网格.

        优先使用轮廓法(对 Arbiter 外框稳定),轮廓法失败或尺寸非法时
        再回退到颜色扫描法.两种方法都会校验标准扫雷尺寸.
        """
        if img is None or img.size == 0:
            return False
        # 1. 轮廓法优先
        if self._find_grid_by_contour(img):
            return True
        # 2. 颜色扫描法回退
        if self._find_grid_by_scan(img):
            return True
        return False

    def _validate_dimensions(self) -> bool:
        """校验检测到的尺寸是否为合理的扫雷棋盘."""
        if self._cell_size < 8 or self._cell_size > 80:
            return False
        if self._rows not in {8, 9, 16, 30}:
            return False
        if self._cols not in {8, 9, 16, 30}:
            return False
        return True

    def _find_grid_by_scan(self, img: np.ndarray) -> bool:
        """颜色扫描法(原算法)."""
        h, w = img.shape[:2]

        # 1. 网格像素掩膜: 808080±22 或 FFFFFF>235
        bgr = img.astype(np.int16)
        gray_mask = np.all(np.abs(bgr - 128) < 22, axis=2)
        white_mask = np.all(bgr > 235, axis=2)
        grid_mask = gray_mask | white_mask

        # 2. 找网格线: 行/列中网格像素占比 > 阈值
        h_lines = self._scan_grid_lines(grid_mask, axis=0)
        v_lines = self._scan_grid_lines(grid_mask, axis=1)

        if len(h_lines) < 3 or len(v_lines) < 3:
            return False

        # 3. 从间距推算 cell_size
        h_gaps = np.diff(h_lines)
        v_gaps = np.diff(v_lines)
        all_gaps = np.concatenate([h_gaps, v_gaps])
        cell_size = int(round(np.median(all_gaps)))
        if cell_size < 6:
            return False

        # 4. 过滤不规整的线
        h_lines = self._filter_grid_lines(h_lines, cell_size)
        v_lines = self._filter_grid_lines(v_lines, cell_size)
        if len(h_lines) < 3 or len(v_lines) < 3:
            return False

        self._grid_left = int(v_lines[0])
        self._grid_top = int(h_lines[0])
        self._cell_size = cell_size
        self._rows = len(h_lines) - 1
        self._cols = len(v_lines) - 1
        self._panel_h = h
        self._panel_w = w
        self._snap_standard_size()
        return self._validate_dimensions()

    def _find_grid_by_contour(self, img: np.ndarray) -> bool:
        """轮廓法: Arbiter 单元格内部含阴影色,颜色扫描会失效,但外框轮廓稳定."""
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 深灰网格线 (#808080)
        mask = cv2.inRange(gray, 100, 150)
        # 闭运算连接外框断线
        kernel = np.ones((5, 5), dtype=np.uint8)
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 5000:
                continue
            x, y, cw, ch = cv2.boundingRect(cnt)
            aspect = cw / max(ch, 1)
            # 棋盘外框通常是矩形/正方形
            if 0.4 <= aspect <= 2.5:
                candidates.append((area, x, y, cw, ch))

        if not candidates:
            return False

        # 取面积最大的候选
        candidates.sort(reverse=True, key=lambda t: t[0])
        _, x, y, cw, ch = candidates[0]

        # 用标准尺寸推断 cell_size / rows / cols
        best = None
        best_err = float("inf")
        for cs in [16, 20, 24, 28, 30, 32, 36, 40, 48]:
            rows = round(ch / cs)
            cols = round(cw / cs)
            if rows < 2 or cols < 2:
                continue
            if rows not in {8, 9, 16} or cols not in {8, 9, 16, 30}:
                continue
            err = abs(ch - rows * cs) + abs(cw - cols * cs)
            if err < best_err:
                best_err = err
                best = (cs, rows, cols)

        if best is None:
            return False

        self._grid_left = x
        self._grid_top = y
        self._cell_size = best[0]
        self._rows = best[1]
        self._cols = best[2]
        self._panel_h = h
        self._panel_w = w
        return self._validate_dimensions()

    @staticmethod
    def _scan_grid_lines(grid_mask: np.ndarray, axis: int) -> list[int]:
        """沿 axis 扫描,返回网格线位置列表.axis=0 扫描行,axis=1 扫描列."""
        sum_axis = 1 - axis
        length = grid_mask.shape[sum_axis]
        scores = grid_mask.sum(axis=sum_axis) / max(length, 1)
        n = len(scores)

        lines: list[int] = []
        i = 0
        while i < n:
            if scores[i] > 0.50:
                start = i
                while i < n and scores[i] > 0.50:
                    i += 1
                width = i - start
                if 1 <= width <= 4:
                    lines.append((start + i - 1) // 2)
            else:
                i += 1
        return lines

    @staticmethod
    def _filter_grid_lines(lines: list[int], cell_size: int) -> list[int]:
        """只保留与标准间距一致的网格线."""
        if len(lines) < 2:
            return lines
        ref = np.arange(lines[0], lines[-1] + cell_size, cell_size)
        result: list[int] = []
        for p in lines:
            if np.abs(ref - p).min() <= cell_size * 0.35:
                result.append(p)
        return result

    def _snap_standard_size(self) -> None:
        """如果检测尺寸非常接近标准扫雷尺寸,校正到标准值."""
        preferred = {8, 9, 16, 30}

        def _snap(val: int) -> int:
            if val in preferred:
                return val
            if val - 1 in preferred:
                return val - 1
            if val + 1 in preferred:
                return val + 1
            if val * 2 in preferred:
                return val * 2
            if val // 2 in preferred and val % 2 == 0:
                return val // 2
            return val

        self._rows = _snap(self._rows)
        self._cols = _snap(self._cols)

        # ── 顶部多余行修正 ──
        # 计数器底部线被误检为网格线时会多一行.9→8, 17→16 等.
        if self._rows > 0 and self._cell_size > 0:
            for std in sorted(preferred, reverse=True):
                if self._rows == std + 1 and self._rows > std:
                    self._rows = std
                    self._grid_top += self._cell_size
                    break

        # ── 折半修正:如果检测的格子物理尺寸超过面板,必定是误检 ──
        if self._cell_size > 0 and self._panel_h > 0 and self._panel_w > 0:
            cs = self._cell_size
            if self._rows * cs > self._panel_h and self._rows // 2 >= 2:
                self._rows //= 2
            if self._cols * cs > self._panel_w and self._cols // 2 >= 2:
                self._cols //= 2

    # ── 单元格分类 ───────────────────────────────────────────

    def classify_cells_batch(self, cells: List[np.ndarray]) -> List[int]:
        """批量分类单元格，减少重复的图像转换开销."""
        results = []
        for cell_img in cells:
            results.append(self.classify_cell(cell_img))
        return results

    def classify_cell(self, cell_img: np.ndarray) -> int:
        """分类单个单元格图像 (完整 cs×cs 或内部区域).

        判决链: 未开(凸起边框) → 数字 → 空白 → 雷
        先尝试数字识别,可把灰色数字 8 与空白背景区分开.
        """
        if cell_img is None or cell_img.size == 0:
            return CELL_UNOPENED

        h, w = cell_img.shape[:2]
        if h < 8 or w < 8:
            return CELL_UNOPENED

        # 内部区域(去掉边框)用于数字/空白/雷识别
        border = max(2, min(h, w) // 8)
        inner = cell_img[border:h-border, border:w-border]
        if inner.size == 0:
            return CELL_UNOPENED

        gray_inner = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
        hsv_inner = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)

        # 1. 未打开 — 完整单元格有凸起按钮边框(四边亮,内部暗)
        if self._is_unopened(cell_img):
            if self._has_flag(hsv_inner):
                return CELL_FLAG
            return CELL_UNOPENED

        # 2. 数字 — HSV 颜色投票法(包含黑/灰数字 7/8)
        n = self._detect_number(inner, hsv_inner, gray_inner)
        if n >= 0:
            return n

        # 3. 空白 — 内部均匀灰且无彩色
        mu, sd = float(gray_inner.mean()), float(gray_inner.std())
        if sd < 30 and not self._has_color(inner):
            return 0
        # 明亮无彩也视为空白
        if mu > 150 and not self._has_color(inner):
            return 0

        # 4. 地雷 — 暗色区域
        if np.count_nonzero(gray_inner < 50) / gray_inner.size > 0.10:
            return CELL_MINE

        return CELL_UNOPENED

    def _is_unopened(self, cell_img: np.ndarray) -> bool:
        """检测完整单元格是否为未打开的凸起按钮.

        Arbiter 渲染中,未开单元格的顶部/左侧为 #FFFFFF 高亮,
        底部/右侧为 #808080 阴影(因此不能要求四边都亮).
        关键特征: 顶边和左边明显亮于内部.
        """
        h, w = cell_img.shape[:2]
        if h < 8 or w < 8:
            return False
        gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)

        top = float(gray[:2, :].mean())
        left = float(gray[:, :2].mean())
        inner = gray[4:-4, 4:-4] if h > 10 and w > 10 else gray
        inner_mean = float(inner.mean())

        # 顶边和左边必须明显亮于内部;绝对亮度阈值 200 可区分未开按钮
        # (top≥230) 与已开格网格线 (top≈188).
        return (top > 200 and left > 200 and
                top - inner_mean > 35 and
                left - inner_mean > 35)

    def _has_flag(self, hsv: np.ndarray) -> bool:
        """检测红色旗帜 — 仅在 _is_unopened 为真后调用,阈值 6%."""
        m1 = cv2.inRange(hsv, np.array([0, 120, 80]), np.array([10, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([160, 120, 80]), np.array([180, 255, 255]))
        return bool(np.count_nonzero(cv2.bitwise_or(m1, m2)) / m1.size > 0.06)

    def _has_color(self, bgr: np.ndarray) -> bool:
        if bgr.size == 0:
            return False
        r = bgr[:,:,2].astype(np.float32)
        g = bgr[:,:,1].astype(np.float32)
        b = bgr[:,:,0].astype(np.float32)
        return bool(((np.abs(r-g)>25)|(np.abs(r-b)>25)|(np.abs(g-b)>25)).mean() > 0.005)

    @staticmethod
    def _color_mask(bgr: np.ndarray) -> np.ndarray:
        """返回彩色像素掩膜(排除灰度背景)."""
        r = bgr[:,:,2].astype(np.float32)
        g = bgr[:,:,1].astype(np.float32)
        b = bgr[:,:,0].astype(np.float32)
        return ((np.abs(r-g) > 20) |
                (np.abs(r-b) > 20) |
                (np.abs(g-b) > 20))

    def _detect_number(self, bgr: np.ndarray, hsv: np.ndarray, gray: Optional[np.ndarray] = None) -> int:
        """基于 Arbiter 标准数字颜色检测数字.

        颜色来源: 1=#0000FF, 2=#008000, 3=#FF0000, 4=#000080,
                  5=#800000, 6=#008080, 7=#000000, 8=#808080.
        策略: 按饱和度/亮度把像素分为彩色/黑色/灰色/背景,
              再对彩色像素按 H 通道投票.
        """
        if bgr.size == 0:
            return -1

        h = hsv[:,:,0].astype(np.float32)
        s = hsv[:,:,1].astype(np.float32)
        v = hsv[:,:,2].astype(np.float32)
        total = bgr.shape[0] * bgr.shape[1]

        # 黑色: 数字 7 (#000000), V 很低且基本无彩
        black_mask = (v < 70) & (s < 80)
        # 灰色: 数字 8 (#808080), 低饱和且 V 在 70-170 之间(区别于背景 #c0c0c0 的 V~192)
        gray_mask = (s < 50) & (v > 70) & (v < 170)
        # 彩色像素(排除背景 #c0c0c0 的高亮灰)
        color_mask = (s >= 50) | ((s < 50) & (v < 70))

        # 红色: 3(#FF0000, V≈255) / 5(#800000, V≈128)
        red_mask = color_mask & ((h < 15) | (h > 165)) & (s > 80)
        # 蓝色: 1(#0000FF, V≈255) / 4(#000080, V≈128)
        blue_mask = color_mask & (h > 100) & (h < 140) & (s > 80)
        # 绿色: 2(#008000, V≈128)
        green_mask = color_mask & (h > 45) & (h < 80) & (s > 80)
        # 青色: 6(#008080, V≈128)
        cyan_mask = color_mask & (h > 80) & (h < 105) & (s > 80)

        counts = {
            1: float(blue_mask.sum()),
            2: float(green_mask.sum()),
            3: float(red_mask.sum()),
            6: float(cyan_mask.sum()),
            7: float(black_mask.sum()),
            8: float(gray_mask.sum()),
        }

        # 数字笔画通常占单元格的 5%~30%,阈值 4% 可排除噪声
        best_num = -1
        best_ratio = 0.04
        for num, cnt in counts.items():
            ratio = cnt / total
            if ratio > best_ratio:
                best_ratio = ratio
                best_num = num

        # 区分同色系深浅
        if best_num == 3:
            red_v = v[red_mask]
            if red_v.size > 0 and red_v.mean() < 180:
                return 5
            return 3

        if best_num == 1:
            blue_v = v[blue_mask]
            if blue_v.size > 0 and blue_v.mean() < 180:
                return 4
            return 1

        return best_num

    # ── 盘面解析 ─────────────────────────────────────────────

    def parse_board(self, img: np.ndarray
                    ) -> Tuple[Optional[List[List[CellState]]], int, int, int, int]:
        """解析整个盘面.

        Returns:
            (grid | None, rows, cols, grid_left, grid_top)
        """
        if not self.find_grid(img):
            return None, 0, 0, 0, 0

        rows, cols = self._rows, self._cols
        if rows <= 0 or cols <= 0 or rows > 50 or cols > 50:
            return None, 0, 0, 0, 0

        cs = self._cell_size

        grid: List[List[CellState]] = []
        for r in range(rows):
            row_cells: List[CellState] = []
            for c in range(cols):
                x = self._grid_left + c * cs
                y = self._grid_top + r * cs
                if (y < 0 or x < 0 or
                        y + cs > img.shape[0] or
                        x + cs > img.shape[1]):
                    row_cells.append(CellState(CELL_UNOPENED))
                    continue
                cell_img = img[y:y + cs, x:x + cs]
                row_cells.append(CellState(self.classify_cell(cell_img)))
            grid.append(row_cells)

        return grid, rows, cols, self._grid_left, self._grid_top

    def update_cell(self, img: np.ndarray, r: int, c: int) -> CellState:
        cs = self._cell_size
        x = self._grid_left + c * cs
        y = self._grid_top + r * cs
        if (y < 0 or x < 0 or
                y + cs > img.shape[0] or
                x + cs > img.shape[1]):
            return CellState(CELL_UNOPENED)
        cell_img = img[y:y + cs, x:x + cs]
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
