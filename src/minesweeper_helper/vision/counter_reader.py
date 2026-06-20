"""七段数码管计数器识别模块.

读取 Minesweeper Arbiter 窗口顶部的红色七段数码管计数器（颜色 #FF0000）。
- 左计数器: 剩余雷数
- 右计数器: 计时器（秒）

优化策略：
1. 红色检测兼容 mss/PrintWindow 两种截图来源。
2. 块切分后，对单数字同时执行：
   - 几何特征分类（对 Arbiter 斜体数码管更鲁棒）
   - 传统段模式匹配（作为校验/回退）
3. 优先取几何分类结果；若几何结果不自信，再比较段模式匹配得分。
"""

from typing import List, Optional, Tuple

import cv2
import numpy as np


# 每段的 ROI（百分比坐标，相对于单个数字的宽高）
_SEG_ROIS: list[Tuple[float, float, float, float]] = [
    (0.20, 0.00, 0.80, 0.20),   # A 顶横
    (0.60, 0.00, 1.00, 0.50),   # B 右上竖
    (0.60, 0.50, 1.00, 1.00),   # C 右下竖
    (0.20, 0.80, 0.80, 1.00),   # D 底横
    (0.00, 0.50, 0.45, 1.00),   # E 左下竖
    (0.00, 0.00, 0.45, 0.50),   # F 左上竖
    (0.20, 0.40, 0.80, 0.60),   # G 中横
]

# 段模式到数字的映射（顺序与 _SEG_ROIS 一致：A=0, B=1, ... G=6）
_SEGMENT_MAP = {
    0b0111111: 0,  # ABCDEF
    0b0000110: 1,  # BC
    0b1011011: 2,  # ABDEG
    0b1001111: 3,  # ABCDG
    0b1100110: 4,  # BCFG
    0b1011101: 5,  # ACDFG
    0b1011111: 6,  # ACDEFG
    0b0000111: 7,  # ABC
    0b1111111: 8,  # ABCDEFG
    0b1101111: 9,  # ABCDFG
}


class CounterReader:
    """七段数码管计数器读取器.

    利用棋盘位置推算计数器区域（网格上方 2~3 格高度）。
    """

    def __init__(self) -> None:
        self._left_rect: Optional[Tuple[int, int, int, int]] = None
        self._right_rect: Optional[Tuple[int, int, int, int]] = None
        self._left_digits: List[Tuple[int, int, int, int]] = []
        self._right_digits: List[Tuple[int, int, int, int]] = []

    # ── 定位 ────────────────────────────────────────────────

    def locate(self, img, grid_left, grid_top, grid_w, cell_size):
        """根据棋盘位置定位左右计数器."""
        if img is None or img.size == 0:
            return False

        header_h = int(cell_size * 2.5)
        y1 = max(0, grid_top - header_h)
        y2 = grid_top
        x1 = grid_left
        x2 = min(img.shape[1], grid_left + grid_w)

        if y2 - y1 < 20 or x2 - x1 < 40:
            return False

        header = img[y1:y2, x1:x2]
        red = _detect_red(header)

        col_sum = red.sum(axis=0)
        blocks = _split_blocks(col_sum)
        if len(blocks) < 2:
            return False

        # 过滤噪声
        valid = []
        for s, e in blocks:
            rows = np.where(red[:, s:e].any(axis=1))[0]
            if len(rows) < 2:
                continue
            bh = int(rows[-1] - rows[0] + 1)
            bw = e - s
            if bh < 4 or bw < 4:
                continue
            valid.append((s, int(rows[0]), bw, bh))
        if len(valid) < 2:
            return False

        # 按 x 位置分为左右两组
        valid_sorted = sorted(valid, key=lambda v: v[0])
        gaps = [
            (valid_sorted[i + 1][0] - (valid_sorted[i][0] + valid_sorted[i][2]), i)
            for i in range(len(valid_sorted) - 1)
        ]
        max_gap, split_idx = max(gaps, key=lambda x: x[0])
        if max_gap < 10:
            return False

        left_blocks = valid_sorted[: split_idx + 1]
        right_blocks = valid_sorted[split_idx + 1 :]
        if not left_blocks or not right_blocks:
            return False

        self._left_digits = [
            (x1 + s, y1 + r, bw, bh) for s, r, bw, bh in left_blocks
        ]
        self._right_digits = [
            (x1 + s, y1 + r, bw, bh) for s, r, bw, bh in right_blocks
        ]
        self._left_rect = _blocks_rect(left_blocks, x1, y1)
        self._right_rect = _blocks_rect(right_blocks, x1, y1)
        return True

    @property
    def left_rect(self) -> Optional[Tuple[int, int, int, int]]:
        return self._left_rect

    @property
    def right_rect(self) -> Optional[Tuple[int, int, int, int]]:
        return self._right_rect

    # ── 读取 ────────────────────────────────────────────────

    def read(self, img: np.ndarray) -> Tuple[Optional[int], Optional[int]]:
        """读取两个计数器 → (剩余雷数, 计时器秒数)."""
        if self._left_rect is None or self._right_rect is None:
            return None, None
        return (
            self._read_counter(img, self._left_digits),
            self._read_counter(img, self._right_digits),
        )

    def read_remaining(self, img: np.ndarray) -> Optional[int]:
        if self._left_rect is None:
            return None
        return self._read_counter(img, self._left_digits)

    def read_timer(self, img: np.ndarray) -> Optional[int]:
        if self._right_rect is None:
            return None
        return self._read_counter(img, self._right_digits)

    def _read_counter(
        self,
        img: np.ndarray,
        digits: List[Tuple[int, int, int, int]],
    ) -> Optional[int]:
        value = 0
        for x, y, w, h in digits:
            if y + h > img.shape[0] or x + w > img.shape[1]:
                return None
            digit_img = img[y:y + h, x:x + w]
            d = _recognize(digit_img)
            if d < 0:
                return None
            value = value * 10 + d
        return value


# ═══════════════════════════════════════════════════════════════
#  底层
# ═══════════════════════════════════════════════════════════════

def _detect_red(bgr: np.ndarray) -> np.ndarray:
    """检测红色像素."""
    r = bgr[:, :, 2].astype(np.int32)
    g = bgr[:, :, 1].astype(np.int32)
    b = bgr[:, :, 0].astype(np.int32)
    # mss 屏幕截图：红色通道明显强于绿蓝
    mss_ok = (r > 120) & (r - g > 35) & (r - b > 35)
    # PrintWindow 截图：红色高饱和，绿蓝较低
    pw_ok = (r > 120) & (g < 100) & (b < 100)
    return mss_ok | pw_ok


def _split_blocks(col_sum):
    """从垂直投影切分连续非零块。合并同属一个数字的碎片."""
    blocks = []
    in_block = False
    start = 0
    for x in range(len(col_sum)):
        if col_sum[x] > 1 and not in_block:
            start = x
            in_block = True
        elif col_sum[x] <= 1 and in_block:
            w = x - start
            if 3 <= w <= 30:
                blocks.append((start, x))
            in_block = False
    if in_block:
        w = len(col_sum) - start
        if 3 <= w <= 30:
            blocks.append((start, len(col_sum)))

    # 合并同属一个数字的碎片（如数字0左右两竖条之间的空隙）
    if len(blocks) >= 2:
        merged = []
        cur = blocks[0]
        for b in blocks[1:]:
            gap = b[0] - cur[1]
            combined_w = b[1] - cur[0]
            if gap <= 16 and combined_w <= 32:
                cur = (cur[0], b[1])
            else:
                merged.append(cur)
                cur = b
        merged.append(cur)
        return merged
    return blocks


def _blocks_rect(
    blocks: List[Tuple[int, int, int, int]],
    offset_x: int,
    offset_y: int,
) -> Tuple[int, int, int, int]:
    x1 = offset_x + min(v[0] for v in blocks)
    y1 = offset_y + min(v[1] for v in blocks)
    x2 = offset_x + max(v[0] + v[2] for v in blocks)
    y2 = offset_y + max(v[1] + v[3] for v in blocks)
    return x1, y1, x2 - x1, y2 - y1


def _recognize(digit_img: np.ndarray) -> int:
    """识别单个七段数字图像 → 0-9 或 -1."""
    h, w = digit_img.shape[:2]
    if h < 10 or w < 3:
        return -1

    red = _detect_red(digit_img)

    # 形态学闭运算连接段内断线
    kernel = np.ones((3, 3), dtype=np.uint8)
    red = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_CLOSE, kernel)

    # 裁剪到红色内容，去除不必要的空白边距
    ys, xs = np.where(red > 0)
    if len(xs) == 0:
        return -1
    margin = 1
    y1 = max(0, int(ys.min()) - margin)
    y2 = min(h, int(ys.max()) + 1 + margin)
    x1 = max(0, int(xs.min()) - margin)
    x2 = min(w, int(xs.max()) + 1 + margin)
    red = red[y1:y2, x1:x2]
    h, w = red.shape

    # 极窄块 -> 1
    if w <= 8:
        return 1

    geo_digit, geo_conf = _classify_by_geometry(red)
    seg_digit, seg_conf = _classify_by_segments(red, w, h)

    # 优先几何分类；若几何置信度低且段分类给出明确结果，则采用段分类
    if geo_conf >= 0.75:
        return geo_digit
    if seg_conf >= 0.65 and seg_digit >= 0:
        return seg_digit
    if geo_digit >= 0:
        return geo_digit
    if seg_digit >= 0:
        return seg_digit
    # 仍然失败且很窄，回退为 1
    if w <= 12:
        return 1
    return -1


def _classify_by_segments(red: np.ndarray, w: int, h: int) -> Tuple[int, float]:
    """基于七段 ROI 投票分类，返回 (数字, 置信度)."""
    pattern = 0
    ratios = []
    for i, (rx1, ry1, rx2, ry2) in enumerate(_SEG_ROIS):
        x1 = max(0, int(rx1 * w))
        y1 = max(0, int(ry1 * h))
        x2 = min(w, int(rx2 * w))
        y2 = min(h, int(ry2 * h))
        if x2 <= x1 or y2 <= y1:
            ratios.append(0.0)
            continue
        seg = red[y1:y2, x1:x2]
        ratio = np.count_nonzero(seg) / seg.size
        ratios.append(ratio)
        if ratio > 0.18:
            pattern |= (1 << i)

    digit = _SEGMENT_MAP.get(pattern, -1)
    # 置信度用识别段数/预期段数估计
    expected_bits = bin(pattern).count("1") if digit < 0 else _count_expected_bits(digit)
    conf = 0.0
    if expected_bits > 0:
        matched = sum(1 for r in ratios if r > 0.18)
        conf = matched / expected_bits
    return digit, conf


def _count_expected_bits(digit: int) -> int:
    """返回标准七段数字应点亮的段数."""
    return bin({
        0: 0b0111111,
        1: 0b0000110,
        2: 0b1011011,
        3: 0b1001111,
        4: 0b1100110,
        5: 0b1011101,
        6: 0b1011111,
        7: 0b0000111,
        8: 0b1111111,
        9: 0b1101111,
    }[digit]).count("1")


def _classify_by_geometry(red: np.ndarray) -> Tuple[int, float]:
    """基于几何/投影特征分类 Arbiter 斜体数码管.

    返回 (数字, 置信度). 置信度 0-1, -1 表示无法判断.
    """
    h, w = red.shape[:2]
    total = np.count_nonzero(red)
    # 区域占比
    _ = total / (h * w)

    # 垂直半区
    left_half = red[:, : max(1, w // 2)]
    right_half = red[:, max(w // 2, w - 1):]
    left_ratio = np.count_nonzero(left_half) / max(total, 1)
    right_ratio = np.count_nonzero(right_half) / max(total, 1)

    # 水平三区（用于调试/未来扩展，保留计算）
    _ = red[: h // 3, :]
    _ = red[h // 3 : 2 * h // 3, :]
    _ = red[2 * h // 3 :, :]

    # 关键横条检测
    top_bar = _bar_score(red, 0.15, 0.35)
    mid_bar = _bar_score(red, 0.43, 0.57)
    bot_bar = _bar_score(red, 0.65, 0.85)

    # 左右竖条
    left_top = _vert_score(red, 0.0, 0.45, 0.0, 0.5)
    left_bot = _vert_score(red, 0.0, 0.45, 0.5, 1.0)
    right_top = _vert_score(red, 0.55, 1.0, 0.0, 0.5)
    right_bot = _vert_score(red, 0.55, 1.0, 0.5, 1.0)
    # 候选投票
    scores = {d: 0.0 for d in range(10)}

    # 0: 空心，上下都有，中间弱，左右都强
    if (top_bar > 0.4 and bot_bar > 0.4 and mid_bar < 0.35 and
            left_ratio > 0.3 and right_ratio > 0.3 and
            left_top > 0.35 and left_bot > 0.35 and right_top > 0.35 and right_bot > 0.35):
        scores[0] += 1.0
    # 8: 全有，填充高
    elif (top_bar > 0.4 and mid_bar > 0.4 and bot_bar > 0.4 and
            left_top > 0.35 and left_bot > 0.35 and right_top > 0.35 and right_bot > 0.35):
        scores[8] += 1.0
    # 1: 右偏重，中间横条完整，左侧很少
    if right_ratio > 0.55 and mid_bar > 0.5 and left_ratio < 0.3:
        scores[1] += 1.0
    # 7: 顶横 + 右上，中下弱
    if top_bar > 0.4 and right_ratio > 0.55 and bot_bar < 0.35 and mid_bar < 0.5:
        scores[7] += 1.0
    # 4: 中横强，左上弱，右上强，底横弱
    if mid_bar > 0.5 and right_ratio > 0.5 and left_top < 0.35 and bot_bar < 0.35:
        scores[4] += 1.0
    # 3: 顶/中/底横都有，右侧强，左上弱
    if top_bar > 0.35 and mid_bar > 0.35 and bot_bar > 0.35 and right_ratio > 0.5 and left_ratio < 0.4:
        scores[3] += 1.0
    # 2: 上中下有，左上弱，右下弱，左下强
    if (top_bar > 0.35 and mid_bar > 0.35 and bot_bar > 0.35 and
            right_bot < 0.4 and left_top < 0.4 and left_bot > 0.35):
        scores[2] += 1.0
    # 5: 顶/中/底有，左下强，右上弱
    if (top_bar > 0.35 and mid_bar > 0.35 and bot_bar > 0.35 and
            left_bot > 0.4 and right_top < 0.45):
        scores[5] += 1.0
    # 6: 类似 5，但右侧下也有
    if (top_bar > 0.35 and mid_bar > 0.35 and bot_bar > 0.35 and
            left_bot > 0.4 and right_bot > 0.4 and right_top < 0.45):
        scores[6] += 1.0
    # 9: 类似 8 但左下弱
    if (top_bar > 0.35 and mid_bar > 0.35 and bot_bar > 0.35 and
            left_top > 0.35 and right_top > 0.35 and right_bot > 0.35 and left_bot < 0.35):
        scores[9] += 1.0

    best = max(scores, key=scores.get)
    conf = scores[best]
    if conf <= 0:
        return -1, 0.0
    return best, min(conf, 1.0)


def _bar_score(red: np.ndarray, y1r: float, y2r: float) -> float:
    """检测水平横条的存在度."""
    h, w = red.shape
    y1 = max(0, int(h * y1r))
    y2 = min(h, int(h * y2r))
    if y2 <= y1 or w <= 0:
        return 0.0
    strip = red[y1:y2, :]
    # 投影到 x 轴，看有多少列有红色像素
    col_any = (strip.sum(axis=0) > 0).astype(np.float32)
    # 要求中间区域连续
    return float(col_any.mean())


def _vert_score(
    red: np.ndarray,
    x1r: float,
    x2r: float,
    y1r: float,
    y2r: float,
) -> float:
    """检测某区域竖条存在度."""
    h, w = red.shape
    x1 = max(0, int(w * x1r))
    x2 = min(w, int(w * x2r))
    y1 = max(0, int(h * y1r))
    y2 = min(h, int(h * y2r))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    region = red[y1:y2, x1:x2]
    return float((region.sum(axis=1) > 0).mean())
