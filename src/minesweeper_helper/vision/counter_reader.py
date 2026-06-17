"""七段数码管计数器识别模块.

读取 Minesweeper Arbiter 窗口顶部的红色七段数码管计数器（颜色 #FF0000）。
- 左计数器: 剩余雷数
- 右计数器: 计时器（秒）
"""

from typing import Optional, Tuple
import numpy as np

# ── 七段管 → 数字 查表 ─────────────────────────────────────
# 段名: A(顶横) B(右上竖) C(右下竖) D(底横) E(左下竖) F(左上竖) G(中横)
# bit:  0=A, 1=B, 2=C, 3=D, 4=E, 5=F, 6=G
_SEGMENT_MAP: dict[int, int] = {
    0b0111111: 0, 0b0000110: 1, 0b1011011: 2, 0b1001111: 3,
    0b1100110: 4, 0b1101101: 5, 0b1111101: 6, 0b0000111: 7,
    0b1111111: 8, 0b1101111: 9,
}

# 每段的 ROI（百分比坐标，相对于单个数字的宽高）
_SEG_ROIS: list[Tuple[float, float, float, float]] = [
    (0.15, 0.00, 0.85, 0.16),   # A 顶横
    (0.82, 0.10, 1.00, 0.48),   # B 右上竖
    (0.82, 0.52, 1.00, 0.90),   # C 右下竖
    (0.15, 0.84, 0.85, 1.00),   # D 底横
    (0.00, 0.52, 0.18, 0.90),   # E 左下竖
    (0.00, 0.10, 0.18, 0.48),   # F 左上竖
    (0.15, 0.42, 0.85, 0.58),   # G 中横
]


class CounterReader:
    """七段数码管计数器读取器."""

    def __init__(self) -> None:
        self._left_rect: Optional[Tuple[int, int, int, int]] = None
        self._right_rect: Optional[Tuple[int, int, int, int]] = None

    # ── 定位 ────────────────────────────────────────────────

    def locate_counters(self, img: np.ndarray) -> bool:
        """在窗口截图中定位左右两个计数器.

        通过红色像素的垂直投影切分每一位数字。
        """
        if img is None or img.size == 0:
            return False

        # 只在窗口顶部 1/5 搜索
        top_h = max(img.shape[0] // 5, 60)
        top = img[:top_h, :, :]

        red_mask = _detect_red(top)

        # 垂直投影切分
        col_sum = red_mask.sum(axis=0)
        blocks = _split_blocks(col_sum)
        if len(blocks) < 2:
            return False

        # 按 x 分左右两组
        mid_x = (blocks[0][0] + blocks[-1][1]) // 2
        left_blocks = [b for b in blocks if b[0] < mid_x]
        right_blocks = [b for b in blocks if b[0] > mid_x]

        if len(left_blocks) < 1 or len(right_blocks) < 1:
            return False

        # 计算每个数字块在红掩码中的包围盒（严格版）
        def _box(b: Tuple[int, int]) -> Optional[Tuple[int, int, int, int]]:
            s, e = b
            block_total = int(col_sum[s:e].sum())
            if block_total < 20:
                return None
            rows = np.where(red_mask[:, s:e].any(axis=1))[0]
            h = len(rows)
            if h < 8:
                return None
            return (s, int(rows[0]), e - s, int(rows[-1] - rows[0] + 1))

        left_digits = [_box(b) for b in left_blocks]
        right_digits = [_box(b) for b in right_blocks]
        left_digits = [d for d in left_digits if d is not None]
        right_digits = [d for d in right_digits if d is not None]

        if not left_digits or not right_digits:
            return False

        self._left_rect = _merge(left_digits)  # type: ignore[arg-type]
        self._right_rect = _merge(right_digits)  # type: ignore[arg-type]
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
            self._read_counter(img, self._left_rect),
            self._read_counter(img, self._right_rect),
        )

    def read_remaining(self, img: np.ndarray) -> Optional[int]:
        """读取剩余雷数（左计数器）."""
        if self._left_rect is None:
            return None
        return self._read_counter(img, self._left_rect)

    def read_timer(self, img: np.ndarray) -> Optional[int]:
        """读取计时器秒数（右计数器）."""
        if self._right_rect is None:
            return None
        return self._read_counter(img, self._right_rect)

    def _read_counter(
        self, img: np.ndarray, rect: Tuple[int, int, int, int]
    ) -> Optional[int]:
        x, y, w, h = rect
        if y + h > img.shape[0] or x + w > img.shape[1]:
            return None

        roi = img[y:y + h, x:x + w]
        red = _detect_red(roi)

        # 纵向裁剪：只保留有红色像素的行
        row_sum = red.sum(axis=1)
        nonzero_rows = np.where(row_sum > 0)[0]
        if len(nonzero_rows) < 5:
            return None
        y1, y2 = int(nonzero_rows[0]), int(nonzero_rows[-1] + 1)
        roi = roi[y1:y2, :]
        red = _detect_red(roi)  # 重新检测裁剪后的 red mask

        # 垂直投影切分
        col_sum = red.sum(axis=0)
        blocks = _split_blocks(col_sum)
        if not blocks:
            return None

        value = 0
        for s, e in blocks:
            digit_img = roi[:, s:e]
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
    mss_ok = (r > 160) & (r - g > 35) & (r - b > 35)
    pw_ok = (r > 140) & (g < 80) & (b < 80)
    return mss_ok | pw_ok


def _split_blocks(col_sum: np.ndarray) -> list[Tuple[int, int]]:
    """从垂直投影切分连续非零块。间隙中有少量残留红像素(≤2)也视为断开."""
    blocks: list[Tuple[int, int]] = []
    in_block = False
    start = 0
    for x in range(len(col_sum)):
        # 残留 ≤2px 视为间隙
        if col_sum[x] > 2 and not in_block:
            start = x
            in_block = True
        elif col_sum[x] <= 2 and in_block:
            w = x - start
            if 5 <= w <= 30:
                blocks.append((start, x))
            in_block = False
    if in_block:
        w = len(col_sum) - start
        if 5 <= w <= 30:
            blocks.append((start, len(col_sum)))
    return blocks


def _recognize(digit_img: np.ndarray) -> int:
    """识别单个七段数字图像 → 0-9 或 -1."""
    h, w = digit_img.shape[:2]
    if h < 10 or w < 5:
        return -1

    red = _detect_red(digit_img)

    pattern = 0
    for i, (rx1, ry1, rx2, ry2) in enumerate(_SEG_ROIS):
        x1 = max(0, int(rx1 * w))
        y1 = max(0, int(ry1 * h))
        x2 = min(w, int(rx2 * w))
        y2 = min(h, int(ry2 * h))
        if x2 <= x1 or y2 <= y1:
            continue
        seg = red[y1:y2, x1:x2]
        if seg.size == 0:
            continue
        if np.count_nonzero(seg) / seg.size > 0.18:
            pattern |= (1 << i)

    return _SEGMENT_MAP.get(pattern, -1)


def _merge(boxes: list[Tuple[int, int, int, int]]) -> Tuple[int, int, int, int]:
    """合并多个数字包围盒为计数器区域."""
    x = min(b[0] for b in boxes)
    y = min(b[1] for b in boxes)
    w = max(b[0] + b[2] for b in boxes) - x
    h = max(b[1] + b[3] for b in boxes) - y
    return (x, y, w, h)
