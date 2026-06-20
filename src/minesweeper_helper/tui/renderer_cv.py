"""基于 OpenCV 的快速截图+概率叠加渲染.

使用 cv2 直接在 numpy 数组上绘制, 避免 PIL ImageDraw 的逐像素开销和
颜色空间转换, 速度比原 PIL 版本提升约 20-30 倍.
"""

from typing import Dict, Tuple

import cv2
import numpy as np

from ..solver.board import Board


# BGR 颜色
_PROB_COLORS_BGR = {
    "safe": (0, 220, 0),
    "low": (0, 230, 230),
    "mid": (0, 120, 255),
    "high": (0, 0, 255),
    "mine": (0, 0, 200),
    "text": (255, 255, 255),
    "border_safe": (0, 160, 0),
    "border_mine": (0, 0, 160),
    "border_unknown": (100, 100, 100),
}

_NUMBER_COLORS_BGR = {
    1: (255, 0, 0),
    2: (0, 128, 0),
    3: (0, 0, 255),
    4: (128, 0, 0),
    5: (0, 0, 128),
    6: (128, 128, 0),
    7: (0, 0, 0),
    8: (128, 128, 128),
}


def _pick_overlay_color(prob: float) -> Tuple[int, int, int]:
    """根据概率选择叠加色."""
    if prob == 0.0:
        return _PROB_COLORS_BGR["safe"]
    if prob == 1.0:
        return _PROB_COLORS_BGR["mine"]
    if prob < 0.30:
        return _PROB_COLORS_BGR["low"]
    if prob < 0.50:
        return _PROB_COLORS_BGR["mid"]
    return _PROB_COLORS_BGR["high"]


def _prob_text(prob: float) -> str:
    """概率转短文本."""
    if prob == 0.0:
        return "0"
    if prob == 1.0:
        return "+"
    pct = int(prob * 100)
    if pct < 10:
        return str(pct)
    if pct < 100:
        return chr(0x61 + (pct // 10 - 1))  # a=10, b=20, ..., i=90
    return "+"


def _cell_border_color(cell, prob: float) -> Tuple[int, int, int]:
    """为不同状态单元格选择边框颜色."""
    if cell.is_flagged:
        return _PROB_COLORS_BGR["border_mine"]
    if cell.is_opened:
        return (180, 180, 180)
    if prob == 0.0:
        return _PROB_COLORS_BGR["border_safe"]
    if prob == 1.0:
        return _PROB_COLORS_BGR["border_mine"]
    return _PROB_COLORS_BGR["border_unknown"]


def render_board_overlay(
    screenshot: np.ndarray,
    board: Board,
    probabilities: Dict[Tuple[int, int], float],
    grid_left: int,
    grid_top: int,
    cell_size: int,
    *,
    max_size: int = 600,
    show_grid: bool = True,
    show_probabilities: bool = True,
) -> np.ndarray:
    """渲染带叠加信息的棋盘截图, 返回 BGR numpy 数组.

    区分度：
    - 已打开格：浅灰边框，中心显示识别到的数字（半透明，辅助核对）
    - 确认安全格（概率 0）：绿色边框 + 绿色叠加，文字 "0"
    - 确认地雷格（概率 1 或已标记旗）：红色边框 + 红色粗框，文字 "+" 或旗标
    - 概率格：黄/橙/红半透明叠加 + 文字 a-i/数字
    """
    rows, cols = board.rows, board.cols
    x1, y1 = grid_left, grid_top
    x2 = x1 + cols * cell_size
    y2 = y1 + rows * cell_size

    h, w = screenshot.shape[:2]
    x1c = max(0, x1)
    y1c = max(0, y1)
    x2c = min(w, x2)
    y2c = min(h, y2)

    board_bgr = screenshot[y1c:y2c, x1c:x2c].copy()
    dx = x1 - x1c
    dy = y1 - y1c

    # 概率/状态叠加层
    if show_probabilities:
        overlay = np.zeros_like(board_bgr)
        has_overlay = False
        for r in range(rows):
            cy = r * cell_size + dy
            for c in range(cols):
                cell = board.grid[r][c]
                cx = c * cell_size + dx
                if cell.is_opened:
                    continue
                if cell.is_flagged:
                    # 已标记旗直接当必雷处理
                    cv2.rectangle(
                        overlay,
                        (cx + 1, cy + 1),
                        (cx + cell_size - 1, cy + cell_size - 1),
                        _PROB_COLORS_BGR["mine"],
                        -1,
                    )
                    has_overlay = True
                    continue
                prob = probabilities.get((r, c), -1.0)
                if prob < 0.0:
                    continue
                color = _pick_overlay_color(prob)
                cv2.rectangle(
                    overlay,
                    (cx + 1, cy + 1),
                    (cx + cell_size - 1, cy + cell_size - 1),
                    color,
                    -1,
                )
                has_overlay = True

        if has_overlay:
            board_bgr = cv2.addWeighted(board_bgr, 1.0, overlay, 0.45, 0)

    # 边框与文字
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.35, cell_size * 0.022)
    thickness = max(1, int(cell_size * 0.06))
    for r in range(rows):
        cy = r * cell_size + dy
        for c in range(cols):
            cell = board.grid[r][c]
            cx = c * cell_size + dx
            prob = probabilities.get((r, c), -1.0)
            border = _cell_border_color(cell, prob)

            # 所有单元格画边框，状态一目了然
            cv2.rectangle(
                board_bgr,
                (cx + 1, cy + 1),
                (cx + cell_size - 1, cy + cell_size - 1),
                border,
                2,
            )

            if cell.is_opened:
                # 已打开格：中心显示识别数字，半透明
                val = cell.value
                if 1 <= val <= 8:
                    text = str(val)
                    color = _NUMBER_COLORS_BGR.get(val, (0, 0, 0))
                    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
                    tx = cx + (cell_size - tw) // 2
                    ty = cy + (cell_size + th) // 2
                    cv2.putText(
                        board_bgr,
                        text,
                        (tx, ty),
                        font,
                        scale,
                        color,
                        thickness,
                        cv2.LINE_AA,
                    )
            elif cell.is_flagged:
                text = "F"
                (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
                tx = cx + (cell_size - tw) // 2
                ty = cy + (cell_size + th) // 2
                cv2.putText(board_bgr, text, (tx, ty), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
            elif prob >= 0.0:
                text = _prob_text(prob)
                (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
                tx = cx + (cell_size - tw) // 2
                ty = cy + (cell_size + th) // 2
                cv2.putText(
                    board_bgr,
                    text,
                    (tx, ty),
                    font,
                    scale,
                    _PROB_COLORS_BGR["text"],
                    thickness,
                    cv2.LINE_AA,
                )

    # 网格线
    if show_grid:
        grid_color = (255, 255, 255)
        for c in range(cols + 1):
            x = c * cell_size + dx
            cv2.line(board_bgr, (x, 0), (x, rows * cell_size), grid_color, 1)
        for r in range(rows + 1):
            y = r * cell_size + dy
            cv2.line(board_bgr, (0, y), (cols * cell_size, y), grid_color, 1)

    # 缩放
    out_h, out_w = board_bgr.shape[:2]
    if max(out_w, out_h) > max_size:
        scale = max_size / max(out_w, out_h)
        out_w = int(out_w * scale)
        out_h = int(out_h * scale)
        board_bgr = cv2.resize(
            board_bgr, (out_w, out_h), interpolation=cv2.INTER_NEAREST
        )

    return board_bgr


def draw_legend(
    canvas: np.ndarray,
    x: int,
    y: int,
    cell_size: int,
) -> int:
    """在画布右上角/指定位置绘制图例，返回图例占用的总高度."""
    items = [
        ("0", _PROB_COLORS_BGR["safe"], "安全 0%"),
        ("a", _PROB_COLORS_BGR["low"], "10-30% 低"),
        ("b", _PROB_COLORS_BGR["mid"], "30-50% 中"),
        ("i", _PROB_COLORS_BGR["high"], "50-90% 高"),
        ("+", _PROB_COLORS_BGR["mine"], "100% 雷"),
        ("3", _NUMBER_COLORS_BGR.get(3, (0, 0, 0)), "已打开"),
        ("F", _PROB_COLORS_BGR["mine"], "已标记"),
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    line_h = 22
    pad = 6
    box = cell_size

    bg_w = 160
    bg_h = len(items) * line_h + pad * 2
    cv2.rectangle(canvas, (x, y), (x + bg_w, y + bg_h), (30, 30, 30), -1)
    cv2.rectangle(canvas, (x, y), (x + bg_w, y + bg_h), (200, 200, 200), 1)

    for i, (sym, color, desc) in enumerate(items):
        by = y + pad + i * line_h
        # 小色块
        cv2.rectangle(canvas, (x + pad, by), (x + pad + box, by + box), color, -1)
        # 文字
        cv2.putText(
            canvas,
            f"{sym} = {desc}",
            (x + pad + box + 6, by + box - 2),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return bg_h
