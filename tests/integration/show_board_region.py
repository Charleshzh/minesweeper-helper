r"""截取并显示棋盘区域，供人工审核。

用法:
    D:\python\mimesweeperHelper\.venv\Scripts\python.exe tests/show_board_region.py
"""

import sys
from pathlib import Path
PROJ = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJ / "src"))

import cv2
import numpy as np

from minesweeper_helper.vision.capture import ScreenCapture
from minesweeper_helper.vision.detector import BoardDetector


def main():
    cap = ScreenCapture()
    if not cap.find_game_window():
        print("❌ 找不到游戏窗口")
        sys.exit(1)

    img = cap.capture()
    if img is None:
        print("❌ 截图失败")
        sys.exit(1)

    print(f"窗口: {cap.window_rect}")
    print(f"截图尺寸: {img.shape[1]}×{img.shape[0]}")

    det = BoardDetector()
    if not det.find_grid(img):
        print("❌ 无法识别棋盘网格")
        sys.exit(1)

    cs = det.cell_size
    rows, cols = det.dimensions
    gl, gt = det.grid_offset

    # 棋盘区域: 含顶部留白(计数器/笑脸)，底部和左右各留半格边距
    header_h = int(cs * 2.6)  # 计数器 + 笑脸 约占 2.6 格高度
    margin = cs // 2
    grid_w = cols * cs
    grid_h = rows * cs
    x1 = max(0, gl - margin)
    y1 = max(0, gt - header_h)
    x2 = min(img.shape[1], gl + grid_w + margin)
    y2 = min(img.shape[0], gt + grid_h + margin)

    print(f"检测到棋盘: {rows}×{cols} 格, 单元格={cs}px")
    print(f"棋盘区域: ({x1},{y1}) → ({x2},{y2}) 尺寸={x2-x1}×{y2-y1}")

    # 裁剪棋盘区域（含顶部留白）
    board_img = img[y1:y2, x1:x2]

    # 叠加网格线（红色，半透明）— 网格在裁剪图中的偏移
    grid_ox = gl - x1  # 网格在裁剪图中的 x 偏移
    grid_oy = gt - y1  # 网格在裁剪图中的 y 偏移
    overlay = board_img.copy()
    for r in range(rows + 1):
        y = grid_oy + r * cs
        cv2.line(overlay, (grid_ox, y), (grid_ox + grid_w, y), (0, 0, 255), 1)
    for c in range(cols + 1):
        x = grid_ox + c * cs
        cv2.line(overlay, (x, grid_oy), (x, grid_oy + grid_h), (0, 0, 255), 1)

    # 半透明叠加: 70% 原图 + 30% 网格线
    annotated = cv2.addWeighted(board_img, 0.7, overlay, 0.3, 0)

    # 保存
    out_dir = PROJ / "tests"
    cv2.imwrite(str(out_dir / "board_raw.png"), board_img)
    cv2.imwrite(str(out_dir / "board_annotated.png"), annotated)
    print(f"\n已保存:")
    print(f"  {out_dir / 'board_raw.png'}       — 原始棋盘截图")
    print(f"  {out_dir / 'board_annotated.png'}  — 叠加网格线(红色)")

    # 打开图片
    import os
    os.startfile(str(out_dir / "board_annotated.png"))


if __name__ == "__main__":
    main()
