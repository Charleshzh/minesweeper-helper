"""计数器+棋盘联合诊断脚本.

用法:
    uv run python tests/counter_diagnostic.py

会保存:
    tests/diagnostic_latest.png       原始截图
    tests/diagnostic_counter_roi.png  计数器区域(左右计数器框出)
    tests/diagnostic_left_digit_N.png  左计数器每个数字
    tests/diagnostic_right_digit_N.png 右计数器每个数字
"""

import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJ / "src"))

import cv2
import numpy as np

from minesweeper_helper.vision.capture import ScreenCapture
from minesweeper_helper.vision.detector import BoardDetector
from minesweeper_helper.vision.counter_reader import CounterReader, _detect_red, _split_blocks, _recognize


def main():
    cap = ScreenCapture()
    if not cap.find_game_window():
        print("❌ 找不到游戏窗口")
        sys.exit(1)

    # 多试几次,分别用 PrintWindow 和 mss
    img = None
    for prefer_mss in (False, True):
        img = cap.capture(prefer_mss=prefer_mss)
        if img is not None:
            print(f"✓ 截图成功 (prefer_mss={prefer_mss}), 尺寸={img.shape[1]}x{img.shape[0]}")
            break
    if img is None:
        print("❌ 截图失败")
        sys.exit(1)

    cv2.imwrite(str(PROJ / "tests" / "diagnostic_latest.png"), img)
    print(f"  已保存 tests/diagnostic_latest.png")

    # 1. 棋盘检测
    det = BoardDetector()
    grid_ok = det.find_grid(img)
    print(f"\n棋盘检测: {'OK' if grid_ok else 'FAIL'}")
    if grid_ok:
        print(f"  rows={det.dimensions[0]}, cols={det.dimensions[1]}, cell_size={det.cell_size}")
        print(f"  grid_offset={det.grid_offset}")
    else:
        # 保存灰度网格检测中间图
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cv2.imwrite(str(PROJ / "tests" / "diagnostic_no_grid.png"), gray)
        print("  已保存 tests/diagnostic_no_grid.png")

    # 2. 计数器定位(基于棋盘)
    cr = CounterReader()
    if grid_ok:
        gl, gt = det.grid_offset
        cs = det.cell_size
        rows, cols = det.dimensions
        gw = cols * cs
        locate_ok = cr.locate(img, gl, gt, gw, cs)
        print(f"\n计数器定位(locate): {'OK' if locate_ok else 'FAIL'}")
        print(f"  left_rect={cr.left_rect}")
        print(f"  right_rect={cr.right_rect}")

        if locate_ok:
            # 画出计数器 ROI
            vis = img.copy()
            for name, rect in [("left", cr.left_rect), ("right", cr.right_rect)]:
                if rect:
                    x, y, w, h = rect
                    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(vis, name, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imwrite(str(PROJ / "tests" / "diagnostic_counter_roi.png"), vis)
            print("  已保存 tests/diagnostic_counter_roi.png")

            # 读取并打印每个数字
            for name, rect in [("left", cr.left_rect), ("right", cr.right_rect)]:
                if not rect:
                    continue
                x, y, w, h = rect
                roi = img[y:y + h, x:x + w]
                red = _detect_red(roi)
                row_sum = red.sum(axis=1)
                nonzero_rows = np.where(row_sum > 0)[0]
                if len(nonzero_rows) >= 5:
                    y1, y2 = int(nonzero_rows[0]), int(nonzero_rows[-1] + 1)
                    cropped = roi[y1:y2, :]
                    red2 = _detect_red(cropped)
                    col_sum = red2.sum(axis=0)
                    blocks = _split_blocks(col_sum)
                    print(f"\n  {name} 计数器 blocks={blocks}")
                    for i, (s, e) in enumerate(blocks):
                        digit_img = cropped[:, s:e]
                        d = _recognize(digit_img)
                        cv2.imwrite(str(PROJ / "tests" / f"diagnostic_{name}_digit_{i}.png"), digit_img)
                        print(f"    digit[{i}] x={s}-{e} w={e-s} → {d}")

            # 最终读取
            remaining, timer = cr.read(img)
            print(f"\n最终读取: remaining={remaining}, timer={timer}")

    # 3. 如果棋盘检测失败,尝试直接用红色像素块定位计数器(整图上半部分)
    if not grid_ok or not locate_ok:
        print("\n尝试全图红色像素块定位计数器...")
        h, w = img.shape[:2]
        header = img[:h // 3, :]
        red = _detect_red(header)
        col_sum = red.sum(axis=0)
        blocks = _split_blocks(col_sum)
        print(f"  全图顶部 1/3 红色 blocks={blocks}")
        valid = []
        for s, e in blocks:
            rows = np.where(red[:, s:e].any(axis=1))[0]
            if len(rows) < 8:
                continue
            bh = int(rows[-1] - rows[0] + 1)
            bw = e - s
            if bh < 10 or bw < 5:
                continue
            valid.append((s, int(rows[0]), bw, bh))
        print(f"  有效数字块={valid}")


if __name__ == "__main__":
    main()
