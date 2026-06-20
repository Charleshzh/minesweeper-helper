r"""分类器验证脚本 - 对当前盘面逐格对比真实状态 vs 分类器预测.

用法:
    D:\python\mimesweeperHelper\.venv\Scripts\python.exe tests/verify_classifier.py

要求: 游戏正在运行，盘面上有一些已打开的数字格/旗帜格.
"""

import sys
from pathlib import Path
PROJ = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJ / "src"))

import cv2
import numpy as np

from minesweeper_helper.vision.capture import ScreenCapture
from minesweeper_helper.vision.detector import (
    BoardDetector, CELL_UNOPENED, CELL_FLAG, CELL_MINE, CELL_EXPLODED,
)
from minesweeper_helper.vision.counter_reader import CounterReader

NAMES = {-5: "爆", -3: "旗", -2: "雷", -1: "··",
         0:" 0",1:" 1",2:" 2",3:" 3",4:" 4",5:" 5",6:" 6",7:" 7",8:" 8"}

# 紧凑单字符映射（用于棋盘输出）
CHAR_MAP = {-5: "💥", -3: "🚩", -2: "💣", -1: "⬜",
            0: "  ", 1: " 1", 2: " 2", 3: " 3", 4: " 4",
            5: " 5", 6: " 6", 7: " 7", 8: " 8"}


def _print_board(cells, rows: int, cols: int) -> None:
    """打印识别到的棋盘，含行列标号."""
    # 列标
    col_header = "   " + "".join(f"{c:>2}" for c in range(cols))
    print(col_header)
    print("  ┌" + "─" * (cols * 2) + "┐")
    for r in range(rows):
        line = f"{r:2d}│"
        for c in range(cols):
            v = cells[r][c].value
            line += CHAR_MAP.get(v, " ?")
        line += f"│{r:2d}"
        print(line)
    print("  └" + "─" * (cols * 2) + "┘")
    print(col_header)


def main():
    cap = ScreenCapture()
    if not cap.find_game_window():
        print("❌ 找不到游戏窗口"); sys.exit(1)

    print(f"窗口: {cap.window_rect}")
    img = cap.capture()
    if img is None:
        print("❌ 截图失败"); sys.exit(1)

    det = BoardDetector()
    cells, rows, cols, gl, gt = det.parse_board(img)
    if cells is None:
        print("❌ 无法识别棋盘"); sys.exit(1)

    cs = det.cell_size
    print(f"棋盘: {cols}x{rows}, 单元格大小={cs}px")

    # 统计盘面组成
    from collections import Counter
    cnt = Counter(cs_.value for row in cells for cs_ in row)
    print(f"盘面分布: {dict(cnt)}")
    print()

    # ── 输出棋盘 ──
    print("识别棋盘:")
    _print_board(cells, rows, cols)
    print()

    # 逐格对比: 用 classify_cell 重新分类每个格子(排除未开格)
    total, ok, err = 0, 0, []
    confusion = {}  # (实际,预测) → 计数

    inner = max(2, cs - 4)
    off = (cs - inner) // 2 if cs > 4 else 0

    for r in range(rows):
        for c in range(cols):
            actual = cells[r][c].value
            if actual == CELL_UNOPENED:
                continue

            # 提取单元格图像（只用格子内像素）
            x = gl + c * cs + off
            y = gt + r * cs + off
            if not (0 <= y + inner <= img.shape[0] and
                    0 <= x + inner <= img.shape[1]):
                continue

            cell_img = img[y:y + inner, x:x + inner]
            predicted = det.classify_cell(cell_img)
            total += 1

            pair = (actual, predicted)
            confusion[pair] = confusion.get(pair, 0) + 1

            if predicted == actual:
                ok += 1
            else:
                err.append((r, c, actual, predicted))

    acc = ok / max(total, 1)
    print(f"对比: {ok}/{total} 正确 = {acc:.0%}")
    print()

    # ── 混淆矩阵 ──
    print("混淆矩阵 (行=实际, 列=预测):")
    labels = sorted(set(k[0] for k in confusion) |
                    set(k[1] for k in confusion))
    header = "实际\\预测│" + "".join(f"{NAMES.get(l,str(l)):>4}" for l in labels)
    print(header)
    print("─" * len(header))
    for al in labels:
        line = f"{NAMES.get(al,str(al)):>8}│"
        for pl in labels:
            line += f"{confusion.get((al,pl),0):>4}"
        print(line)
    print()

    # ── 错误详情 ──
    if err:
        print(f"❌ {len(err)} 个错误:")
        for r, c, a, p in err[:15]:
            print(f"  ({r:2d},{c:2d}) 实际={NAMES[a]} 预测={NAMES[p]}")
        if len(err) > 15:
            print(f"  ...还有 {len(err)-15} 个")

    # ── 诊断提示 ──
    print()
    flag_mislabel = sum(1 for (a,p),n in confusion.items()
                        if a == CELL_FLAG and p != CELL_FLAG)
    num_undetected = sum(1 for (a,p),n in confusion.items()
                         if a >= 0 and p == CELL_UNOPENED)
    red_mix = sum(1 for (a,p),n in confusion.items()
                  if a in (3,5) and p == CELL_FLAG)
    unop_mislabel = sum(1 for (a,p),n in confusion.items()
                        if a == CELL_UNOPENED and p >= 0)

    if flag_mislabel:
        print(f"⚠ 旗帜未被识出: {flag_mislabel} 个 → 检查 FLAG HSV 阈值")
    if num_undetected:
        print(f"⚠ 数字未识别: {num_undetected} 个 → 检查 _is_unopened 的 V/S 阈值")
    if red_mix:
        print(f"⚠ 红色数字(3/5)误判为旗帜: {red_mix} 个 → _has_flag 阈值太低")
    if unop_mislabel:
        print(f"⚠ 未开格误判为数字: {unop_mislabel} 个")
    if acc == 1.0:
        print("✅ 分类器全部正确!")

    # 保存第一个错误格的图像用于调试
    if err:
        r, c_, a, p = err[0]
        x, y = gl + c_*cs+off, gt + r*cs+off
        debug_img = img[y:y+inner, x:x+inner]
        cv2.imwrite(str(PROJ / "tests" / f"err_r{r}_c{c_}_a{a}_p{p}.png"),
                    debug_img)
        print(f"\n已保存第一个错误格: tests/err_r{r}_c{c_}_a{a}_p{p}.png")


if __name__ == "__main__":
    main()
