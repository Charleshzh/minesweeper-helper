"""单元格样本采集器（被动观察模式）.

自动监控扫雷盘面。当检测到新状态的单元格时自动截图保存。
用户正常游戏即可，采集器在后台收集所有状态的样本。

启动后:
1. 自动发现游戏窗口并确保非最小化
2. 每秒扫描盘面
3. 发现新出现/新状态的单元格 → 保存到 data/cells/{label}/ 目录
4. 按 Ctrl+C 停止并输出统计
"""

import os, sys, time
from pathlib import Path
from collections import defaultdict

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root / "src"))

import cv2
import numpy as np

from minesweeper_helper.vision.capture import ScreenCapture
from minesweeper_helper.vision.detector import (
    BoardDetector,
    CELL_UNOPENED, CELL_MINE, CELL_FLAG, CELL_EXPLODED,
)
from minesweeper_helper.vision.counter_reader import CounterReader

OUTPUT_DIR = _project_root / "data" / "cells"
SCAN_INTERVAL = 1.0
MAX_PER_LABEL = 30

LABEL_NAMES = {
    -5: "爆炸", -3: "旗帜", -2: "地雷",
    0: "空白", 1: "1", 2: "2", 3: "3", 4: "4",
    5: "5", 6: "6", 7: "7", 8: "8",
}


def save_cell(img: np.ndarray, label: int, r: int, c: int,
              idx: int) -> None:
    d = OUTPUT_DIR / str(label)
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / f"r{r}_c{c}_{idx}.png"), img)


def main() -> None:
    print("=" * 60)
    print("  单元格样本被动采集器")
    print("=" * 60)
    print(f"  输出: {OUTPUT_DIR}")
    print(f"  扫描间隔: {SCAN_INTERVAL}s  |  每类上限: {MAX_PER_LABEL}")
    print(f"  按 Ctrl+C 停止")
    print()

    capture = ScreenCapture()
    detector = BoardDetector()
    counter_reader = CounterReader()

    if not capture.find_game_window():
        print("错误: 找不到游戏窗口")
        sys.exit(1)

    # 确保非最小化
    try:
        import win32gui, win32con
        win32gui.ShowWindow(capture.hwnd, win32con.SW_RESTORE)
        time.sleep(0.3)
    except Exception:
        pass

    print(f"窗口: {capture.window_rect}")
    print("开始监控盘面... (请手动进行游戏)")
    print()

    saved: dict[tuple[int, int], set[int]] = defaultdict(set)
    stats: dict[int, int] = defaultdict(int)
    sample_id = 0
    last_board_hash = ""

    try:
        while True:
            img = capture.capture()
            if img is None:
                time.sleep(0.5)
                continue

            cells, rows, cols, gl, gt = detector.parse_board(img)
            if cells is None or rows == 0:
                time.sleep(0.5)
                continue

            # 读计数器
            counter_reader.locate_counters(img)
            rem, flg = counter_reader.read(img)

            # 计算盘面哈希用于检测变化
            board_hash = "".join(
                str(cells[r][c].value) for r in range(rows) for c in range(cols)
            )
            cs = detector.cell_size

            # 只在盘面变化时收集
            new_count = 0
            for r in range(rows):
                for c in range(cols):
                    val = cells[r][c].value
                    if val == CELL_UNOPENED:
                        continue
                    pos = (r, c)
                    if val in saved[pos]:
                        continue
                    if stats[val] >= MAX_PER_LABEL:
                        continue

                    inner = max(2, cs - 4)
                    off = (cs - inner) // 2
                    x = gl + c * cs + off
                    y = gt + r * cs + off
                    if not (0 <= y and y + inner <= img.shape[0] and
                            0 <= x and x + inner <= img.shape[1]):
                        continue

                    cell_img = img[y:y + inner, x:x + inner]
                    save_cell(cell_img, val, r, c, sample_id)
                    saved[pos].add(val)
                    stats[val] += 1
                    sample_id += 1
                    new_count += 1

            if new_count > 0:
                print(
                    f"  💾 +{new_count} (总 {sample_id}) | "
                    f"盘面 {cols}×{rows} 剩余雷={rem} | "
                    f"分布: {dict(stats)}"
                )

            last_board_hash = board_hash
            time.sleep(SCAN_INTERVAL)

    except KeyboardInterrupt:
        pass

    print()
    print("=" * 60)
    print("  采集完成!")
    print("=" * 60)
    print(f"  总样本: {sample_id}")
    for label in sorted(stats.keys()):
        name = LABEL_NAMES.get(label, str(label))
        print(f"    {name}({label}): {stats[label]} 张")
    print(f"  输出目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
