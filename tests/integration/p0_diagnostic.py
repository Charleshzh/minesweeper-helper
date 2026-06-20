"""综合诊断 - 验证分类器 + 排查计数器回退.

用法: python tests/p0_diagnostic.py

1. 监控盘面，检测新打开/标记的单元格
2. 对每个单元格跑 classify_cell，对比实际状态
3. 多次读取计数器检查稳定性
4. 模拟快速截图测试 PrintWindow 可靠性
"""

import sys, time
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

import cv2
import numpy as np

from minesweeper_helper.vision.capture import ScreenCapture
from minesweeper_helper.vision.detector import (
    BoardDetector, CellState,
    CELL_UNOPENED, CELL_FLAG, CELL_MINE, CELL_EXPLODED,
)
from minesweeper_helper.vision.counter_reader import CounterReader


def main():
    print("=" * 60)
    print("  P0 综合诊断")
    print("=" * 60)
    print("  (请事先在游戏中手动点开一些格子、插一些旗)")
    print("  Ctrl+C 运行分类器对比测试")
    print()

    cap = ScreenCapture()
    det = BoardDetector()
    cr = CounterReader()

    if not cap.find_game_window():
        print("错误: 找不到游戏窗口")
        sys.exit(1)

    print(f"窗口: {cap.window_rect}")
    print("等待棋盘稳定...")
    time.sleep(1)

    # ──────────────────────────────────────────────────────
    # 阶段 1: 计数器稳定性测试
    # ──────────────────────────────────────────────────────
    print("\n" + "=" * 40)
    print("阶段 1: 计数器稳定性 (连续 20 次)")
    succeed = 0
    values = set()
    for i in range(20):
        img = cap.capture()
        if img is None:
            print(f"  [{i:2d}] 截图失败!")
            time.sleep(0.1)
            continue
        cr.locate_counters(img)
        rem = cr.read_remaining(img)
        timer = cr.read_timer(img)
        if rem is not None:
            succeed += 1
            values.add(rem)
            print(f"  [{i:2d}] 剩余雷={rem}, 计时器={timer}")
        else:
            # 诊断为什么失败
            top = img[:80, :, :]
            r_ch = top[:, :, 2].astype(np.int32)
            red = ((r_ch > 140) & (top[:, :, 1].astype(np.int32) < 80) &
                   (top[:, :, 0].astype(np.int32) < 80)).sum()
            print(f"  [{i:2d}] 读取失败 (截图均值R={img[:,:,2].mean():.0f}, "
                  f"顶部红色像素={red})")
        time.sleep(0.05)

    print(f"\n  成功率: {succeed}/20 = {succeed/20:.0%}")
    print(f"  剩余雷数值: {values}")
    if succeed < 15:
        print("  ⚠ 稳定性差! 需要修复")

    # ──────────────────────────────────────────────────────
    # 阶段 2: 单元格分类器对比
    # ──────────────────────────────────────────────────────
    print("\n" + "=" * 40)
    print("阶段 2: 单元格分类器验证")
    print("  请先手动打开/标记一些格子, 然后按 Enter...")
    try:
        input()
    except (EOFError, KeyboardInterrupt):
        pass

    img = cap.capture()
    if img is None:
        print("截图失败, 退出")
        sys.exit(1)

    cells, rows, cols, gl, gt = det.parse_board(img)
    if cells is None:
        print("无法识别盘面, 退出")
        sys.exit(1)

    cs = det.cell_size
    print(f"盘面: {cols}x{rows}, cell_size={cs}px")

    # 对每个非未开格，运行 classify_cell 并对比
    inner = max(2, cs - 4)
    off = (cs - inner) // 2 if cs > 4 else 0

    total = 0
    correct = 0
    errors = []

    for r in range(rows):
        for c_ in range(cols):
            actual = cells[r][c_].value
            if actual == CELL_UNOPENED:
                continue

            x = gl + c_ * cs + off
            y = gt + r * cs + off
            if not (0 <= y + inner <= img.shape[0] and
                    0 <= x + inner <= img.shape[1]):
                continue

            cell_img = img[y:y + inner, x:x + inner]
            predicted = det.classify_cell(cell_img)
            total += 1

            if predicted == actual:
                correct += 1
            else:
                actual_name = _label_name(actual)
                pred_name = _label_name(predicted)
                errors.append(f"    ({r},{c_}) 实际={actual_name} 预测={pred_name}")

    acc = correct / max(total, 1)
    print(f"\n  总格数: {total}")
    print(f"  正确: {correct}")
    print(f"  错误: {total - correct}")
    print(f"  准确率: {acc:.0%}")

    if errors:
        print(f"\n  错误详情 ({len(errors)}):")
        for e in errors[:20]:
            print(e)
        if len(errors) > 20:
            print(f"    ... 还有 {len(errors)-20} 个")

    # ──────────────────────────────────────────────────────
    # 阶段 3: PrintWindow 可靠性
    # ──────────────────────────────────────────────────────
    print("\n" + "=" * 40)
    print("阶段 3: PrintWindow 可靠性 (100 次快速截图)")
    ok = 0
    sizes = set()
    for i in range(100):
        img = cap.capture()
        if img is not None:
            ok += 1
            sizes.add(img.shape[:2])
        time.sleep(0.01)
    print(f"  成功: {ok}/100")
    print(f"  尺寸分布: {sizes}")
    if ok < 95:
        print("  ⚠ PrintWindow 不稳定!")

    # ──────────────────────────────────────────────────────
    # 总结
    # ──────────────────────────────────────────────────────
    print("\n" + "=" * 40)
    print("总结")
    print(f"  计数器稳定性: {succeed}/20 ({succeed/20:.0%})")
    print(f"  分类器准确率: {acc:.0%} ({correct}/{total})")
    print(f"  PrintWindow 可靠性: {ok}/100")

    issues = []
    if succeed < 15:
        issues.append("计数器读取不稳定")
    if acc < 0.7:
        issues.append(f"分类器准确率过低 ({acc:.0%})")
    if ok < 95:
        issues.append("PrintWindow 截图不稳定")
    if (colors := _has_color_issues(cells, rows, cols)):
        issues.append(f"颜色检测问题: {colors}")

    if issues:
        print(f"  ⚠ 发现 {len(issues)} 个问题:")
        for iss in issues:
            print(f"    - {iss}")
    else:
        print("  ✅ 所有指标正常!")


def _label_name(v: int) -> str:
    names = {-5: "爆炸", -3: "旗帜", -2: "地雷", -1: "未开",
             0: "0", 1: "1", 2: "2", 3: "3", 4: "4",
             5: "5", 6: "6", 7: "7", 8: "8"}
    return names.get(v, str(v))


def _has_color_issues(cells, rows, cols) -> list[str]:
    """检测分类器可能混淆的颜色情况."""
    issues = []
    # 检查是否有红色数字(3,5)与红色旗帜(-3)同时存在
    has_flag = False
    has_red_num = False
    for r in range(rows):
        for c_ in range(cols):
            v = cells[r][c_].value
            if v == CELL_FLAG:
                has_flag = True
            if v in (3, 5):
                has_red_num = True
    if has_flag and has_red_num:
        issues.append("红色旗帜(#FF0000)与红色数字3/5同时存在，可能混淆")
    # 检查蓝色数字 1/4 区分
    blues = sum(1 for r in range(rows) for c_ in range(cols)
                if cells[r][c_].value in (1, 4))
    if blues > 0:
        issues.append(f"蓝色数字(1/4)存在({blues}个)，需验证区分度")
    return issues


if __name__ == "__main__":
    main()
