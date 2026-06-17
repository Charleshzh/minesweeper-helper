"""详细调试 find_grid 各阶段"""

import sys, os
_project_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(_project_root, "src"))

import cv2
import numpy as np
from minesweeper_helper.vision.capture import ScreenCapture
from collections import Counter

capture = ScreenCapture()
capture.find_game_window()
img = capture.capture()
if img is None:
    print("截图失败!")
    sys.exit(1)

h, w = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print(f"截图: {w}x{h}")
print(f"灰度: min={gray.min()} max={gray.max()} mean={gray.mean():.0f}")

# ── 阶段 1: OTSU 轮廓 ──
_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(f"\n=== 阶段1: OTSU 轮廓 ({len(contours)} 个) ===")
for i, cnt in enumerate(sorted(contours, key=cv2.contourArea, reverse=True)[:5]):
    x, y, cw, ch = cv2.boundingRect(cnt)
    area = cw * ch
    print(f"  轮廓{i}: ({x},{y}) {cw}x{ch} area={area}")

# 最大轮廓
if contours:
    largest = max(contours, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(largest)
    print(f"\n  最大轮廓: ({bx},{by}) {bw}x{bh}")

    if bw < 100 or bh < 100:
        print("  ❌ 太小，跳过")
    else:
        # ── 阶段 2: ROI 内线检测 ──
        roi = gray[by:by + bh, bx:bx + bw]
        roi_blur = cv2.GaussianBlur(roi, (3, 3), 0)
        edges = cv2.Canny(roi_blur, 50, 150)
        print(f"\n=== 阶段2: ROI 线检测 ===")
        print(f"  ROI: {roi.shape[1]}x{roi.shape[0]}")
        print(f"  边缘占比: {np.count_nonzero(edges)/edges.size*100:.1f}%")

        min_len = max(30, roi.shape[1] // 6)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50,
                                minLineLength=min_len, maxLineGap=5)

        if lines is None:
            print("  ❌ HoughLinesP: 0 条线")
        else:
            h_ys = []
            v_xs = []
            for x1, y1, x2, y2 in lines[:, 0]:
                if abs(y2 - y1) < 3:
                    h_ys.append((y1 + y2) // 2)
                elif abs(x2 - x1) < 3:
                    v_xs.append((x1 + x2) // 2)
            print(f"  HoughLinesP: {len(lines)} 条, 水平={len(h_ys)}, 垂直={len(v_xs)}")

            if len(h_ys) >= 3 and len(v_xs) >= 3:
                h_ys = sorted(set(h_ys))
                v_xs = sorted(set(v_xs))

                # ── 阶段 3: 间距聚类 ──
                print(f"\n=== 阶段3: 间距聚类 ===")
                print(f"  水平线: {len(h_ys)} 条")
                print(f"  垂直视线: {len(v_xs)} 条")

                h_gaps = [h_ys[i + 1] - h_ys[i] for i in range(len(h_ys) - 1)]
                v_gaps = [v_xs[i + 1] - v_xs[i] for i in range(len(v_xs) - 1)]

                h_counter = Counter(round(g) for g in h_gaps)
                v_counter = Counter(round(g) for g in v_gaps)

                print(f"  水平间距分布: {h_counter.most_common(5)}")
                print(f"  垂直间距分布: {v_counter.most_common(5)}")

                if h_counter and v_counter:
                    h_cell = h_counter.most_common(1)[0][0]
                    v_cell = v_counter.most_common(1)[0][0]
                    print(f"  水平单元格大小: {h_cell}px")
                    print(f"  垂直单元格大小: {v_cell}px")

                    if h_cell >= 8 and v_cell >= 8:
                        cell_size = int(round((h_cell + v_cell) / 2))
                        print(f"  综合单元格大小: {cell_size}px")

                        # ── 阶段 4: 过滤网格线 ──
                        def filter_grid_lines(positions, step):
                            best_lines = []
                            for base in positions[:min(5, len(positions))]:
                                lines_found = []
                                expected = set(
                                    base + i * step for i in range(-50, 50)
                                    if 0 <= base + i * step <= positions[-1]
                                )
                                for p in positions:
                                    if any(abs(p - e) <= 3 for e in expected):
                                        lines_found.append(p)
                                if len(lines_found) > len(best_lines):
                                    best_lines = lines_found
                            return sorted(best_lines)

                        grid_h = filter_grid_lines(h_ys, h_cell)
                        grid_v = filter_grid_lines(v_xs, v_cell)
                        print(f"\n=== 阶段4: 过滤结果 ===")
                        print(f"  网格水平线: {len(grid_h)} 条")
                        print(f"  网格垂直线: {len(grid_v)} 条")

                        if len(grid_h) >= 3 and len(grid_v) >= 3:
                            rows = len(grid_h) - 1
                            cols = len(grid_v) - 1
                            print(f"  棋盘: {cols}x{rows}")
                            if 0 < rows <= 50 and 0 < cols <= 50:
                                print(f"  ✅ 网格检测成功!")
                            else:
                                print(f"  ❌ 尺寸不合理: rows={rows}, cols={cols}")
                        else:
                            print(f"  ❌ 线数不足: 需要 >=3")
                            # 用未过滤的试试
                            rows_u = len(h_ys) - 1
                            cols_u = len(v_xs) - 1
                            print(f"  未过滤尺寸: {cols_u}x{rows_u}")
                            if 0 < rows_u <= 50 and 0 < cols_u <= 50:
                                print(f"  ✅ 未过滤尺寸合理")
                    else:
                        print(f"  ❌ 单元格太小: h={h_cell}, v={v_cell}")
            else:
                print(f"  ❌ 线数不足: H={len(h_ys)}, V={len(v_xs)}")

print()
print("=" * 50)
print("调试完成")
