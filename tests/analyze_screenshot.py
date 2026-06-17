"""截图分析脚本 - 调试视觉模块的网格检测."""

import sys, os
_project_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(_project_root, "src"))

import cv2
import numpy as np
from minesweeper_helper.vision.capture import ScreenCapture

capture = ScreenCapture()
found = capture.find_game_window()
if not found:
    print("未找到游戏窗口!")
    sys.exit(1)

print(f"窗口: {capture.window_rect}")

img = capture.capture()
if img is None:
    print("截图失败!")
    sys.exit(1)

h, w = img.shape[:2]
print(f"截图: {w}x{h}")

# 保存截图
cv2.imwrite(os.path.join(_project_root, "tests", "screenshot.png"), img)
print("已保存: tests/screenshot.png")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print(f"灰度: min={gray.min()} max={gray.max()} mean={gray.mean():.0f} std={gray.std():.0f}")

# Canny
edges = cv2.Canny(gray, 50, 150)
edge_pct = np.count_nonzero(edges) / edges.size * 100
print(f"Canny 边缘占比: {edge_pct:.2f}%")

# HoughLines
lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50,
                        minLineLength=30, maxLineGap=5)
if lines is None:
    print("HoughLinesP: 0 条线")
else:
    n = len(lines)
    h_lines = []
    v_lines = []
    for x1, y1, x2, y2 in lines[:, 0]:
        if abs(y2 - y1) < 3:
            h_lines.append((y1 + y2) // 2)
        elif abs(x2 - x1) < 3:
            v_lines.append((x1 + x2) // 2)
    print(f"HoughLinesP: {n} 条线, 水平={len(h_lines)}, 垂直={len(v_lines)}")

# 行/列投影分析
col_profile = np.mean(gray, axis=0)
row_profile = np.mean(gray, axis=1)

col_diff = np.abs(np.diff(col_profile))
row_diff = np.abs(np.diff(row_profile))

c_thresh = float(np.mean(col_diff) + np.std(col_diff))
r_thresh = float(np.mean(row_diff) + np.std(row_diff))

col_peaks = np.where(col_diff > c_thresh)[0]
row_peaks = np.where(row_diff > r_thresh)[0]

print(f"列方差阈值={c_thresh:.1f}, 峰值={len(col_peaks)}")
print(f"行方差阈值={r_thresh:.1f}, 峰值={len(row_peaks)}")

# 显示前 20 个列峰值
if len(col_peaks) > 0:
    print(f"列峰值(前20): {col_peaks[:20].tolist()}")
if len(row_peaks) > 0:
    print(f"行峰值(前20): {row_peaks[:20].tolist()}")

# 分析颜色分布
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
print(f"\nHSV: H均值={hsv[:,:,0].mean():.0f} S均值={hsv[:,:,1].mean():.0f} V均值={hsv[:,:,2].mean():.0f}")

# 尝试不同阈值
for low_t in [30, 50, 80, 100]:
    for high_t in [100, 150, 200]:
        e = cv2.Canny(gray, low_t, high_t)
        l = cv2.HoughLinesP(e, 1, np.pi/180, threshold=30, minLineLength=30, maxLineGap=5)
        n_l = len(l) if l is not None else 0
        if n_l > 0:
            print(f"  Canny({low_t},{high_t}) → {n_l} 条线")

# 分析图像中可能有网格的区域
# 网格通常在大片灰色背景中
# 找出最大的均匀灰色区域
gray_mask = cv2.inRange(gray, 120, 200)
gray_pct = np.count_nonzero(gray_mask) / gray_mask.size * 100
print(f"\n灰色区域(120-200)占比: {gray_pct:.1f}%")

# 尝试用轮廓找网格边框
_, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(f"OTSU 二值化轮廓数: {len(contours)}")
for i, cnt in enumerate(contours[:10]):
    x, y, cw, ch = cv2.boundingRect(cnt)
    area = cw * ch
    if area > 1000:
        print(f"  轮廓{i}: ({x},{y}) {cw}x{ch} area={area}")
