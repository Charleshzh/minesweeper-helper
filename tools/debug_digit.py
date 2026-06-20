"""深度调试单个数字的 _recognize"""
import sys
from pathlib import Path
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root / "src"))
import cv2, numpy as np
from minesweeper_helper.vision.capture import ScreenCapture
from minesweeper_helper.vision.counter_reader import (
    _detect_red, _split_blocks, _recognize, _SEG_ROIS
)

c = ScreenCapture(); c.find_game_window()
img = c.capture()
x, y, w, h = 20, 18, 94, 142  # 左计数器区域

roi = img[y:y+h, x:x+w]
red = _detect_red(roi)

# 纵向裁剪
rs = red.sum(axis=1)
nz = np.where(rs > 0)[0]
roi = roi[nz[0]:nz[-1]+1]
print("cropped ROI:", roi.shape)

red = _detect_red(roi)
cs = red.sum(axis=0)
blocks = _split_blocks(cs)
print("blocks:", blocks)

for i, (s, e) in enumerate(blocks):
    digit = roi[:, s:e]
    dh, dw = digit.shape[:2]
    print(f"\ndigit {i}: shape={dh}x{dw}")
    
    # 手动检查每个段
    for seg_i, (rx1, ry1, rx2, ry2) in enumerate(_SEG_ROIS):
        x1 = max(0, int(rx1 * dw))
        y1 = max(0, int(ry1 * dh))
        x2 = min(dw, int(rx2 * dw))
        y2 = min(dh, int(ry2 * dh))
        if x2 <= x1 or y2 <= y1:
            print(f"  seg{seg_i}: EMPTY")
            continue
        seg_red = red[y1:y2, x1:x2]
        ratio = np.count_nonzero(seg_red) / seg_red.size
        mark = "ON" if ratio > 0.18 else "off"
        print(f"  seg{seg_i}: ({x1},{y1})-({x2},{y2}) red={np.count_nonzero(seg_red)}/{seg_red.size} r={ratio:.2f} {mark}")
    
    result = _recognize(digit)
    print(f"  → _recognize: {result}")
    
    # 保存数字图像
    cv2.imwrite(str(_project_root / "data" / f"digit_{i}.png"), digit)
    print(f"  saved data/digit_{i}.png")
