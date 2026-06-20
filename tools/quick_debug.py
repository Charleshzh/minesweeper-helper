"""快速调试网格检测"""
import sys
from pathlib import Path
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root / "src"))
import cv2, numpy as np
from minesweeper_helper.vision.capture import ScreenCapture
from minesweeper_helper.vision.detector import BoardDetector

c = ScreenCapture()
c.find_game_window()
print("window:", c.window_rect)
img = c.capture()
print("img:", img.shape, "mean R={:.0f}".format(img[:, :, 2].mean()))

# 保存截图用于分析
cv2.imwrite(str(_project_root / "data" / "debug_grid.png"), img)
print("saved data/debug_grid.png")

d = BoardDetector()
ok = d.find_grid(img)
print("find_grid:", ok)
print("rows={} cols={} cs={}".format(d._rows, d._cols, d._cell_size))
print("left={} top={}".format(d._grid_left, d._grid_top))

# 手动分析面板
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
panel_mask = cv2.inRange(gray, np.array(135), np.array(220))
k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
panel_mask = cv2.morphologyEx(panel_mask, cv2.MORPH_CLOSE, k)
cnts, _ = cv2.findContours(panel_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print("contours found:", len(cnts))
for i, cnt in enumerate(sorted(cnts, key=cv2.contourArea, reverse=True)[:3]):
    x, y, cw, ch = cv2.boundingRect(cnt)
    print("  #{}: ({},{}) {}x{} area={}".format(i, x, y, cw, ch, cw * ch))
