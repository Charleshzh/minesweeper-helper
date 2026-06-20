"""快速盘面检查"""
import sys
from pathlib import Path
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root / "src"))
from collections import Counter
from minesweeper_helper.vision.capture import ScreenCapture
from minesweeper_helper.vision.detector import BoardDetector

c = ScreenCapture()
ok = c.find_game_window()
print("window:", "OK" if ok else "NOT FOUND")
if not ok: exit()

img = c.capture()
if img is None: print("CAPTURE FAILED"); exit()

d = BoardDetector()
cells, rows, cols, _, _ = d.parse_board(img)
if cells is None: print("NO BOARD"); exit()

cnt = Counter(cs.value for row in cells for cs in row)
names = {-3:"旗",-2:"雷",-1:"未",0:"0",1:"1",2:"2",3:"3",4:"4",5:"5",6:"6",7:"7",8:"8"}
print(f"棋盘: {cols}x{rows}  ", "  ".join(f"{names[k]}:{v}" for k,v in sorted(cnt.items())))
