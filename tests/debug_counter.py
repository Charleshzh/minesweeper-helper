"""深度调试计数器"""
import sys, cv2, numpy as np
sys.path.insert(0, "src")
from minesweeper_helper.vision.capture import ScreenCapture
from minesweeper_helper.vision.counter_reader import _detect_red, _split_blocks

c = ScreenCapture(); c.find_game_window()
img = c.capture()
top = img[:160, :, :]
rm = _detect_red(top)
cs = rm.sum(axis=0)

print("red pixels total:", rm.sum())
print("nonzero cols:", (cs > 0).sum())

blocks = _split_blocks(cs)
print("blocks after split:", blocks)
for s, e in blocks:
    tot = int(cs[s:e].sum())
    rows = np.where(rm[:, s:e].any(axis=1))[0]
    print(f"  ({s},{e}) w={e-s} total_red={tot} y={rows[0]}-{rows[-1]} h={len(rows)}")

# Also check the right side area specifically
print("\nRight side (x=440-560) col sums:")
for x in range(440, min(560, len(cs))):
    if cs[x] > 2:
        print(f"  x={x}: {cs[x]}")
