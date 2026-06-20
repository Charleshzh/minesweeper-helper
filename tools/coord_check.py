"""对比 pygetwindow 和 win32gui 坐标 + 测试 mss 截图"""
import sys
from pathlib import Path
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root / "src"))
import time
import pygetwindow as gw
import win32gui
import numpy as np

# Find game window
ws = [w for w in gw.getWindowsWithTitle("") if "Arbiter" in w.title]
for w in ws:
    hwnd = w._hWnd
    pg = (w.left, w.top, w.width, w.height)
    wr = win32gui.GetWindowRect(hwnd)
    win_size = (wr[2]-wr[0], wr[3]-wr[1])
    print(f"title={w.title.strip()!r}")
    print(f"  pygetwindow: ({w.left},{w.top}) {w.width}x{w.height}")
    print(f"  GetWindowRect: ({wr[0]},{wr[1]}) {win_size[0]}x{win_size[1]}")
    print(f"  minimized={w.isMinimized}")
    print()

# Use win32gui coords for mss
if ws:
    w = ws[0]
    hwnd = w._hWnd
    wr = win32gui.GetWindowRect(hwnd)
    rect = {"left": wr[0], "top": wr[1],
            "width": wr[2]-wr[0], "height": wr[3]-wr[1]}
    print(f"Using GetWindowRect: {rect}")

    import mss as mss_lib
    sct = mss_lib.mss()
    grabbed = sct.grab(rect)
    arr = np.array(grabbed)
    print(f"mss capture: {arr.shape[1]}x{arr.shape[0]} R={arr[:,:,2].mean():.0f}")

    # Also try pygetwindow coords
    rect2 = {"left": w.left, "top": w.top,
             "width": w.width, "height": w.height}
    grabbed2 = sct.grab(rect2)
    arr2 = np.array(grabbed2)
    print(f"mss(pg): {arr2.shape[1]}x{arr2.shape[0]} R={arr2[:,:,2].mean():.0f}")
