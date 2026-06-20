"""全面截屏诊断"""
import sys, time, cv2, numpy as np
sys.path.insert(0, "src")
import pygetwindow as gw
import win32gui, win32con
from minesweeper_helper.vision.capture import ScreenCapture

c = ScreenCapture()

# List all windows
print("=== All Arbiter windows ===")
for w in gw.getWindowsWithTitle(""):
    t = w.title.strip()
    if "Arbiter" in t:
        print(f"  {t!r} ({w.left},{w.top}) {w.width}x{w.height} min={w.isMinimized}")

# Find game window
ok = c.find_game_window()
print(f"\nfind_game_window: {ok}")
print(f"hwnd={c.hwnd} rect={c.window_rect}")

# Activate window
if c.hwnd:
    win32gui.ShowWindow(c.hwnd, win32con.SW_RESTORE)
    time.sleep(0.3)
    win32gui.SetForegroundWindow(c.hwnd)
    time.sleep(0.5)

# Refresh window rect after activation
c.find_game_window()
print(f"after activation: rect={c.window_rect}")

# Capture
img = c.capture()
if img is not None:
    print(f"capture: {img.shape[1]}x{img.shape[0]} R={img[:,:,2].mean():.0f}")
    bright = (img > 150).sum() / img.size * 100
    print(f"bright>150: {bright:.1f}%")
    cv2.imwrite(str(_project_root / "data" / "cap_diag.png"), img)
    print("saved data/cap_diag.png")

# Direct mss test
import mss as mss_lib
sct = mss_lib.mss()
if c.window_rect:
    grabbed = sct.grab(c.window_rect)
    arr = np.array(grabbed)
    print(f"\ndirect mss: {arr.shape[1]}x{arr.shape[0]} R={arr[:,:,2].mean():.0f}")
