"""列出所有 Arbiter 相关窗口"""
import pygetwindow as gw
ws = gw.getWindowsWithTitle("")
for i, w in enumerate(ws):
    t = w.title.strip()
    if t and ("arbiter" in t.lower() or "Minesweeper" in t):
        print(f"  [{i}] title={t!r} hwnd={w._hWnd}")
        print(f"       rect=({w.left},{w.top}) {w.width}x{w.height}")
        print(f"       min={w.isMinimized} vis={w.visible}")
        print()
