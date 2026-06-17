"""游戏操作模块 - 使用 Win32 SendInput API 模拟点击."""

import ctypes
import time

try:
    import win32gui, win32api, win32con
    HAS = True
except ImportError:
    HAS = False

_ = (win32gui, win32api, win32con)  # suppress unused warning

MOUSEEVENTF_MOVE       = 0x0001
MOUSEEVENTF_LEFTDOWN   = 0x0002
MOUSEEVENTF_LEFTUP     = 0x0004
MOUSEEVENTF_RIGHTDOWN  = 0x0008
MOUSEEVENTF_RIGHTUP    = 0x0010
MOUSEEVENTF_ABSOLUTE   = 0x8000


class GamePlayer:
    def __init__(self, hwnd: int, rect: dict) -> None:
        self.hwnd = hwnd
        self._rect = rect

    def ensure_visible(self) -> bool:
        if not HAS: return False
        try:
            if win32gui.IsIconic(self.hwnd):
                win32gui.ShowWindow(self.hwnd, win32con.SW_RESTORE)
                time.sleep(0.4)
            return True
        except Exception:
            return False

    def click_cell(self, r: int, c: int, gl: int, gt: int,
                   cs: int, right: bool = False) -> bool:
        if not HAS: return False
        if not self.ensure_visible(): return False
        # Client coordinates
        cpt = win32gui.ClientToScreen(self.hwnd, (0, 0))
        border_t = cpt[1] - win32gui.GetWindowRect(self.hwnd)[1]
        cx = gl + c * cs + cs // 2
        cy = gt + r * cs + cs // 2 - border_t
        return _sendinput(cpt[0] + cx, cpt[1] + cy, right)

    def click_smiley(self) -> bool:
        if not HAS: return False
        if not self.ensure_visible(): return False
        cpt = win32gui.ClientToScreen(self.hwnd, (0, 0))
        cr = win32gui.GetClientRect(self.hwnd)
        return _sendinput(cpt[0] + cr[2] // 2, cpt[1] + 30)


def _sendinput(x: int, y: int, right: bool = False) -> bool:
    try:
        sw = win32api.GetSystemMetrics(0)
        sh = win32api.GetSystemMetrics(1)
        nx = int(x * 65535 / max(sw, 1))
        ny = int(y * 65535 / max(sh, 1))

        class MI(ctypes.Structure):
            _fields_ = [
                ("dx", ctypes.c_long), ("dy", ctypes.c_long),
                ("md", ctypes.c_ulong), ("fl", ctypes.c_ulong),
                ("t", ctypes.c_ulong), ("ex", ctypes.c_void_p),
            ]
        class IN(ctypes.Structure):
            _fields_ = [("tp", ctypes.c_ulong), ("mi", MI)]

        f = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE
        d = MOUSEEVENTF_RIGHTDOWN if right else MOUSEEVENTF_LEFTDOWN
        u = MOUSEEVENTF_RIGHTUP if right else MOUSEEVENTF_LEFTUP

        arr = (IN * 3)(
            IN(0, MI(nx, ny, 0, f, 0, None)),
            IN(0, MI(0, 0, 0, d, 0, None)),
            IN(0, MI(0, 0, 0, u, 0, None)),
        )
        ctypes.windll.user32.SendInput(3, ctypes.byref(arr), ctypes.sizeof(IN))
        time.sleep(0.15)
        return True
    except Exception:
        return False
