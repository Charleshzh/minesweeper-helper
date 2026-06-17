"""屏幕捕获模块 - 使用 mss 截取屏幕画面，PrintWindow 后备."""

from typing import Optional
import ctypes
import time
import numpy as np
from PIL import Image
import pygetwindow as gw

# ── Windows GDI 绑定 ────────────────────────────────────────
try:
    import win32gui
    import win32ui
except ImportError:
    win32gui = None  # type: ignore[assignment]
    win32ui = None   # type: ignore[assignment]

# PrintWindow 标志
PW_CLIENTONLY = 1
PW_RENDERFULLCONTENT = 2

# mss 后备
try:
    import mss as _mss_lib
except ImportError:
    _mss_lib = None  # type: ignore[assignment]


class ScreenCapture:
    """屏幕捕获器 —— 使用 PrintWindow 截取窗口内容。

    PrintWindow 可直接从窗口的绘制表面读取像素，
    无论窗口是否被其他窗口遮挡或处于最小化状态。
    如果 PrintWindow 不可用或失败，自动回退到 mss 屏幕截取。
    """

    WINDOW_TITLES = [
        "Minesweeper Arbiter",
        "扫雷",
        "Minesweeper",
    ]

    def __init__(self) -> None:
        self._hwnd: Optional[int] = None
        self._window_rect: Optional[dict] = None
        self._window_image: Optional[np.ndarray] = None

        self._sct = None
        if _mss_lib is not None:
            self._sct = _mss_lib.mss()

    # ── 窗口查找 ─────────────────────────────────────────────

    def find_game_window(self) -> bool:
        """查找扫雷 Arbiter 游戏窗口，返回是否找到.

        Arbiter 会打开多个同名窗口（统计窗+游戏窗+幽灵窗）。
        取面积最大且尺寸合理的那个作为游戏主窗口。
        跳过最小化窗口、0×0 幽灵窗口。
        """
        import pygetwindow as _gw
        windows = _gw.getWindowsWithTitle("")
        candidates: list[tuple[int, int, dict]] = []  # [(area, hwnd, rect)]

        for win in windows:
            title = win.title.strip()
            w, h = win.width, win.height
            if w <= 50 or h <= 50 or win.isMinimized:
                continue
            if w > 1200 or h > 1200:
                continue

            for kw in self.WINDOW_TITLES:
                if kw.lower() == title.lower():
                    area = w * h
                    candidates.append((area, win._hWnd, {
                        "left": max(0, win.left),
                        "top": max(0, win.top),
                        "width": w,
                        "height": h,
                    }))
                    break

        if not candidates:
            return False

        # 面积最大 = 游戏主窗口
        candidates.sort(key=lambda x: x[0], reverse=True)
        _area, self._hwnd, self._window_rect = candidates[0]
        return True

    @property
    def window_rect(self) -> Optional[dict]:
        return self._window_rect

    @property
    def hwnd(self) -> Optional[int]:
        return self._hwnd

    # ── 截图（主入口）───────────────────────────────────────

    def capture(self) -> Optional[np.ndarray]:
        """截取游戏窗口完整画面（BGR 格式）。

        mss 主力（从屏幕像素读取），PrintWindow 后备。
        """
        if self._hwnd is None:
            if not self.find_game_window():
                if self._try_restore_minimized():
                    if not self.find_game_window():
                        return None
                else:
                    return None

        img = None

        if self._sct is not None and self._window_rect is not None:
            img = self._capture_mss()

        if img is None and win32gui is not None and win32ui is not None:
            img = self._capture_print_window()

        if img is not None:
            self._window_image = img
        return img

    def _try_restore_minimized(self) -> bool:
        """恢复所有最小化的 Arbiter 窗口，然后重新查找最大窗口."""
        try:
            windows = gw.getWindowsWithTitle("")
            restored = False
            for win in windows:
                for kw in self.WINDOW_TITLES:
                    if kw.lower() == win.title.strip().lower():
                        if win.isMinimized:
                            win.restore()
                            restored = True
            if restored:
                time.sleep(0.4)
                return self.find_game_window()
        except Exception:
            pass
        return False

    def _capture_print_window(self) -> Optional[np.ndarray]:
        """通过 PrintWindow API 截取窗口（线程安全）."""
        if win32gui is None or win32ui is None:
            return None
        hwnd = self._hwnd
        rect = self._window_rect
        if hwnd is None or rect is None:
            return None

        w = rect["width"]
        h = rect["height"]
        if w <= 0 or h <= 0:
            return None

        hwnd_dc = None
        mfc_dc = None
        save_dc = None
        bitmap = None

        try:
            hwnd_dc = win32gui.GetWindowDC(hwnd)
            mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()

            bitmap = win32ui.CreateBitmap()
            bitmap.CreateCompatibleBitmap(mfc_dc, w, h)
            save_dc.SelectObject(bitmap)

            result = ctypes.windll.user32.PrintWindow(
                hwnd,
                save_dc.GetSafeHdc(),
                PW_RENDERFULLCONTENT,
            )

            if not result:
                return None

            bmpinfo = bitmap.GetInfo()
            bmpstr = bitmap.GetBitmapBits(True)

            pil_img = Image.frombuffer(
                "RGB",
                (bmpinfo["bmWidth"], bmpinfo["bmHeight"]),
                bmpstr,
                "raw",
                "BGRX",
                0,
                1,
            )
            img = np.array(pil_img)
            return img[:, :, ::-1].copy()  # RGB → BGR

        except Exception:
            return None
        finally:
            if bitmap is not None:
                try:
                    win32gui.DeleteObject(bitmap.GetHandle())
                except Exception:
                    pass
            if save_dc is not None:
                try:
                    save_dc.DeleteDC()
                except Exception:
                    pass
            if mfc_dc is not None:
                try:
                    mfc_dc.DeleteDC()
                except Exception:
                    pass
            if hwnd_dc is not None:
                try:
                    win32gui.ReleaseDC(hwnd, hwnd_dc)
                except Exception:
                    pass

    def _capture_mss(self) -> Optional[np.ndarray]:
        """mss 屏幕截取（后备）."""
        rect = self._window_rect
        if rect is None:
            return None
        try:
            sct_img = self._sct.grab(rect)  # type: ignore[arg-type]
            img = np.array(sct_img, dtype=np.uint8)
            return img[:, :, :3]
        except Exception:
            return None

    # ── 区域截取 ─────────────────────────────────────────────

    def capture_region(
        self, left: int, top: int, width: int, height: int
    ) -> Optional[np.ndarray]:
        """从缓存截图中截取窗口内子区域（窗口相对坐标）."""
        img = self._window_image
        if img is None:
            img = self.capture()
        if img is None:
            return None

        ih, iw = img.shape[:2]
        x1 = max(0, left)
        y1 = max(0, top)
        x2 = min(iw, left + width)
        y2 = min(ih, top + height)
        if x2 <= x1 or y2 <= y1:
            return None
        return img[y1:y2, x1:x2].copy()

    # ── 窗口激活 ─────────────────────────────────────────────

    def activate_window(self) -> None:
        """将游戏窗口置于前台（强制 SetForegroundWindow）."""
        if win32gui is not None and self._hwnd is not None:
            try:
                if win32gui.IsIconic(self._hwnd):
                    win32gui.ShowWindow(self._hwnd, 9)  # SW_RESTORE
                win32gui.SetForegroundWindow(self._hwnd)
                time.sleep(0.15)
            except Exception:
                pass
