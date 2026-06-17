"""屏幕捕获模块 - 使用 PrintWindow API 截取窗口画面（含遮挡场景）."""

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

        跳过最小化窗口（PrintWindow 对最小化窗口可能返回黑屏）。
        """
        import pygetwindow as _gw
        windows = _gw.getWindowsWithTitle("")
        for win in windows:
            title = win.title
            for kw in self.WINDOW_TITLES:
                if kw.lower() in title.lower():
                    left, top = win.left, win.top
                    w, h = win.width, win.height
                    if w <= 0 or h <= 0:
                        continue
                    # 跳过最小化窗口
                    if win.isMinimized:
                        continue
                    self._hwnd = win._hWnd
                    self._window_rect = {
                        "left": max(0, left),
                        "top": max(0, top),
                        "width": w,
                        "height": h,
                    }
                    return True
        return False

    @property
    def window_rect(self) -> Optional[dict]:
        return self._window_rect

    # ── 截图（主入口）───────────────────────────────────────

    def capture(self) -> Optional[np.ndarray]:
        """截取游戏窗口完整画面（BGR 格式 numpy 数组）。

        优先 PrintWindow（抗遮挡），失败回退 mss。
        窗口最小化时，先尝试恢复再截取。
        """
        if self._hwnd is None:
            if not self.find_game_window():
                # 窗口可能最小化了，尝试恢复
                if self._try_restore_minimized():
                    # 恢复后重新获取窗口信息
                    if not self.find_game_window():
                        return None
                else:
                    return None

        img = None

        if win32gui is not None and win32ui is not None:
            img = self._capture_print_window()

        if img is None and self._sct is not None and self._window_rect is not None:
            img = self._capture_mss()

        if img is not None:
            self._window_image = img
        return img

    def _try_restore_minimized(self) -> bool:
        """尝试恢复最小化的游戏窗口."""
        if win32gui is None:
            return False
        try:
            # 查找所有窗口（包括最小化的）
            windows = gw.getWindowsWithTitle("")
            for win in windows:
                for kw in self.WINDOW_TITLES:
                    if kw.lower() in win.title.lower():
                        if win.isMinimized:
                            win.restore()
                            time.sleep(0.3)
                            # 更新窗口矩形
                            self._hwnd = win._hWnd
                            self._window_rect = {
                                "left": max(0, win.left),
                                "top": max(0, win.top),
                                "width": win.width,
                                "height": win.height,
                            }
                            return True
        except Exception:
            pass
        return False

    def _capture_print_window(self) -> Optional[np.ndarray]:
        """通过 PrintWindow API 截取窗口."""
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
        """将游戏窗口置于前台."""
        if self._hwnd is not None:
            try:
                win = gw.Window(self._hwnd)
                win.activate()
                time.sleep(0.1)
            except Exception:
                pass
