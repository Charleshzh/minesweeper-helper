"""屏幕捕获模块 - 使用 mss 截取屏幕画面，PrintWindow 后备."""

from typing import Optional
import ctypes
import time

import cv2
import numpy as np
from PIL import Image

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
    """屏幕捕获器 —— 优先使用 mss 截取屏幕,mss 失败或被遮挡时回退到 PrintWindow."""

    WINDOW_TITLES = [
        "Minesweeper Arbiter",
        "扫雷",
        "Minesweeper",
    ]

    def __init__(self) -> None:
        # 设置 DPI 感知,避免高 DPI 下窗口矩形与像素错位.
        # 进程级设置,越早越好;类初始化时设置仍可能生效.
        try:
            # Windows 10 1607+ : PER_MONITOR_AWARE_V2
            ctypes.windll.user32.SetProcessDpiAwarenessContext(-4)
        except Exception:
            try:
                # Windows 8.1+ : PerMonitorDpiAware
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                try:
                    # Windows Vista+ : System DPI Aware
                    ctypes.windll.user32.SetProcessDPIAware()
                except Exception:
                    pass

        self._hwnd: Optional[int] = None
        self._window_rect: Optional[dict] = None
        self._window_image: Optional[np.ndarray] = None

        self._sct = None
        if _mss_lib is not None:
            self._sct = _mss_lib.mss()

        # mss 连续失败计数, 超过阈值后下次优先 PrintWindow
        self._mss_fail_count = 0
        self._mss_fail_threshold = 3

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

    def refresh_window_rect(self) -> bool:
        """刷新已缓存窗口的矩形位置（窗口被拖动后更新坐标）."""
        if self._hwnd is None:
            return self.find_game_window()
        if win32gui is not None:
            try:
                left, top, right, bottom = win32gui.GetWindowRect(self._hwnd)
                self._window_rect = {
                    "left": max(0, left),
                    "top": max(0, top),
                    "width": max(1, right - left),
                    "height": max(1, bottom - top),
                }
                return True
            except Exception:
                pass
        return self.find_game_window()

    @property
    def window_rect(self) -> Optional[dict]:
        return self._window_rect

    @property
    def hwnd(self) -> Optional[int]:
        return self._hwnd

    # ── 截图（主入口）───────────────────────────────────────

    def capture(self, prefer_mss: bool = True) -> Optional[np.ndarray]:
        """截取游戏窗口完整画面（BGR 格式）。

        mss 屏幕截取优先(快, 依赖窗口可见), PrintWindow 作为被遮挡/最小化时
        的后备. 当 mss 连续失败超过阈值时会自动切换回 PrintWindow 优先.
        """
        if self._hwnd is None:
            if not self.find_game_window():
                if self._try_restore_minimized():
                    if not self.find_game_window():
                        return None
                else:
                    return None

        img = None
        use_mss_first = prefer_mss and self._mss_fail_count < self._mss_fail_threshold

        # mss 优先: 屏幕像素读取, 速度远快于 PrintWindow
        if use_mss_first and self._sct is not None and self._window_rect is not None:
            img = self._capture_mss()
            if img is not None and not self._is_blank_or_empty(img):
                self._mss_fail_count = 0
                self._window_image = img
                return img
            self._mss_fail_count += 1

        # PrintWindow 后备: 可截被遮挡/最小化窗口
        if win32gui is not None and win32ui is not None:
            img = self._capture_print_window()
            if img is not None:
                self._mss_fail_count = 0
                self._window_image = img
                return img

        # 若 PrintWindow 失效(部分黑屏), 尝试激活窗口后重试
        if self._try_make_visible():
            if win32gui is not None and win32ui is not None:
                img = self._capture_print_window()
                if img is not None:
                    self._mss_fail_count = 0
                    self._window_image = img
                    return img

        # 最后再次尝试 mss(窗口刚被激活后可能可见)
        if self._sct is not None and self._window_rect is not None:
            img = self._capture_mss()
            if img is not None:
                self._window_image = img
                return img

        return None

    def _try_make_visible(self) -> bool:
        """尝试恢复/激活窗口，使 PrintWindow 能拿到完整内容。"""
        if self._hwnd is None:
            return False
        try:
            import win32con
            # 恢复最小化
            if ctypes.windll.user32.IsIconic(self._hwnd):
                ctypes.windll.user32.ShowWindow(self._hwnd, win32con.SW_RESTORE)
                time.sleep(0.05)
            # 激活窗口(不强制抢焦点,但会把它带到前台)
            ctypes.windll.user32.SetForegroundWindow(self._hwnd)
            time.sleep(0.02)
            # 刷新窗口矩形
            self.find_game_window()
            return True
        except Exception:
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
            img_bgr = img[:, :, ::-1].copy()  # RGB → BGR
            if self._is_invalid_image(img_bgr):
                return None
            return img_bgr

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

    @staticmethod
    def _is_blank_or_empty(img: np.ndarray) -> bool:
        """轻量版图像有效性检查, 用于 mss 快速路径.

        只做空/过小/全黑/全白/过暗/过亮判断, 避免完整的灰度转换与统计.
        """
        if img is None or img.size == 0:
            return True
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        if np.all(img < 10) or np.all(img > 250):
            return True
        mean = float(img.mean())
        if mean < 20 or mean > 250:
            return True
        return False
    @staticmethod
    def _is_invalid_image(img: np.ndarray) -> bool:
        """检测 PrintWindow 返回的无效图像（全黑/全白/过暗/接近单色/部分黑屏）."""
        if img is None or img.size == 0:
            return True
        h, w = img.shape[:2]
        if h == 0 or w == 0:
            return True

        # 统一转 uint8, 避免传入 int16/float 等导致 cvtColor 失败
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # 全黑或全白
        if np.all(img < 10) or np.all(img > 250):
            return True

        # 整体过暗/过亮
        mean_val = float(gray.mean())
        if mean_val < 30 or mean_val > 245:
            return True

        # 有效 Arbiter 截图应有相当比例的浅灰背景
        bright_ratio = np.count_nonzero(gray > 100) / (h * w)
        if bright_ratio < 0.05:
            return True

        # 极暗像素占比过高
        dark_ratio = np.count_nonzero(gray < 20) / (h * w)
        if dark_ratio > 0.70:
            return True

        # 标准差极低（接近单色）
        if gray.std() < 1.5:
            return True

        # 部分黑屏：右侧/底部大面积黑色
        right_cols = int(w * 0.25)
        bottom_rows = int(h * 0.25)
        if right_cols > 0:
            right_dark = np.count_nonzero(gray[:, -right_cols:] < 20) / max(1, h * right_cols)
            if right_dark > 0.85:
                return True
        if bottom_rows > 0:
            bottom_dark = np.count_nonzero(gray[-bottom_rows:, :] < 20) / max(1, bottom_rows * w)
            if bottom_dark > 0.85:
                return True

        return False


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
