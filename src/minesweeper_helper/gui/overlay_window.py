"""OpenCV 弹窗：在 Arbiter 截图上叠加概率信息."""

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from ..solver.board import Board
from ..tui.renderer_cv import render_board_overlay, draw_legend


class OverlayWindow:
    """用 cv2.imshow 显示截图+概率叠加的独立窗口."""

    def __init__(self, window_name: str = "Minesweeper Helper", wait_ms: int = 1) -> None:
        self._window_name = window_name
        self._wait_ms = wait_ms
        self._window_created = False
        self._last_error: Optional[str] = None
        self._closed_by_user = False
        self._last_size: Optional[Tuple[int, int]] = None
    @property
    def has_error(self) -> bool:
        return self._last_error is not None

    @property
    def closed_by_user(self) -> bool:
        return self._closed_by_user

    def _render_frame(
        self,
        screenshot: np.ndarray,
        board: Board,
        probabilities: Dict[Tuple[int, int], float],
        grid_offset: Tuple[int, int],
        cell_size: int,
    ) -> np.ndarray:
        """渲染 BGR 帧, 直接返回 OpenCV 可用数组."""
        return render_board_overlay(
            screenshot,
            board,
            probabilities,
            grid_offset[0],
            grid_offset[1],
            cell_size,
        )

    def update(
        self,
        screenshot: np.ndarray,
        board: Board,
        probabilities: Dict[Tuple[int, int], float],
        grid_offset: Tuple[int, int],
        cell_size: int,
        *,
        title: str = "",
        show_legend: bool = True,
    ) -> int:
        """刷新窗口并处理一次键盘事件.

        返回 waitKey 的键码（-1 表示无按键）.
        """
        self._last_error = None
        try:
            frame = self._render_frame(
                screenshot, board, probabilities, grid_offset, cell_size
            )
            if show_legend and frame.size > 0:
                legend_h = draw_legend(frame, frame.shape[1] - 170, 10, cell_size)
                # 防止图例超出画面
                frame = frame[: max(frame.shape[0], legend_h + 20), :]
        except Exception as exc:  # pragma: no cover
            self._last_error = str(exc)
            return -1

        try:
            if not self._window_created:
                cv2.namedWindow(self._window_name, cv2.WINDOW_NORMAL)
                cv2.setWindowProperty(self._window_name, cv2.WND_PROP_TOPMOST, 1)
                self._window_created = True
            cv2.imshow(self._window_name, frame)
            if title:
                cv2.setWindowTitle(self._window_name, title)

            # 窗口大小只初始化一次,避免尺寸来回跳动
            if self._last_size is None and frame.size > 0:
                h, w = frame.shape[:2]
                cv2.resizeWindow(self._window_name, w, h)
                self._last_size = (w, h)

            # 检测用户是否点击了窗口关闭按钮
            if cv2.getWindowProperty(self._window_name, cv2.WND_PROP_VISIBLE) < 1:
                self._closed_by_user = True
                self.close()
                return -1
            return cv2.waitKey(self._wait_ms) & 0xFF
        except Exception as exc:  # pragma: no cover
            self._last_error = str(exc)
            return -1

    def close(self) -> None:
        """关闭窗口并释放资源."""
        if not self._window_created:
            return
        try:
            cv2.destroyWindow(self._window_name)
        except Exception:
            pass
        self._window_created = False
        self._last_size = None

    def reset_user_close(self) -> None:
        """重置用户手动关闭标记（供上层消费后调用）."""
        self._closed_by_user = False
