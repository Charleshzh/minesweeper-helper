"""主入口 - 集成视觉捕获、求解器与 TUI 显示."""

import asyncio
import sys
import time
from typing import Dict, Optional, Tuple

import numpy as np

from .game.launcher import GameLauncher
from .vision.capture import ScreenCapture
from .vision.detector import BoardDetector  # noqa: F401 - 类型标注用
from .vision.detector import CellState
from .solver.board import Board
from .solver.solver import Solver
from .tui.app import MinesweeperTUI, StatusBar, MinesweeperGrid
from textual.widgets import Label


class IntegratedTUI(MinesweeperTUI):
    """集成版 TUI - 包含刷新逻辑."""

    def __init__(
        self,
        launcher: GameLauncher,
        capture: ScreenCapture,
        detector,
        total_mines: int = 99,
    ) -> None:
        super().__init__()
        self._launcher = launcher
        self._capture = capture
        self._detector = detector
        self._total_mines = total_mines
        self._board: Optional[Board] = None
        self._solver: Optional[Solver] = None
        self._running = False

    def on_mount(self) -> None:
        """启动时开始主循环."""
        self._running = True
        self.set_interval(0.8, self._tick)

    async def _tick(self) -> None:
        """主循环刻 - 捕获、分析、更新."""
        if not self._running:
            return

        # 1. 确保游戏窗口存在
        if not self._capture.window_rect:
            if not self._capture.find_game_window():
                status = self.query_one("#status-bar", StatusBar)
                status.status_text = "等待游戏窗口..."
                return

        # 2. 截取画面
        img = self._capture.capture()
        if img is None:
            return

        # 3. 解析盘面
        try:
            cell_states, rows, cols, gl, gt = self._detector.parse_board(img)
        except Exception:
            return

        if cell_states is None or rows == 0 or cols == 0:
            status = self.query_one("#status-bar", StatusBar)
            status.status_text = "无法识别盘面..."
            return

        # 4. 初始化/更新棋盘
        if self._board is None or self._board.rows != rows or self._board.cols != cols:
            self._board = Board(rows, cols, self._total_mines)
            self._solver = Solver(self._board)

        # 转换 CellState 列表为整数矩阵
        int_states = [[int(cs.value) for cs in row] for row in cell_states]
        self._board.update_from_vision(int_states)

        # 5. 求解概率
        try:
            probabilities = self._solver.calculate_probabilities()
        except Exception:
            probabilities = {}

        # 6. 更新 TUI
        self.update_board(self._board, probabilities)


def main() -> None:
    """主入口函数."""
    print("╔══════════════════════════════════════════════╗")
    print("║     扫雷辅助 - Minesweeper Helper v0.1.0    ║")
    print("║     纯视觉方案 · 概率分析                    ║")
    print("╚══════════════════════════════════════════════╝")
    print()

    # 1. 启动游戏
    launcher = GameLauncher()
    print("正在启动 Minesweeper Arbiter...")
    if not launcher.launch():
        print("警告: 无法启动游戏，将仅尝试捕获已有窗口.")

    # 等待游戏窗口稳定
    time.sleep(2.0)

    # 2. 初始化视觉模块
    capture = ScreenCapture()
    detector = BoardDetector()

    if not capture.find_game_window():
        print("错误: 找不到游戏窗口！请确保 Minesweeper Arbiter 正在运行.")
        print("按 Enter 键退出...")
        input()
        sys.exit(1)

    print(f"找到游戏窗口: {capture.window_rect}")

    # 3. 尝试首次识别来确定棋盘大小
    img = capture.capture()
    total_mines = 99  # 默认专家模式
    if img is not None:
        cell_states, rows, cols, _, _ = detector.parse_board(img)
        if cell_states is not None:
            print(f"检测到棋盘: {cols}×{rows}")
            # 根据常见配置推算雷数
            if rows == 8 and cols == 8:
                total_mines = 10
            elif rows == 16 and cols == 16:
                total_mines = 40
            elif rows == 16 and cols == 30:
                total_mines = 99
            else:
                # 自定义模式，估算 20% 雷密度
                total_mines = int(rows * cols * 0.20625)

    # 4. 启动 TUI
    print(f"启动 TUI 界面 (总雷数: {total_mines})...")
    app = IntegratedTUI(launcher, capture, detector, total_mines)

    try:
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        launcher.close()
        print("已退出.")


if __name__ == "__main__":
    main()
