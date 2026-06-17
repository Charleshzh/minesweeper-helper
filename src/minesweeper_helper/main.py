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
from .vision.counter_reader import CounterReader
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
        counter_reader: CounterReader,
        total_mines: int = 99,
    ) -> None:
        super().__init__()
        self._launcher = launcher
        self._capture = capture
        self._detector = detector
        self._counter_reader = counter_reader
        self._total_mines = total_mines
        self._last_timer: int = 0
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

        # 1.5 每隔 3 秒将游戏窗口短暂置顶（mss 截图需要窗口可见）
        tick_no = getattr(self, '_tick_count', 0) + 1
        self._tick_count = tick_no
        if tick_no % 6 == 0:  # ~每 3 秒
            self._capture.activate_window()

        # 2. 截取画面
        img = self._capture.capture()
        if img is None:
            return

        # 2.5 读取计数器（左=剩余雷数=总雷数, 右=计时器）
        try:
            if self._counter_reader.locate_counters(img):
                remaining = self._counter_reader.read_remaining(img)
                timer = self._counter_reader.read_timer(img)
                if remaining is not None:
                    self._last_timer = timer or 0
                    # 同步更新总雷数（应对模式切换）
                    if remaining != self._total_mines:
                        self._total_mines = remaining
                        if self._board is not None:
                            self._board.total_mines = remaining
        except Exception:
            pass  # 计数器读取不应阻塞主循环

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

        # 6. 更新 TUI（含计时器）
        self.update_board(self._board, probabilities, self._last_timer)


def main() -> None:
    """主入口函数."""
    print("╔══════════════════════════════════════════════╗")
    print("║     扫雷辅助 - Minesweeper Helper v0.1.0    ║")
    print("║     纯视觉方案 · 概率分析                    ║")
    print("╚══════════════════════════════════════════════╝")
    print()

    # 1. 启动游戏（如已运行则跳过，避免重复启动）
    launcher = GameLauncher()
    pre_check = ScreenCapture()
    if pre_check.find_game_window():
        print("检测到已有的游戏窗口，跳过启动.")
    else:
        print("正在启动 Minesweeper Arbiter...")
        if not launcher.launch():
            print("警告: 无法启动游戏，将仅尝试捕获已有窗口.")

    # 等待游戏窗口稳定
    time.sleep(2.0)

    # 2. 初始化视觉模块
    capture = ScreenCapture()
    detector = BoardDetector()
    counter_reader = CounterReader()

    if not capture.find_game_window():
        print("错误: 找不到游戏窗口！请确保 Minesweeper Arbiter 正在运行.")
        print("按 Enter 键退出...")
        input()
        sys.exit(1)

    print(f"找到游戏窗口: {capture.window_rect}")

    # 3. 首次识别：截屏 → 读计数器 → 定位棋盘
    total_mines = 99
    counter_ok = False
    img = None
    for attempt in range(3):
        img = capture.capture()
        if img is None:
            time.sleep(0.5)
            continue
        # 3a. 左计数器(剩余雷数)即总雷数（开局时尚未标旗）
        counter_reader.locate_counters(img)
        remaining, timer = counter_reader.read(img)
        if remaining is not None:
            total_mines = remaining
            print(f"计数器: 剩余雷数={remaining}, 计时器={timer}s, 总雷数={total_mines}")
            counter_ok = True
            break
        print(f"  计数器第{attempt+1}次读取失败，重试...")
        time.sleep(0.3)

    if not counter_ok:
        # 诊断输出
        if img is not None:
            import numpy as np
            top = img[:80,:,:]
            red = int(((top[:,:,2].astype(np.int32)>140) & (top[:,:,1].astype(np.int32)<80) & (top[:,:,0].astype(np.int32)<80)).sum())
            print(f"计数器读取失败（已重试3次）")
            print(f"  诊断: 截图顶部80px红色像素={red} (预期>100)")
            print(f"  截图均值: R={img[:,:,2].mean():.0f} G={img[:,:,1].mean():.0f}")
        else:
            print("计数器读取失败（已重试3次），使用默认总雷数")

    # 3b. 检测棋盘尺寸
    if img is not None:
        cell_states, rows, cols, _, _ = detector.parse_board(img)
        if cell_states is not None:
            print(f"检测到棋盘: {cols}×{rows}")
        else:
            print("警告: 未能检测到棋盘网格")

    # 4. 启动 TUI
    print(f"启动 TUI 界面 (总雷数: {total_mines})...")
    app = IntegratedTUI(launcher, capture, detector, counter_reader, total_mines)

    try:
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        launcher.close()
        print("已退出.")


if __name__ == "__main__":
    main()
