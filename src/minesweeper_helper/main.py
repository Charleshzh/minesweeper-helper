"""主入口 - 集成视觉捕获、求解器与 OpenCV GUI 显示."""

import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .game.launcher import GameLauncher
from .gui.overlay_window import OverlayWindow
from .solver.board import Board
from .solver.solver import Solver
from .vision.capture import ScreenCapture
from .vision.counter_reader import CounterReader
from .vision.detector import CELL_FLAG, BoardDetector, CellState


def _infer_total_mines(rows: int, cols: int) -> int:
    """根据标准扫雷尺寸推断默认总雷数."""
    if rows == 30 or cols == 30:
        return 99
    if rows == 16 and cols == 16:
        return 40
    if rows <= 9 and cols <= 9:
        return 10
    return max(1, int(rows * cols * 0.2))


def _count_state(cell_states, value: int) -> int:
    return sum(1 for row in cell_states for c in row if c.value == value)


class MinesweeperHelper:
    """纯 GUI 版扫雷辅助：截屏、识别、求解、OpenCV 显示."""

    def __init__(
        self,
        launcher: GameLauncher,
        capture: ScreenCapture,
        detector: BoardDetector,
        counter_reader: CounterReader,
        total_mines: int,
    ) -> None:
        self._launcher = launcher
        self._capture = capture
        self._detector = detector
        self._counter_reader = counter_reader
        self._total_mines = total_mines
        self._last_timer: int = 0
        self._board: Optional[Board] = None
        self._solver: Optional[Solver] = None
        self._running = False
        self._overlay_window = OverlayWindow()
        self._gui_enabled = True
        self._screenshot: Optional[np.ndarray] = None
        self._grid_offset = (0, 0)
        self._fail_count = 0
        self._tick_skip = 0
        self._last_status = ""

    def _build_title(
        self,
        probabilities: dict,
        truncated: bool,
        counter_text: str = "",
    ) -> str:
        """构建 GUI 窗口标题，集中显示状态信息."""
        if self._board is None:
            return "Minesweeper Helper - 等待棋盘..."

        board = self._board
        total = board.total_mines
        flagged = sum(
            1 for r in range(board.rows) for c in range(board.cols)
            if board.grid[r][c].is_flagged
        )
        remaining = total - flagged
        safe = sum(1 for p in probabilities.values() if p == 0.0)
        mine = sum(1 for p in probabilities.values() if p == 1.0)
        parts = [
            "Minesweeper Helper",
            f"{board.rows}x{board.cols} | 雷 {flagged}/{total} 剩 {remaining}",
            f"安全 {safe} 必雷 {mine}",
        ]
        if counter_text:
            parts.append(counter_text)
        if truncated:
            parts.append("近似")
        return " | ".join(parts)

    def _tick(self) -> bool:
        """单次主循环刻. 返回 False 表示应退出程序."""
        if not self._running:
            return True

        if self._tick_skip > 0:
            self._tick_skip -= 1
            return True

        # 1. 确保窗口句柄有效并刷新位置
        if not self._capture.window_rect:
            if not self._capture.find_game_window():
                self._last_status = "等待游戏窗口..."
                return True
        self._capture.refresh_window_rect()

        # 2. 截屏
        img = self._capture.capture()
        if img is None:
            self._fail_count += 1
            if self._fail_count >= 3:
                self._capture.activate_window()
                self._fail_count = 0
            return True
        self._fail_count = 0

        # 3. 解析盘面
        try:
            cell_states, rows, cols, gl, gt = self._detector.parse_board(img)
        except Exception:
            return True

        if cell_states is None or rows == 0 or cols == 0:
            self._last_status = "无法识别盘面..."
            return True

        # 3.5 读取计数器
        counter_text = ""
        try:
            cs = self._detector.cell_size
            gw = cols * cs
            if self._counter_reader.locate(img, gl, gt, gw, cs):
                remaining = self._counter_reader.read_remaining(img)
                timer = self._counter_reader.read_timer(img)
                if timer is not None:
                    self._last_timer = timer
                if remaining is not None:
                    flags = _count_state(cell_states, CELL_FLAG)
                    inferred_total = flags + remaining
                    if inferred_total > 0 and abs(inferred_total - self._total_mines) <= 5:
                        self._total_mines = inferred_total
                    if self._board is not None:
                        self._board.total_mines = self._total_mines
                    counter_text = f"计时 {self._last_timer}s 计数器剩 {remaining}"
        except Exception:
            pass

        # 4. 初始化/更新棋盘
        if self._board is None or self._board.rows != rows or self._board.cols != cols:
            self._board = Board(rows, cols, self._total_mines)
            self._solver = Solver(self._board)

        int_states = [[int(cell.value) for cell in row] for row in cell_states]
        self._board.update_from_vision(int_states)

        # 5. 求解概率
        start_solve = time.perf_counter()
        truncated = False
        probabilities: dict = {}
        try:
            probabilities = self._solver.calculate_probabilities()
            truncated = bool(getattr(self._solver, "last_truncated", False))
        except Exception:
            pass
        elapsed = time.perf_counter() - start_solve

        # 6. 更新 GUI
        self._screenshot = img
        self._grid_offset = (gl, gt)
        title = self._build_title(probabilities, truncated, counter_text)

        key = -1
        if self._gui_enabled:
            key = self._overlay_window.update(
                img,
                self._board,
                probabilities,
                self._grid_offset,
                self._detector.cell_size,
                show_legend=False,
            )
            if self._overlay_window.closed_by_user:
                print("检测到 GUI 窗口被关闭，正在退出...")
                return False

        self._last_status = title

        if key == ord("q"):
            return False
        if key == ord("g"):
            self._gui_enabled = not self._gui_enabled
            if not self._gui_enabled:
                self._overlay_window.close()

        # 若求解耗时较长, 跳过 1 帧
        self._tick_skip = 1 if elapsed > 0.35 else 0
        return True

    def run(self) -> None:
        """主循环."""
        self._running = True
        while self._running:
            if not self._tick():
                break
            time.sleep(0.02)  # 约 50 Hz 轮询, 让 cv2.waitKey 有机会处理事件
        self._overlay_window.close()

    def stop(self) -> None:
        self._running = False


def main() -> None:
    """主入口函数."""
    print("╔══════════════════════════════════════════════╗")
    print("║     扫雷辅助 - Minesweeper Helper v0.1.0    ║")
    print("║     纯视觉方案 · 概率分析                    ║")
    print("╚══════════════════════════════════════════════╝")
    print()
    print("快捷键: q=退出, g=切换 GUI 窗口, 点击窗口 X=关闭 GUI")
    print()

    # 1. 启动游戏(如已运行则跳过)
    launcher = GameLauncher()
    pre_check = ScreenCapture()
    if pre_check.find_game_window():
        print("检测到已有的游戏窗口,跳过启动.")
    else:
        print("正在启动 Minesweeper Arbiter...")
        if not launcher.launch():
            print("警告: 无法启动游戏,将仅尝试捕获已有窗口.")

    time.sleep(2.0)

    # 2. 初始化视觉模块
    capture = ScreenCapture()
    detector = BoardDetector()
    counter_reader = CounterReader()

    if not capture.find_game_window():
        print("错误: 找不到游戏窗口!请确保 Minesweeper Arbiter 正在运行.")
        print("按 Enter 键退出...")
        input()
        sys.exit(1)

    print(f"找到游戏窗口: {capture.window_rect}")

    # 3. 首次识别
    total_mines = 0
    counter_ok = False
    img = None
    cell_states = None
    rows, cols = 0, 0
    for attempt in range(3):
        img = capture.capture()
        if img is None:
            time.sleep(0.5)
            continue
        det = BoardDetector()
        parsed = det.parse_board(img)
        if parsed[0] is None:
            time.sleep(0.3)
            continue
        cell_states, rows, cols, gl, gt = parsed
        cs = det.cell_size
        gw = cols * cs
        counter_reader.locate(img, gl, gt, gw, cs)
        remaining, timer = counter_reader.read(img)
        if remaining is not None:
            flags = _count_state(cell_states, CELL_FLAG)
            just_started = (timer == 0 and flags == 0)
            if just_started:
                total_mines = remaining
            else:
                total_mines = _infer_total_mines(rows, cols)
                inferred_total = flags + remaining
                if inferred_total > 0 and abs(inferred_total - total_mines) <= 5:
                    total_mines = inferred_total
            print(f"计数器: 剩余雷数={remaining}, 计时器={timer}s, 总雷数={total_mines}")
            counter_ok = True
            break
        print(f"  计数器第{attempt+1}次读取失败,重试...")
        time.sleep(0.3)

    if not counter_ok:
        if img is not None:
            print("计数器读取失败(已重试3次)")
            debug_dir = Path(__file__).resolve().parent.parent.parent / "tests"
            debug_dir.mkdir(exist_ok=True)
            debug_path = debug_dir / "startup_failed.png"
            cv2.imwrite(str(debug_path), img)
            print(f"  诊断截图已保存: {debug_path}")
        else:
            print("计数器读取失败(已重试3次),使用默认总雷数")
        total_mines = _infer_total_mines(rows, cols) if rows > 0 and cols > 0 else 40

    # 4. 启动 GUI 主循环
    print(f"启动 GUI 界面 (总雷数: {total_mines})...")
    helper = MinesweeperHelper(launcher, capture, detector, counter_reader, total_mines)

    try:
        helper.run()
    except KeyboardInterrupt:
        pass
    finally:
        launcher.close()
        helper.stop()
        print("已退出.")


if __name__ == "__main__":
    main()
