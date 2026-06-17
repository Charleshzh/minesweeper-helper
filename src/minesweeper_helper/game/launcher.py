"""游戏启动器 - 负责启动和管理 Minesweeper Arbiter 进程."""

import os
import subprocess
import time
from pathlib import Path

import pygetwindow as gw


class GameLauncher:
    """扫雷游戏启动器."""

    def __init__(self) -> None:
        # Arbiter 可执行文件路径（相对于项目根目录）
        self._exe_path: Path = Path(__file__).parent.parent.parent.parent / "arbiter" / "ms_arbiter.exe"
        self._process: subprocess.Popen | None = None

    @property
    def exe_path(self) -> Path:
        return self._exe_path

    def launch(self) -> bool:
        """启动扫雷游戏.
        
        Returns:
            是否成功启动
        """
        exe = self._exe_path
        if not exe.exists():
            # 尝试其他路径
            alt_paths = [
                Path("arbiter/ms_arbiter.exe"),
                Path("../arbiter/ms_arbiter.exe"),
            ]
            for alt in alt_paths:
                if alt.exists():
                    exe = alt
                    break
            else:
                print(f"错误: 找不到游戏可执行文件: {self._exe_path}")
                return False

        try:
            self._process = subprocess.Popen(
                [str(exe.absolute())],
                cwd=str(exe.parent.absolute()),
                shell=False,
            )
            print(f"已启动游戏: {exe}")
            # 等待窗口出现
            return self.wait_for_window(timeout=10.0)
        except Exception as e:
            print(f"启动游戏失败: {e}")
            return False

    def wait_for_window(self, timeout: float = 15.0) -> bool:
        """等待游戏窗口出现."""
        start = time.time()
        while time.time() - start < timeout:
            windows = gw.getWindowsWithTitle("")
            for win in windows:
                title = win.title.lower()
                if ("arbiter" in title or "minesweeper" in title
                        or "扫雷" in title):
                    if win.width > 100 and win.height > 100:
                        return True
            time.sleep(0.5)
        return False

    def is_game_running(self) -> bool:
        """检查游戏是否在运行."""
        if self._process is not None:
            poll = self._process.poll()
            if poll is not None:
                return False
        # 也检查窗口是否存在
        windows = gw.getWindowsWithTitle("")
        for win in windows:
            title = win.title.lower()
            if ("arbiter" in title or "minesweeper" in title
                    or "扫雷" in title):
                return True
        return False

    def get_window_title(self) -> str | None:
        """获取游戏窗口标题."""
        windows = gw.getWindowsWithTitle("")
        for win in windows:
            title = win.title.lower()
            if ("arbiter" in title or "minesweeper" in title
                    or "扫雷" in title):
                return win.title
        return None

    def close(self) -> None:
        """关闭游戏进程."""
        if self._process is not None:
            try:
                self._process.terminate()
                self._process.wait(timeout=5)
            except Exception:
                try:
                    self._process.kill()
                except Exception:
                    pass
            self._process = None
