# 扫雷辅助 - Minesweeper Helper

基于纯视觉方案的 Minesweeper Arbiter 辅助程序，自动扫描游戏 GUI 并实时计算未点开方格的地雷概率。

## 功能特性

- 🚀 **自动启动游戏**：一键启动 Minesweeper Arbiter
- 👁️ **纯视觉识别**：通过屏幕截图 + OpenCV 分析盘面，无需内存读取
- 🧮 **概率计算**：约束传播 + 组合枚举，精确计算每个未点开格的地雷概率
- 🖥️ **TUI 显示**：基于 Textual 的终端界面，彩色概率热力图（ASCII）
- 🖼️ **OpenCV GUI**：启动后自动弹出窗口，在 Arbiter 截图上叠加概率与网格

## 项目结构

```
minesweeperHelper/
├── pyproject.toml
├── src/minesweeper_helper/
│   ├── main.py            # 主入口
│   ├── game/
│   │   └── launcher.py    # 游戏启动器
│   ├── vision/
│   │   ├── capture.py     # 屏幕捕获 (mss)
│   │   └── detector.py    # 网格检测 + 单元格分类 (OpenCV)
│   ├── solver/
│   │   ├── board.py       # 棋盘表示 + 约束管理
│   │   └── solver.py      # 约束推理 + 概率计算
│   ├── tui/
│   │   └── app.py         # Textual TUI 界面（ASCII 棋盘）
│   └── gui/
│       └── overlay_window.py  # OpenCV 截图叠加窗口
└── arbiter/               # Minesweeper Arbiter 游戏文件
```

## 算法说明

### 约束构建
对每个已打开的数字格 N，它周围 8 个邻居中恰好有 N 个地雷。这构成了地雷计数的约束条件。

### 简单规则
- 约束要求 **0 个雷** → 该组所有格都是安全的
- 约束要求 **K 个雷且恰好有 K 个未定格** → 该组所有格都是雷

### 概率计算
对于无法简单确定的"前线"格（与已打开数字格相邻的未打开格），通过回溯搜索枚举所有可能的地雷配置，统计每格为雷的次数来计算精确概率。

非前线格使用均匀分布概率近似。

> 参考论文: [Minesweeper Game - Math Papers](https://minesweepergame.com/math-papers.php)

## 快速开始

### 前置条件
- Python >= 3.12
- [uv](https://github.com/astral-sh/uv) 包管理器
- Minesweeper Arbiter（已包含在 `arbiter/` 目录中）

### 安装依赖

```bash
cd mimesweeperHelper
uv sync
```

### 运行

```bash
# 方式 1: 直接运行
uv run python -m minesweeper_helper.main

# 方式 2: 使用命令行入口
uv run minesweeper-helper
```

启动后会自动弹出 OpenCV 窗口，显示 Arbiter 棋盘截图并叠加概率信息。
终端内仍保留 ASCII 棋盘和状态栏。

- `g`：打开 / 关闭 OpenCV 叠加窗口
- `q`：退出程序
- 点击 OpenCV 窗口的 X 也会关闭叠加窗口（等效按 `g`）

## 概率颜色说明

| 颜色   | 概率范围 | 说明   |
| ------ | -------- | ------ |
| 🟢 绿色 | 0-15%    | 安全   |
| 🟡 黄色 | 15-30%   | 低风险 |
| 🟠 橙色 | 30-50%   | 中风险 |
| 🔴 红色 | 50-100%  | 高风险 |

## 免责声明

本项目仅供学习研究使用。使用本工具可能影响游戏体验和公平性。
