# 扫雷辅助 - Minesweeper Helper

![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![Platform](https://img.shields.io/badge/Platform-Windows-blue)
![License](https://img.shields.io/badge/License-MIT-green)

> 基于纯视觉方案的 **Minesweeper Arbiter** 实时概率分析工具。
> 不读取游戏内存，仅通过屏幕截图识别棋盘、计算每个未开格子的地雷概率，并以 OpenCV 叠加窗口实时显示。

---

## 功能特性

- **自动启动 Arbiter**：一键拉起本地 `arbiter/ms_arbiter.exe`，无需手动开游戏。
- **纯视觉识别**：使用 `mss` + `OpenCV` 截取并解析屏幕，无需内存读取或游戏注入。
- **精确概率计算**：基于约束传播、子集推理与组合枚举，给出当前局面下每个格子的真实地雷概率。
- **终端状态输出**：实时输出识别到的棋盘尺寸、剩余雷数、求解耗时与概率极值。
- **OpenCV GUI 叠加窗口**：在游戏窗口上方绘制半透明概率热力图，支持 `g` 显示/隐藏、`q` 退出。

---

## 演示

运行后，会在棋盘格子上叠加颜色概率：

- 🟢 绿色：0% 地雷概率（安全）
- 🔴 红色：100% 地雷概率（必雷）
- 🟡 黄色/橙色：中间概率（越红越危险）

> [TODO: 添加截图]

---

## 技术栈

- **Python** >= 3.12
- **uv**：包管理、虚拟环境与构建
- **OpenCV / NumPy / mss / Pillow**：屏幕捕获、图像处理与视觉识别
- **pygetwindow / pywin32**：Windows 窗口查找、激活与 PrintWindow 后备截图
- **pytest**：单元测试

---

## 系统架构与数据流

```mermaid
flowchart LR
    A[启动 Arbiter] --> B[ScreenCapture 截图]
    B --> C[BoardDetector 网格检测]
    C --> D[CounterReader 计数器读取]
    D --> E[Board 约束建模]
    E --> F[Solver 概率计算]
    F --> G[OverlayWindow GUI 叠加]
    F --> H[终端状态输出]
```

每一帧大约以 50 FPS 循环执行：

1. 查找或启动 Minesweeper Arbiter 窗口；
2. 截取窗口画面（优先 `mss`，被遮挡时回退 `PrintWindow`）；
3. 检测棋盘网格并分类每个格子状态；
4. 读取剩余雷数与计时器；
5. 将视觉结果转换为棋盘约束模型；
6. 求解器进行确定性推理与概率枚举；
7. 在 OpenCV 窗口叠加概率颜色，并同步打印终端状态。

---

## 模块说明

| 模块 | 说明 |
|------|------|
| `game/launcher.py` | 启动 `arbiter/ms_arbiter.exe`，按窗口标题等待游戏窗口出现，支持关闭进程。 |
| `vision/capture.py` | 优先用 `mss` 截取屏幕窗口区域；当窗口被遮挡或最小化时回退到 `PrintWindow(PW_RENDERFULLCONTENT)`，并做空白/单色无效图检测。 |
| `vision/detector.py` | 通过颜色阈值 + 轮廓/扫描线定位棋盘网格，逐格分类为未开、旗帜、数字 `0-8`、问号、爆炸；输出 `CellState` 矩阵与网格偏移。 |
| `vision/counter_reader.py` | 定位红色七段数码管区域，分割单个数字，结合段 ROI 投票与几何/投影特征识别剩余地雷数和计时器。 |
| `solver/board.py` | `Cell` 与 `Constraint` 数据类；`Board` 从视觉结果更新状态，按已开数字格构建“周围恰好 N 个雷”的约束，并标记前线格。 |
| `solver/solver.py` | 先应用确定性规则（0 雷全安全、K 雷 K 格全雷、子集包含推理），再对独立约束团做回溯枚举，结合剩余雷数计算每个未开格精确概率。 |
| `gui/overlay_window.py` / `gui/renderer_cv.py` | OpenCV 顶层窗口，绘制网格、概率热力颜色、图例；处理 `g`/`q` 热键与窗口关闭事件。 |
| `main.py` | 主循环与 orchestrator，调度上述模块，刷新 GUI 与终端状态。 |

---

## 算法详解

### 1. 约束构建

每个已打开的数字格 `N`，其周围 8 个未打开且未标旗邻居中，恰好包含 `N - 已标旗邻居数` 个地雷。

形式化地，对某个数字格写出约束：

```text
Constraint(cells, mine_count)
```

- `cells`：该约束涉及的未开且未标旗邻居坐标集合
- `mine_count`：这些格子中真实的雷数

例如，数字 `3` 周围还有 5 个未开格，其中 1 个已标旗，则约束为：

```text
Constraint({5 个格子}, 3 - 1 = 2)
```

### 2. 确定性推理

在求解概率之前，先尝试用简单规则推出确定结论：

- **0 雷约束**：若 `mine_count == 0`，则该约束中所有格子都安全。
- **满雷约束**：若 `mine_count == len(cells)`，则该约束中所有格子都是雷。
- **子集规则**：若约束 A 的格子集合是约束 B 的子集，即 `A.cells ⊂ B.cells`，则差集 `B.cells - A.cells` 中恰好有 `B.mine_count - A.mine_count` 个雷。重复应用可进一步推出安全格或雷格。

这些规则计算代价极低，但足以解决大量常见局面。

### 3. 概率计算

当确定性推理无法给出 0% 或 100% 结论时，进入概率枚举：

1. **前线（frontier）**：所有与已开数字格相邻的未开格子。只有这些格子会影响约束，非前线格子之间概率均匀。
2. **连通分量**：按约束共享关系，把前线格子拆成若干独立团。不同团之间的赋值互不干扰，可分别枚举后再卷积合并。
3. **单团枚举**：对每个团，用回溯法枚举所有满足约束的 0/1 赋值（1 表示该格为雷）。过程中只验证与当前变量相关的约束，并按约束长度排序以尽早剪枝。
4. **枚举上限**：`MAX_ENUMERATIONS_PER_COMPONENT = 200_000`，超过后停止并设置 `last_truncated`，保证实时性。
5. **合并分布**：每个团产出 `dist[k]`（团内共有 k 个雷的合法赋值数）和 `cell_dist[pos][k]`（某位置为雷且团内共 k 个雷的赋值数）。通过卷积合并所有团，得到全局雷数分布。
6. **结合剩余雷数**：对前线格子，用二项式系数 `C(non_frontier_count, remaining_mines - k)` 加权非前线格子的补充分布，得到精确概率：

   ```text
   P(pos 是雷) = Σ cell_dist[pos][k_i] * other_dist[k_other] * C(non_frontier, R - k_i - k_other) / denom
   ```

7. **非前线概率**：非前线格子没有直接约束，假设剩余雷数在它们之间均匀分布：

   ```text
   P(non_frontier) = (remaining_mines - E[k]) / non_frontier_count
   ```

   其中 `E[k]` 是前线期望雷数。

### 4. 视觉识别

- **截图**：`mss` 主路径 + `PrintWindow(PW_RENDERFULLCONTENT)` 后备 + 空白/单色无效图检测。
- **棋盘检测**：灰度阈值 + 形态学闭运算提取棋盘面板轮廓；失败时回退到扫描线。按格间距切分单元格。
- **单元格分类**：HSV 颜色区间区分旗帜红、未开灰、数字蓝/绿/红等；数字通过颜色掩码与轮廓匹配。
- **计数器**：红色掩码 → 垂直投影分块 → 七段段 ROI 投票 + 斜体几何特征，识别剩余雷数和计时器。

---

## 路线图

| 阶段 | 状态 | 内容 |
|------|------|------|
| 纯视觉识别 | ✅ 已完成 | 截图、网格检测、单元格分类、计数器读取 |
| 概率求解引擎 | ✅ 已完成 | 约束构建、确定性推理、精确概率枚举 |
| OpenCV 叠加 GUI | ✅ 已完成 | 实时概率热力图、热键控制 |
| 自动点击 / 游玩 | 🚧 未开始 | 根据概率自动左键/右键操作 |
| 打包分发 | 📋 调研中 | PyInstaller / Nuitka / MSIX 方案调研已完成，见 `docs/distribution_research.md` |
| 测试与 CI | ✅ 部分完成 | 单元测试 + 集成诊断脚本；GitHub Actions CI 已配置 |

> 自动点击暂时不做：扫雷辅助的核心价值是概率可视化，自动操作涉及游戏公平性与潜在账号风险，优先保证识别与求解正确性。

---

## 项目结构

```text
.
├── arbiter/                          # Minesweeper Arbiter 游戏目录（保持原样）
├── data/                             # 运行时生成的调试图片（已 gitignore）
├── docs/
│   └── distribution_research.md      # 打包分发方案调研报告
├── src/minesweeper_helper/
│   ├── main.py                       # 入口与主循环
│   ├── game/
│   │   └── launcher.py               # 启动/关闭 Arbiter 窗口
│   ├── gui/
│   │   ├── overlay_window.py         # OpenCV 顶层窗口与热键
│   │   └── renderer_cv.py            # 概率热力图绘制
│   ├── solver/
│   │   ├── board.py                  # 棋盘、约束、前线标记
│   │   └── solver.py                 # 确定性推理与概率枚举
│   └── vision/
│       ├── capture.py                # 屏幕捕获（mss + PrintWindow）
│       ├── detector.py               # 网格检测与单元格分类
│       └── counter_reader.py         # 七段数码管计数器识别
├── tests/
│   ├── unit/                         # pytest 单元测试
│   │   ├── test_solver_brute.py      # 求解器暴力对比测试
│   │   └── test_capture_invalid.py   # 截图无效图检测测试
│   ├── integration/                  # 需真实 Arbiter 窗口的集成脚本
│   │   ├── diagnostic.py             # 求解器推理诊断
│   │   ├── counter_diagnostic.py     # 计数器识别诊断
│   │   └── ...
│   └── fixtures/cells/               # 单元格图像样本
├── tools/                            # 调试、性能剖析与数据采集脚本
│   ├── board_check.py                # 棋盘状态检查
│   ├── cell_collector.py             # 收集单元格样本
│   ├── debug_find_grid.py            # 网格检测调试
│   ├── profile_components.py         # 各模块性能剖析
│   └── ...
├── LICENSE                           # MIT 许可证
├── pyproject.toml                    # 项目元数据与依赖
├── README.md                         # 本文件
└── uv.lock                           # 锁定依赖版本
```

---

## 快速开始

### 前置条件

- Windows 10/11
- Python >= 3.12
- [uv](https://docs.astral.sh/uv/) 已安装并加入 PATH

### 安装

```bash
# 克隆仓库
git clone https://github.com/Charleshzh/minesweeper-helper.git
cd minesweeper-helper

# 安装依赖
uv sync
```

### 运行

```bash
uv run python -m minesweeper_helper.main
```

程序会自动尝试启动 `arbiter/ms_arbiter.exe`；若游戏已打开，则直接定位窗口。

### 交互

- 按 **g**：显示/隐藏概率叠加窗口
- 按 **q** 或点击窗口右上角 **X**：退出程序

---

## 测试

### 单元测试

```bash
uv run pytest
```

仅运行 `tests/unit/` 下的自动化测试，无需真实游戏窗口。

### 集成诊断

```bash
# 求解器推理诊断
uv run python tests/integration/diagnostic.py

# 计数器识别诊断
uv run python tests/integration/counter_diagnostic.py
```

集成测试需要在 Windows 上打开 Minesweeper Arbiter 窗口。

---

## 工具脚本

`tools/` 目录包含开发调试脚本：

| 脚本 | 用途 |
|------|------|
| `board_check.py` | 检查当前识别到的棋盘状态 |
| `cell_collector.py` | 采集单元格图像样本到 `tests/fixtures/cells/` |
| `coord_check.py` | 验证网格坐标与屏幕坐标的对齐 |
| `debug_digit.py` | 调试计数器数字识别 |
| `debug_find_grid.py` | 调试棋盘网格检测 |
| `check_cap.py` | 验证截图模块是否正常工作 |
| `analyze_screenshot.py` | 对单张截图做完整视觉分析 |
| `profile_main.py` | 整体性能剖析 |
| `profile_components.py` | 各模块耗时剖析 |
| `list_windows.py` | 列出当前所有窗口标题 |
| `quick_debug.py` | 快速运行单次识别并输出调试信息 |

---

## 分发与打包

本项目源码安装即可运行。针对非开发者分发，`docs/distribution_research.md` 已评估以下方案：

- **Nuitka 独立目录 + Inno Setup 安装包**（推荐）
- **PyInstaller `--onedir`**（次选）
- **PyInstaller `--onefile`**（便捷但启动慢）
- **uv + Windows embeddable Python** / **MSIX** 等

后续可在 GitHub Releases 发布预编译安装包。

---

## 贡献与许可

欢迎提交 Issue 和 Pull Request！

本项目采用 [MIT License](LICENSE) 开源。

---

## 免责声明

本工具仅供学习和研究计算机视觉、约束求解与概率计算使用。

- 不保证在任何分辨率、主题或 Arbiter 版本下 100% 识别正确；
- 使用本工具造成的任何游戏成绩、账号或系统问题，作者不承担责任；
- 请在本地、单机、非竞技环境中使用，遵守相关平台规则。
