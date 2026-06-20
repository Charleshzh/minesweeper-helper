# 扫雷辅助项目分发方式调研报告

## 1. 项目现状与分发约束

### 1.1 技术栈与运行依赖

| 维度 | 现状 |
|------|------|
| 语言/版本 | Python ≥ 3.12 |
| 包管理 | `uv` + `pyproject.toml` |
| GUI | Textual（TUI）+ OpenCV 叠加窗口 |
| 核心依赖 | `opencv-python`、`numpy`、`mss`、`Pillow`、`textual`、`pygetwindow`、`pywin32` |
| 目标系统 | **仅 Windows**（依赖 `pywin32`、`pygetwindow`） |
| 游戏资源 | 项目自带 `arbiter/ms_arbiter.exe` 及相关游戏文件 |
| 入口 | `uv run minesweeper-helper` 或 `uv run python -m minesweeper_helper.main` |

### 1.2 当前分发的痛点

1. **需要预装 `uv` 与 Python 3.12+**：对普通用户门槛较高。
2. **需要命令行操作**：`uv sync` + `uv run` 对非开发者不友好。
3. **路径依赖硬编码**：`launcher.py` 通过 `Path(__file__).parent.parent.parent.parent / "arbiter" / "ms_arbiter.exe"` 定位游戏，打包后需要保证 `arbiter/` 目录与可执行文件的相对位置正确。
4. **OpenCV + pywin32 等原生扩展**：不能纯 Python 分发，必须携带对应平台的二进制 wheel。

## 2. 评估维度

| 维度 | 说明 |
|------|------|
| **开箱即用** | 用户双击即可运行，无需安装 Python/uv/依赖 |
| **体积** | 最终分发包大小 |
| **启动速度** | 冷启动到窗口出现的时间 |
| **AV 误报风险** | Windows 杀毒软件（Defender 等）误报木马/可疑程序的概率 |
| **维护成本** | 构建脚本复杂度、CI 集成难度 |
| **分发渠道** | 是否支持 GitHub Releases、Windows Store、winget 等 |
| **离线可用** | 是否可在无网络环境运行 |

## 3. 候选方案对比

### 3.1 PyInstaller（最常用）

PyInstaller 将 Python 解释器、依赖库、项目代码打包为一个可执行文件或一个文件夹。

| 模式 | 优点 | 缺点 |
|------|------|------|
| **`--onedir`（推荐）** | 启动快、结构清晰、AV 误报相对较少 | 需要分发整个文件夹 |
| **`--onefile`** | 单个 `.exe`，用户最熟悉 | 每次启动自解压到临时目录，启动慢；Defender 等极易误报 |

**适配本项目**：
- 需要用 `--add-data "arbiter;arbiter"` 将 `arbiter/` 目录整体打包。
- 需要修改 `launcher.py` 的资源定位逻辑，优先从 `sys._MEIPASS`（PyInstaller 解压目录）或 `sys.executable` 同级目录查找 `arbiter/`。
- GUI 应用需加 `--windowed`/`--noconsole` 避免额外控制台窗口。

**结论**：稳妥、文档丰富，但 `--onefile` AV 风险高；建议主发 `--onedir` 版本，可额外提供一个 `--onefile`  convenience 版。

### 3.2 Nuitka（编译型，AV 更友好）

Nuitka 将 Python 代码编译为 C/C++ 后再编译为原生机器码，生成独立目录或单文件。

| 模式 | 优点 | 缺点 |
|------|------|------|
| **`--standalone`（文件夹）** | 启动快、AV 误报显著低于 PyInstaller、代码更难被反编译 | 构建耗时较长、配置项更多 |
| **`--standalone --onefile`** | 单文件 | 启动仍要解压，AV 风险回升 |

**适配本项目**：
- OpenCV、`numpy`、`pywin32` 均有 Nuitka 插件或可被自动识别。
- 同样需要处理 `arbiter/` 资源路径。
- 构建时间明显长于 PyInstaller。

**结论**：**最推荐用于正式对外分发**。 folder 模式 + Inno Setup 安装包是当前 Windows OpenCV 桌面应用的较优解。

### 3.3 uv + Windows Embeddable Python（可移植目录）

将 `uv.exe`、Windows 官方嵌入式 Python、`.venv` 与项目代码放在同一目录，压缩后分发。

| 优点 | 缺点 |
|------|------|
| 构建简单，接近现有 `uv` 工作流 | 用户看到的是一个文件夹，不是熟悉的 `.exe` |
| 无需 PyInstaller/Nuitka 等额外工具链 | 体积较大（含完整 Python runtime + 依赖） |
| 离线可用 | 仍需一个 `run.bat` 或类似启动器 |
| 官方 Python 签名可执行文件，AV 误报极低 | 不够“产品化” |

**适配本项目**：
- 下载 `python-3.12.x-embed-amd64.zip` 并解压到目录中。
- 使用 `uv sync --link-mode=copy` 创建可迁移的 `.venv`。
- 编写 `run.bat` 调用 `python\python.exe -m minesweeper_helper.main`。
- `arbiter/` 目录放在与 `run.bat` 同级即可保持现有路径逻辑。

**结论**：适合内部测试、技术用户或需要极低 AV 风险的场景；普通用户友好度一般。

### 3.4 PyApp（Rust 单文件启动器）

PyApp 是一个 Rust 编写的运行时安装器，可生成一个单文件可执行程序，首次运行时自动创建 venv、安装 Python runtime 与依赖。

| 模式 | 优点 | 缺点 |
|------|------|------|
| 默认模式 | 单文件，无需预装 Python | 首次运行需联网下载 Python 与依赖 |
| `PYAPP_DISTRIBUTION_EMBED=1` | 完全离线单文件 | 体积大；仍需 Rust 工具链构建 |

**适配本项目**：
- 需要安装 Rust/Cargo。
- 对包含 OpenCV 等大量二进制依赖的项目，首次解压/安装耗时较长。
- 生态相对较新，遇到 OpenCV 等特殊依赖时可能需要调试。

**结论**：理念先进，但相比 PyInstaller/Nuitka 成熟度略低；可作为长期关注方向，不建议作为当前首选。

### 3.5 MSIX（Windows 应用包 / Store）

MSIX 是微软推荐的现代 Windows 安装包格式，支持商店分发、自动更新、沙箱、干净卸载。

| 优点 | 缺点 |
|------|------|
| 原生 Windows 体验，双击安装 | 必须先安装（注册），不是“打开即用” |
| 支持 Microsoft Store | 需要代码签名证书 |
| 自动更新、增量更新 | 打包流程多一步 |

**适配本项目**：
- 通常先用 PyInstaller/Nuitka 生成 `.exe`，再用 MSIX Packaging Tool 或 Advanced Installer 封装为 MSIX。
- 可将 PyInstaller 的 `--onedir` 输出整体打包。

**结论**：适合需要上架 Windows Store 或企业统一部署的场景；若仅追求“打开即用”，则不是最优解。

### 3.6 zipapp / shiv

shiv 生成 `.pyz` 单文件，包含所有 Python 依赖，但仍需目标机器安装兼容版本 Python。

| 优点 | 缺点 |
|------|------|
| 构建简单 | 仍需 Python 3.12+ |
| 体积小 | Windows 上 `.pyz` 双击运行依赖文件关联 |
| 无 AV 风险 | 普通用户不友好 |

**结论**：不满足“打开即用”的核心需求，本项目不推荐。

### 3.7 Windows 包管理器（winget / Scoop / Chocolatey）

| 渠道 | 特点 |
|------|------|
| **winget** | 微软官方，适合 `.exe`、`.msix`、zip；需要 manifest |
| **Scoop** | 开发者友好，适合便携版 zip |
| **Chocolatey** | 企业环境常用，需要 nupkg |

**结论**：它们解决的是“安装/更新渠道”，而非“打包成可执行文件”本身。建议在选定主打包方案后，再选择 1-2 个渠道分发。

## 4. 推荐方案

综合“打开即用”、体积、启动速度、AV 风险、维护成本，给出以下分级建议：

### 4.1 首推：Nuitka standalone folder + Inno Setup 安装包

- **理由**：启动快、AV 误报最低、对外最专业。
- **用户操作**：下载 `.exe` 安装程序 → 下一步下一步 → 桌面快捷方式双击运行。
- **适用场景**：正式对外发布、GitHub Releases。

### 4.2 次推：PyInstaller `--onedir`

- **理由**：工具链简单、文档最多、出包快。
- **用户操作**：下载 zip → 解压 → 双击 `minesweeper-helper.exe`。
- **适用场景**：快速迭代、内测、不想引入 Nuitka 学习成本。

### 4.3 便利版：PyInstaller `--onefile`

- **理由**：单文件最符合用户直觉。
- **注意**：启动慢、AV 误报高；建议作为可选 convenience 下载，并在 Release 中明确提示。
- **适用场景**：临时分享、演示。

### 4.4 内部/开发者版：uv + Windows Embeddable Python

- **理由**：构建最简单、AV 风险最低、无需第三方打包工具。
- **用户操作**：下载 zip → 解压 → 双击 `run.bat`。
- **适用场景**：内测、技术用户、企业内网（低 AV 风险要求）。

### 4.5 上架/企业版：MSIX

- **理由**：现代化 Windows 体验、Store 分发、干净卸载。
- **用户操作**：双击 `.msix` 安装 → 开始菜单启动。
- **适用场景**：Microsoft Store 上架、企业域部署。

## 5. 实施要点

### 5.1 资源路径改造

当前 `launcher.py` 使用 `Path(__file__)` 推导 `arbiter/` 路径，打包后 `__file__` 指向临时目录或 `.exe` 内部，需要改为优先基于 `sys.executable` 或 `sys._MEIPASS`：

```python
def get_arbiter_dir() -> Path:
    """返回 arbiter 目录，兼容源码、PyInstaller、Nuitka。"""
    if hasattr(sys, "_MEIPASS"):
        # PyInstaller / Nuitka onefile 解压目录
        base = Path(sys._MEIPASS)
    else:
        # 普通运行或 Nuitka standalone：取 exe 所在目录
        base = Path(sys.executable).parent

    # 尝试多个候选位置
    candidates = [
        base / "arbiter",
        base.parent / "arbiter",
        Path(__file__).parent.parent.parent.parent / "arbiter",
        Path("arbiter"),
        Path("../arbiter"),
    ]
    for c in candidates:
        if (c / "ms_arbiter.exe").exists():
            return c
    return candidates[0]  # 兜底，后续报错更清晰
```

### 5.2 隐藏控制台

PyInstaller / Nuitka 均需指定 `--windowed`/`--noconsole`，避免运行 TUI/GUI 时额外弹出黑色命令行窗口。

### 5.3 代码签名

无论哪种 Native 打包方案，建议申请代码签名证书（Sectigo/DigiCert 等）：
- 显著降低 Defender SmartScreen 拦截。
- 降低 AV 启发式误报。
- 对 MSIX 分发几乎是必需的。

### 5.4 构建环境

- 在**干净的 Windows 虚拟机或 CI runner** 上构建，避免打包进无关包。
- 每次发布从锁定的 `uv.lock` 重建环境，保证可复现。

### 5.5 测试清单

- [ ] 在全新 Windows 虚拟机（无 Python/uv）上双击运行。
- [ ] 确认 `arbiter/ms_arbiter.exe` 被正确启动。
- [ ] 确认 OpenCV 叠加窗口正常弹出。
- [ ] 确认 Textual TUI 正常显示。
- [ ] 使用 VirusTotal 扫描最终产物。
- [ ] 检查 Windows Defender 是否报毒。
- [ ] 测试从非英文路径（含空格、中文）启动。

## 6. 结论

| 优先级 | 方案 | 适用场景 | 用户操作 |
|--------|------|----------|----------|
| ⭐⭐⭐ | Nuitka standalone + Inno Setup | 正式对外发布 | 安装 → 桌面快捷方式运行 |
| ⭐⭐⭐ | PyInstaller `--onedir` | 快速出包、内测 | 解压 → 双击 exe |
| ⭐⭐ | PyInstaller `--onefile` | 临时分享、演示 | 双击 exe |
| ⭐⭐ | uv + Embeddable Python | 内测、技术用户、低 AV 风险 | 解压 → 双击 bat |
| ⭐ | MSIX | Store / 企业域 | 安装 → 开始菜单运行 |

**最终建议**：

1. **短期（1-2 周内可落地）**：使用 **PyInstaller `--onedir`** 出一个可移植文件夹版，上传 GitHub Releases，作为现有 `uv` 方案的上位替代。
2. **中期**：迁移到 **Nuitka standalone**，并配合 **Inno Setup** 生成安装包，作为主推下载。
3. **可选**：额外提供 **PyInstaller `--onefile`** convenience 版和 **uv + Embeddable Python** 版，覆盖不同用户偏好。
4. **长期**：若需要 Store 或企业分发，评估 **MSIX** 封装。

---

*报告生成时间：2026-06-20*
*基于项目当前依赖：Python 3.12+、OpenCV、Textual、pywin32、Windows-only*
