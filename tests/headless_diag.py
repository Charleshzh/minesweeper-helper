"""无头诊断 - 模拟完整程序运行流程，分析每个环节."""

import sys, os, time

_project_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(_project_root, "src"))

print("=" * 65)
print("  扫雷辅助程序 - 运行流程诊断")
print("=" * 65)
print()

# ── 步骤 1: 导入模块 ───────────────────────────────────────
print("【步骤 1】导入所有模块")
try:
    from minesweeper_helper.game.launcher import GameLauncher
    from minesweeper_helper.vision.capture import ScreenCapture
    from minesweeper_helper.vision.detector import BoardDetector
    from minesweeper_helper.solver.board import Board
    from minesweeper_helper.solver.solver import Solver
    print("  ✅ 所有模块导入成功")
except Exception as e:
    print(f"  ❌ 导入失败: {e}")
    sys.exit(1)

# ── 步骤 2: 检查游戏可执行文件 ──────────────────────────────
print()
print("【步骤 2】检查游戏可执行文件")
launcher = GameLauncher()
exe = launcher.exe_path
if exe.exists():
    size = os.path.getsize(exe)
    print(f"  ✅ {exe}")
    print(f"    大小: {size / 1024:.1f} KB")
    print(f"    目录: {exe.parent}")
else:
    print(f"  ❌ 找不到: {exe}")

# ── 步骤 3: 尝试查找已运行的窗口 ─────────────────────────────
print()
print("【步骤 3】查找游戏窗口")
capture = ScreenCapture()
found = capture.find_game_window()
if found:
    rect = capture.window_rect
    print(f"  ✅ 找到游戏窗口: {rect}")
else:
    print("  ⚠ 没有找到游戏窗口")
    print("    尝试启动游戏...")
    launched = launcher.launch()
    if launched:
        print("    ✅ 游戏已启动, 等待窗口稳定...")
        time.sleep(3.0)
        found = capture.find_game_window()
        if found:
            print(f"    ✅ 找���窗口: {capture.window_rect}")
        else:
            print("    ❌ 启动后仍找不到窗口")
    else:
        print("    ❌ 无法启动游戏 (ms_arbiter.exe 可能已被安全软件拦截)")

# ── 步骤 4: 截图捕获 ────────────────────────────────────────
print()
print("【步骤 4】屏幕截图")
if found:
    img = capture.capture()
    if img is not None:
        h, w = img.shape[:2]
        print(f"  ✅ 截图成功: {w}×{h} 像素, {img.dtype}, channels={img.shape[2]}")
        print(f"    BGR 均值: R={img[:,:,2].mean():.0f} G={img[:,:,1].mean():.0f} B={img[:,:,0].mean():.0f}")
    else:
        print("  ❌ 截图失败")
else:
    print("  ⏭ 跳过 (无窗口)")

# ── 步骤 5: 网格检测 ────────────────────────────────────────
print()
print("【步骤 5】网格检测")
detector = BoardDetector()
if found and img is not None:
    cells, rows, cols, gl, gt = detector.parse_board(img)
    if cells is not None and rows > 0 and cols > 0:
        print(f"  ✅ 检测到棋盘: {cols}×{rows}")
        print(f"    网格偏移: left={gl}, top={gt}")
        print(f"    单元格大小: {detector.cell_size}px")

        # 统计各类单元格
        counts = {}
        for row in cells:
            for cs in row:
                key = cs.value
                counts[key] = counts.get(key, 0) + 1
        print(f"    单元格分布: {counts}")

        # 推断雷数
        if rows == 8 and cols == 8:
            total_mines = 10
        elif rows == 16 and cols == 16:
            total_mines = 40
        elif rows == 16 and cols == 30:
            total_mines = 99
        else:
            total_mines = int(rows * cols * 0.20625)
        print(f"    推断雷数: {total_mines}")
    else:
        print("  ❌ 无法检测到棋盘网格")
        print(f"    parse_board 返回: cells={cells is not None}, rows={rows}, cols={cols}")
else:
    print("  ⏭ 跳过 (无截图)")

# ── 步骤 6: 构建棋盘和约束 ──────────────────────────────────
print()
print("【步骤 6】构建棋盘和约束")
if found and img is not None and cells is not None and rows > 0 and cols > 0:
    board = Board(rows, cols, total_mines)
    int_states = [[int(cs.value) for cs in row] for row in cells]
    board.update_from_vision(int_states)
    board.build_constraints()

    opened = sum(1 for r in range(rows) for c in range(cols) if board.grid[r][c].is_opened)
    flagged = sum(1 for r in range(rows) for c in range(cols) if board.grid[r][c].is_flagged)
    print(f"  ✅ 棋盘就绪: {rows}×{cols}, 已开={opened}, 已标={flagged}")
    print(f"    约束数量: {len(board.constraints)}")
else:
    print("  ⏭ 跳过 (无盘面数据)")

# ── 步骤 7: 概率计算 ────────────────────────────────────────
print()
print("【步骤 7】概率计算")
if found and img is not None and cells is not None and rows > 0 and cols > 0:
    solver = Solver(board)
    try:
        probs = solver.calculate_probabilities()

        # 统计
        safe_count = sum(1 for p in probs.values() if p == 0.0)
        mine_count = sum(1 for p in probs.values() if p == 1.0)
        uncertain = sum(1 for p in probs.values() if 0 < p < 1)
        print(f"  ✅ 概率计算完成: {len(probs)} 个单元格")
        print(f"    确定安全 (0%):  {safe_count}")
        print(f"    确定雷   (100%): {mine_count}")
        print(f"    不确定   (0-100%): {uncertain}")

        if uncertain > 0:
            # 显示概率范围
            uncertain_probs = [p for p in probs.values() if 0 < p < 1]
            if uncertain_probs:
                print(f"    不确定格概率范围: {min(uncertain_probs):.1%} ~ {max(uncertain_probs):.1%}")
    except Exception as e:
        print(f"  ❌ 概率计算异常: {e}")
else:
    print("  ⏭ 跳过 (无盘面数据)")

# ── 步骤 8: TUI 界面状态 ────────────────────────────────────
print()
print("【步骤 8】TUI 界面状态")
try:
    from minesweeper_helper.tui.app import MinesweeperTUI, MinesweeperGrid, StatusBar
    print("  ✅ TUI 模块导入正常")
    print("    (TUI 模式会接管终端进入 Textual 备用缓冲区)")
    print("    退出: 按 Ctrl+C 或 Q 键")
except Exception as e:
    print(f"  ❌ TUI 导入失败: {e}")

# ── 总结 ────────────────────────────────────────────────────
print()
print("=" * 65)
print("  诊断完成")
print("=" * 65)
if not found:
    print()
    print("  ⚠ 未检测到游戏窗口，TUI 将显示「等待游戏窗口...」")
    print("    请确保 Minesweeper Arbiter 已在新窗口中打开。")
    print("    如果游戏窗口存在但仍检测不到，可能需要:")
    print("    - 调整 ScreenCapture.WINDOW_TITLES 关键词")
    print("    - 以管理员权限运行")
    print("    - 检查 pygetwindow 是否能枚举桌面窗口")
elif cells is None or rows == 0:
    print()
    print("  ⚠ 游戏窗口已捕获，但无法识别棋盘网格")
    print("    可能原因:")
    print("    - 游戏未开始新局（点击笑脸或按 F2 开始）")
    print("    - 窗口 DPI 缩放导致捕捉区域偏移")
    print("    - 需要调整 detector 中的边缘检测参数")
else:
    print()
    print("  ✅ 完整流程正常：捕获→检测→求解→TUI")
    print(f"    棋盘: {cols}×{rows}, {total_mines} 雷")
    print(f"    已开: {opened}, 已标: {flagged}")
    print(f"    可计算概率格: {len(probs)}")
