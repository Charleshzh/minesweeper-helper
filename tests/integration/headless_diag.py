"""无头诊断 - 模拟完整程序运行流程，分析每个环节."""

import sys, os, time

_project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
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
    from minesweeper_helper.vision.counter_reader import CounterReader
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
    print(f"  ✅ {exe}")
    print(f"    大小: {os.path.getsize(exe) / 1024:.1f} KB")
else:
    print(f"  ❌ 找不到: {exe}")

# ── 步骤 3: 查找游戏窗口 ────────────────────────────────────
print()
print("【步骤 3】查找游戏窗口")
capture = ScreenCapture()
found = capture.find_game_window()
if found:
    print(f"  ✅ 找到游戏窗口: {capture.window_rect}")
else:
    print("  ⚠ 没有找到游戏窗口, 尝试启动...")
    launched = launcher.launch()
    if launched:
        time.sleep(3.0)
        found = capture.find_game_window()
        print(f"  {'✅' if found else '❌'} {'找到' if found else '仍找不到'}" + (
            f": {capture.window_rect}" if found else ""))

# ── 步骤 4: 截图捕获 ────────────────────────────────────────
print()
print("【步骤 4】屏幕截图")
img = None
if found:
    img = capture.capture()
    if img is not None:
        h, w = img.shape[:2]
        print(f"  ✅ 截图成功: {w}×{h} 像素")
    else:
        print("  ❌ 截图失败")
else:
    print("  ⏭ 跳过 (无窗口)")

# ── 公用变量 ────────────────────────────────────────────────
cells = None
rows = 0
cols = 0
total_mines = 99

# ── 步骤 5: 网格检测 ────────────────────────────────────────
print()
print("【步骤 5】网格检测")
detector = BoardDetector()
if img is not None:
    cells, rows, cols, gl, gt = detector.parse_board(img)
    if cells is not None and rows > 0 and cols > 0:
        print(f"  ✅ 检测到棋盘: {cols}×{rows}")
        print(f"    网格偏移: left={gl}, top={gt}, cell_size={detector.cell_size}px")
        counts = {}
        for row in cells:
            for cs in row:
                counts[cs.value] = counts.get(cs.value, 0) + 1
        print(f"    单元格分布: {counts}")
    else:
        print("  ❌ 无法检测到棋盘网格")
else:
    print("  ⏭ 跳过 (无截图)")

# ── 步骤 6: 计数器识别 ──────────────────────────────────────
print()
print("【步骤 6】七段数码管计数器")
cr = CounterReader()
if img is not None:
    cr.locate_counters(img)
    remaining, timer = cr.read(img)
    if remaining is not None:
        total_mines = remaining  # 开局左计数器=总雷数
        print(f"  ✅ 左(剩余雷数)={remaining}, 右(计时器)={timer}s")
        print(f"    总雷数={total_mines}")
    else:
        # 后备
        if rows == 8 and cols == 8:
            total_mines = 10
        elif rows == 16 and cols == 16:
            total_mines = 40
        elif rows == 16 and cols == 30:
            total_mines = 99
        else:
            total_mines = int(rows * cols * 0.20625)
        print(f"  ⚠ 计数器读取失败，回退推断: {total_mines}")
else:
    print("  ⏭ 跳过 (无截图)")

# ── 步骤 7: 构建棋盘和约束 ──────────────────────────────────
print()
print("【步骤 7】构建棋盘和约束")
board = None
if cells is not None and rows > 0 and cols > 0:
    board = Board(rows, cols, total_mines)
    int_states = [[int(cs.value) for cs in row] for row in cells]
    board.update_from_vision(int_states)
    board.build_constraints()
    opened = sum(1 for r in range(rows) for c in range(cols) if board.grid[r][c].is_opened)
    flagged_cnt = sum(1 for r in range(rows) for c in range(cols) if board.grid[r][c].is_flagged)
    print(f"  ✅ 棋盘就绪: {rows}×{cols}, 已开={opened}, 已标={flagged_cnt}")
    print(f"    约束数量: {len(board.constraints)}")
else:
    print("  ⏭ 跳过 (无盘面数据)")

# ── 步骤 8: 概率计算 ────────────────────────────────────────
print()
print("【步骤 8】概率计算")
if board is not None:
    solver = Solver(board)
    try:
        probs = solver.calculate_probabilities()
        safe_count = sum(1 for p in probs.values() if p == 0.0)
        mine_count = sum(1 for p in probs.values() if p == 1.0)
        uncertain = sum(1 for p in probs.values() if 0 < p < 1)
        print(f"  ✅ 概率计算完成: {len(probs)} 个单元格")
        print(f"    确定安全={safe_count}, 确定雷={mine_count}, 不确定={uncertain}")
        if uncertain > 0:
            up = [p for p in probs.values() if 0 < p < 1]
            print(f"    不确定范围: {min(up):.1%} ~ {max(up):.1%}")
    except Exception as e:
        print(f"  ❌ 概率计算异常: {e}")
else:
    print("  ⏭ 跳过 (无棋盘)")

# ── 步骤 9: GUI 状态 ────────────────────────────────────────
print()
print("【步骤 9】GUI 界面状态")
try:
    from minesweeper_helper.gui.overlay_window import OverlayWindow
    print("  ✅ GUI 模块可用")
except Exception as e:
    print(f"  ❌ GUI 导入失败: {e}")

# ── 总结 ────────────────────────────────────────────────────
print()
print("=" * 65)
print("  诊断完成")
print("=" * 65)
if cells is not None:
    print(f"  ✅ 完整流程正常: {cols}×{rows}, {total_mines} 雷")
else:
    print("  ⚠ 部分环节未通过，请检查上方输出")
