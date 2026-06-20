from pathlib import Path
import sys
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root / "src"))
import time
from minesweeper_helper.vision.capture import ScreenCapture
from minesweeper_helper.vision.detector import BoardDetector
from minesweeper_helper.vision.counter_reader import CounterReader
from minesweeper_helper.solver.board import Board
from minesweeper_helper.solver.solver import Solver

cap = ScreenCapture()
cap.find_game_window()

det = BoardDetector()
cr = CounterReader()

img = cap.capture()
cells, rows, cols, gl, gt = det.parse_board(img)
cs = det.cell_size

# component timings
n = 50

# capture
t0 = time.perf_counter()
for _ in range(n):
    cap.capture()
t_capture = (time.perf_counter() - t0) / n

# parse board
t0 = time.perf_counter()
for _ in range(n):
    det2 = BoardDetector()
    det2.parse_board(img)
t_parse = (time.perf_counter() - t0) / n

# counter
t0 = time.perf_counter()
for _ in range(n):
    cr.locate(img, gl, gt, cols * cs, cs)
    cr.read(img)
t_counter = (time.perf_counter() - t0) / n

# solver
t0 = time.perf_counter()
for _ in range(n):
    board = Board(rows, cols, 40)
    int_states = [[int(c.value) for c in row] for row in cells]
    board.update_from_vision(int_states)
    solver = Solver(board)
    solver.calculate_probabilities()
t_solver = (time.perf_counter() - t0) / n

# render overlay
from minesweeper_helper.gui.renderer_cv import render_board_overlay
board = Board(rows, cols, 40)
int_states = [[int(c.value) for c in row] for row in cells]
board.update_from_vision(int_states)
solver = Solver(board)
probs = solver.calculate_probabilities()
t0 = time.perf_counter()
for _ in range(n):
    render_board_overlay(img, board, probs, gl, gt, cs, max_size=512)
t_render = (time.perf_counter() - t0) / n

print(f'capture:   {t_capture*1000:.1f} ms')
print(f'parse:     {t_parse*1000:.1f} ms')
print(f'counter:   {t_counter*1000:.1f} ms')
print(f'solver:    {t_solver*1000:.1f} ms')
print(f'render:    {t_render*1000:.1f} ms')
print(f'total:     {(t_capture+t_parse+t_counter+t_solver+t_render)*1000:.1f} ms')
