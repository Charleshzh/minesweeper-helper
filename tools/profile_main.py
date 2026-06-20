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

# warmup
img = cap.capture()
det.parse_board(img)

start = time.perf_counter()
n = 20
for i in range(n):
    img = cap.capture()
    cells, rows, cols, gl, gt = det.parse_board(img)
    cs = det.cell_size
    cr.locate(img, gl, gt, cols * cs, cs)
    cr.read(img)
    if cells:
        board = Board(rows, cols, 40)
        int_states = [[int(c.value) for c in row] for row in cells]
        board.update_from_vision(int_states)
        solver = Solver(board)
        solver.calculate_probabilities()
    print(i)
elapsed = time.perf_counter() - start
print(f'total={elapsed:.2f}s avg={elapsed/n:.3f}s fps={n/elapsed:.1f}')

# print board state last
from collections import Counter
dist = dict(Counter(c.value for row in cells for c in row))
print('dist:', dist)
