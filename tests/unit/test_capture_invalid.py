"""测试 ScreenCapture._is_invalid_image 对 PrintWindow 无效图像的检测.

用法:
    uv run python tests/test_capture_invalid.py
"""

import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "src"))

import numpy as np
from minesweeper_helper.vision.capture import ScreenCapture


def main() -> int:
    print("=" * 60)
    print("PrintWindow 图像有效性检测测试")
    print("=" * 60)

    cases = [
        ("全黑", np.zeros((100, 100, 3), dtype=np.uint8), True),
        ("全白", np.full((100, 100, 3), 255, dtype=np.uint8), True),
        ("接近单色", np.full((100, 100, 3), 128, dtype=np.uint8), True),
        ("轻微噪声但仍是单色", np.full((100, 100, 3), 128, dtype=np.uint8) + np.random.randint(0, 2, (100, 100, 3), dtype=np.int16), True),
        ("正常有变化", np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8), False),
        ("Arbiter 风格灰底", np.full((100, 100, 3), 192, dtype=np.uint8) + np.random.randint(-20, 20, (100, 100, 3), dtype=np.int16), False),
        ("空数组", np.array([]), True),
        ("None", None, True),
    ]

    all_ok = True
    for name, img, expected in cases:
        result = ScreenCapture._is_invalid_image(img)
        ok = result == expected
        flag = "PASS" if ok else "FAIL"
        print(f"  [{flag}] {name}: {result} (expected {expected})")
        if not ok:
            all_ok = False

    print()
    print(f"结果: {'ALL PASS' if all_ok else 'SOME FAIL'}")
    print("=" * 60)
    return 0 if all_ok else 1


def test_invalid_image_detection() -> None:
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
