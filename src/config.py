from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "kitti_odometry"
SEQUENCES_DIR = DATA_ROOT / "sequences"
POSES_DIR = DATA_ROOT / "poses"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
REPORT_DIR = OUTPUT_DIR / "reports"

DEFAULT_SEQUENCE = "00"
DEFAULT_CAMERA = "P0"
DEFAULT_MATCHER = "orb"
DEFAULT_MAX_FRAMES = 200
MIN_MATCH_COUNT = 80
RATIO_TEST = 0.75
RANSAC_PROB = 0.999
RANSAC_THRESHOLD = 1.0


def ensure_output_dirs():
    for directory in [FIGURE_DIR, TABLE_DIR, REPORT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
