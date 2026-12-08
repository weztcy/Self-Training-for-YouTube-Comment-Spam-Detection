"""Central configuration, constants, and paths for YouTube Comment Spam Detection."""

from pathlib import Path

PROJECT_TITLE = "Self-Training for YouTube Comment Spam Detection"
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PROCESSED_DIR = ARTIFACTS_DIR / "processed"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
VISUALIZATIONS_DIR = PROJECT_ROOT / "figures"
SCREENSHOTS_DIR = PROJECT_ROOT / "streamlit" / "screenshots"

EXPECTED_SHA256 = {
    "Youtube01-Psy.csv": "19797e6c77690e3c8809cfd2853ae7341390636367ba66cf5d4f4083f0b88535",
    "Youtube02-KatyPerry.csv": "902c614f8ef24f987d6f614d7e6111aa5160b89a0646b68e007bd6044a3d123b",
    "Youtube03-LMFAO.csv": "702ef589860a1831956f527760a3d9737ef8a07ab36c7de35b92b8898b8c3928",
    "Youtube04-Eminem.csv": "92f54eb6b22fdf3b7ae85e1f500e5aa7442edd025e504b988a97078756187e76",
    "Youtube05-Shakira.csv": "1d8ab47b71e8037c51183b2fc62f0591a48a4b54f3a4f5d9d3043113b274e98e",
}

VIDEO_DISPLAY_NAMES = {
    "Youtube01-Psy": "Psy - Gangnam Style",
    "Youtube02-KatyPerry": "Katy Perry - Roar",
    "Youtube03-LMFAO": "LMFAO - Party Rock Anthem",
    "Youtube04-Eminem": "Eminem - Love The Way You Lie",
    "Youtube05-Shakira": "Shakira - Waka Waka",
}

REQUIRED_COLUMNS = ["COMMENT_ID", "AUTHOR", "DATE", "CONTENT", "CLASS"]
EXCLUDED_FEATURE_COLUMNS = ["AUTHOR", "COMMENT_ID", "DATE", "video_id"]

SEEDS = [42, 123, 2026]
LABEL_BUDGETS = [0.10, 0.20]
CONFIDENCE_THRESHOLDS = [0.80, 0.90, 0.95]
DECISION_THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(9)]  # 0.30 .. 0.70

MAX_ST_ROUNDS = 3
PSEUDO_LABEL_WEIGHT = 0.5
GOLD_LABEL_WEIGHT = 1.0
PER_CLASS_ROUND_CAP_RATIO = 0.25  # max 25% of initial U per class per round
MIN_PER_CLASS_ROUND_CAP = 20

NEAR_DUP_COSINE_THRESHOLD = 0.93
MAX_INFERENCE_CHARS = 2000

DARK_THEME = {
    "bg": "#0E1117",
    "panel": "#161B22",
    "border": "#30363D",
    "text": "#F0F6FC",
    "muted": "#9CA3AF",
    "spam": "#F97316",
    "nonspam": "#38BDF8",
    "accent": "#22C55E",
    "purple": "#A855F7",
    "yellow": "#EAB308",
}
