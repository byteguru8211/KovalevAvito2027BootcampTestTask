import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("AVITO_DATA_DIR", ROOT / "docs" / "DS Bootcamp Classic ML + LLM 27w1"))
OUT_DIR = Path(os.environ.get("AVITO_OUT_DIR", ROOT / "artifacts"))

TRAIN_PATH = DATA_DIR / "train.csv.gz"
TEST_PATH = DATA_DIR / "test.csv.gz"
SAMPLE_PATH = DATA_DIR / "sample_submission.csv"

SUBMISSION_PATH = Path(os.environ.get("AVITO_SUBMISSION_PATH", ROOT / "submission.csv"))
PACKED_PATH = ROOT / "submission-top10.txt"
MODEL_PATH = OUT_DIR / "ranker.txt"

GROUP_KEY = "search_id"
ITEM_KEY = "item_id"
TARGET = "target"
CUTOFF = 10

RAW_NUMERIC = [
    "pctr", "price", "item_age_days", "category", "location_id", "day",
    "user_known", "user_history_present", "user_views_7d",
    "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]

LGBM_PARAMS = {
    "objective": "lambdarank",
    "label_gain": [0, 1, 2, 3],
    "learning_rate": 0.005,
    "num_leaves": 31,
    "min_data_in_leaf": 1000,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 15.0,
    "lambdarank_truncation_level": 30,
    "seed": 0,
    "force_row_wise": True,
    "n_jobs": -1,
    "verbose": -1,
}
MAX_BOOST_ROUND = 2000
ROUND_GRID = [1000, 1500, 2000, 2500, 3000]
