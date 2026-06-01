from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

LAB_ROOT = Path(__file__).resolve().parent.parent
DATA_CACHE_DIR = LAB_ROOT / "data_cache"
ARTIFACTS_DIR = LAB_ROOT / "artifacts"

RAW_CACHE_DIR = DATA_CACHE_DIR / "raw"
FEATURE_CACHE_DIR = DATA_CACHE_DIR / "features"
LABEL_CACHE_DIR = DATA_CACHE_DIR / "labels"

MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
SCORES_DIR = ARTIFACTS_DIR / "scores"
BACKTESTS_DIR = ARTIFACTS_DIR / "backtests"

# 第一版股票池（≤30）
DEFAULT_UNIVERSE: List[str] = [
    "600519", "600036", "601318", "000333", "000651",
    "300750", "002415", "002594", "300760", "600276",
    "510300", "510500", "159915", "588000", "510880",
]

FEATURE_COLUMNS: List[str] = [
    "ret_1", "ret_5", "ret_10", "ret_20", "ret_60",
    "volatility_10", "volatility_20", "volatility_60",
    "ma_gap_5", "ma_gap_10", "ma_gap_20", "ma_gap_60",
    "volume_ratio_20", "amount_ratio_20", "turnover_20",
    "rsi_14", "drawdown_60", "drawdown_120",
    "price_position_20", "price_position_60",
]

# 同行业/赛道同步特征（训练大池时启用）
SECTOR_FEATURE_COLUMNS: List[str] = [
    "sector_ret_5", "sector_ret_10", "sector_ret_20",
    "rel_ret_5", "rel_ret_10", "rel_ret_20",
    "sector_rank_10", "sector_rank_20",
    "sector_volume_ratio_20",
]

try:
    from quantlab.dynamics_features import DYNAMICS_FEATURE_COLUMNS
except ImportError:
    DYNAMICS_FEATURE_COLUMNS = []

LABEL_COLUMNS: List[str] = [
    "future_ret_5", "future_ret_10", "future_ret_20",
    "target_rank_10", "target_rank_10_sector",
    "target_awakening_rank",
]

DEFAULT_LABEL = "target_rank_10"
DEFAULT_LABEL_SECTOR = "target_rank_10_sector"

# 分层训练：每个 sector 至少多少只股票才单独训子模型
MIN_SYMBOLS_PER_SECTOR = 4
LARGE_POOL_MAX_SYMBOLS = 200
LARGE_POOL_NAMES = frozenset({"大池", "大池动态"})
DEFAULT_HORIZON = 10

# walk-forward
TRAIN_YEARS = 2
VAL_TRADING_DAYS = 20
ROLL_MONTHS = 1
MIN_TRAIN_ROWS = 400

# 回测门槛（v0.1 初版）
GATE_MIN_WINDOWS = 8
GATE_MIN_POSITIVE_WINDOWS = 5
GATE_MIN_MEAN_RANK_IC = 0.0

# 交易成本（单边，近似）
COMMISSION_RATE = 0.0003
SLIPPAGE_RATE = 0.0005

TOP_K = 3


@dataclass
class DataConfig:
    adjust_label: str = "前复权"
    retry_times: int = 3
    retry_backoff_seconds: float = 1.0
    min_rows: int = 120
    warmup_calendar_days: int = 400


@dataclass
class ExperimentConfig:
    universe: List[str] = field(default_factory=lambda: list(DEFAULT_UNIVERSE))
    start_date: str = "20180101"
    end_date: str = ""
    label: str = DEFAULT_LABEL
    sector_label: str = DEFAULT_LABEL_SECTOR
    models: List[str] = field(
        default_factory=lambda: ["ridge", "random_forest", "hist_gradient_boosting"]
    )
    use_sector_features: bool = True
    use_dynamics_features: bool = True
    use_dormant_awakening_features: bool = True
    hierarchical_training: bool = True
    awakening_config_path: str = ""
    data: DataConfig = field(default_factory=DataConfig)
