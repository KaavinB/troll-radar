"""Load training rows by date and fit the model. Everything chosen on September lives here."""

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb

from trollradar.features import FEATURES
from trollradar.training.build import JUNK_WITHIN, OUT
from trollradar.training.download import ROOT, to_epoch

MODEL_PATH = ROOT / "data" / "model.json"

# First day included, first day not included.
TRAIN = ("2025-11-01", "2026-08-30")
VALIDATE = ("2026-09-01", "2026-09-29")
TEST = ("2026-10-01", "2026-10-29")


@dataclass(frozen=True)
class Settings:
    features: tuple[str, ...] = FEATURES
    trees: int = 500
    depth: int = 6
    learning_rate: float = 0.1


# Page age and page edit count helped by only 0.004 on September, and keeping them would mean
# storing both for every article in the live system.
NOT_WORTH_IT = ("page_age_days", "page_earlier_edits")
CHOSEN = Settings(features=tuple(f for f in FEATURES if f not in NOT_WORTH_IT), depth=8)


def load(period: tuple[str, str], features: tuple[str, ...] = FEATURES) -> pd.DataFrame:
    first, last = (to_epoch(f"{day} 00:00:00") for day in period)
    columns = ", ".join(("rev_id", "page_id", '"at"', "junk", "seconds_up", *features))
    return duckdb.sql(f"""
        select {columns} from read_parquet('{OUT}/*/*.parquet', hive_partitioning = false)
        where "at" >= {first} and "at" < {last}
        order by rev_id
    """).df()


def check_answers_known(train: pd.DataFrame, scored: pd.DataFrame) -> None:
    """Every training answer must have been settled before the first edit we score."""
    if train["at"].max() + JUNK_WITHIN > scored["at"].min():
        raise ValueError("training data ends too close to the edits being scored")


def fit(train: pd.DataFrame, settings: Settings = CHOSEN) -> xgb.Booster:
    data = xgb.QuantileDMatrix(
        train[list(settings.features)], label=train["junk"].astype("int8"), max_bin=256
    )
    return xgb.train(
        {
            "objective": "binary:logistic",
            "max_depth": settings.depth,
            "learning_rate": settings.learning_rate,
            "min_child_weight": 20,
            "subsample": 0.7,
            "colsample_bytree": 0.7,
            "nthread": 8,
            "seed": 0,
        },
        data,
        num_boost_round=settings.trees,
    )


def risk(model: xgb.Booster, rows: pd.DataFrame) -> np.ndarray:
    return model.inplace_predict(rows[model.feature_names])
