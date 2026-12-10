import numpy as np
import pandas as pd

from . import config


def dcg(frame: pd.DataFrame, gain_col: str) -> pd.Series:
    positions = frame.groupby(config.GROUP_KEY, sort=False).cumcount().to_numpy()
    keep = positions < config.CUTOFF
    discount = 1.0 / np.log2(positions[keep] + 2.0)
    gains = frame[gain_col].to_numpy()[keep] * discount
    group_keys = frame[config.GROUP_KEY].to_numpy()[keep]
    return pd.Series(gains, index=group_keys).groupby(level=0).sum()


def ndcg_at_10(query: pd.DataFrame, score_col: str = "score") -> float:
    columns = list(dict.fromkeys([config.GROUP_KEY, config.ITEM_KEY, config.TARGET, score_col]))
    frame = query[columns].copy()
    good = (frame.groupby(config.GROUP_KEY)[config.TARGET].transform("max") > 0).to_numpy()
    frame = frame[good]

    ranked = frame.sort_values([config.GROUP_KEY, score_col, config.ITEM_KEY], ascending=[True, False, True])
    ideal = frame.sort_values([config.GROUP_KEY, config.TARGET, config.ITEM_KEY], ascending=[True, False, True])

    dcg_scores = dcg(ranked, config.TARGET)
    idcg_scores = dcg(ideal, config.TARGET)
    return float((dcg_scores / idcg_scores).mean())
