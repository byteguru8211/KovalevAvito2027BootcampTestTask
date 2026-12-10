import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config


def group_frame(x: pd.DataFrame, groups: pd.Series, y: pd.Series):
    codes, _ = pd.factorize(groups.to_numpy(), sort=False)
    order = np.argsort(codes, kind="stable")
    return x.iloc[order], y.iloc[order], np.bincount(codes[order])


def fit(params: dict, x: pd.DataFrame, y: pd.Series, groups: np.ndarray, num_round: int):
    dataset = lgb.Dataset(x, label=y.to_numpy(), group=groups)
    return lgb.train(params, dataset, num_boost_round=num_round,
                     callbacks=[lgb.log_evaluation(0)])
