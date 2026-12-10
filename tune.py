import numpy as np
import pandas as pd
import lightgbm as lgb

from ranking import config, metrics, model

ROUNDS = config.ROUND_GRID


def load_holdout():
    with (config.OUT_DIR / "features.pkl").open("rb") as handle:
        x_train, x_test = pd.read_pickle(handle)
    train = pd.read_csv(config.TRAIN_PATH)
    y = train[config.TARGET]
    searches = train[config.GROUP_KEY]
    fit_mask = (train["day"] < train["day"].max()).to_numpy()
    eval_frame = pd.DataFrame({
        config.GROUP_KEY: searches[~fit_mask].to_numpy(),
        config.ITEM_KEY: train[config.ITEM_KEY][~fit_mask].to_numpy(),
        config.TARGET: y[~fit_mask].to_numpy(),
    })
    return x_train, y, searches, fit_mask, eval_frame


def eval_ndcg(eval_frame, x_val, scores):
    return metrics.ndcg_at_10(eval_frame.assign(score=scores))


def tune_ranker(x_train, y, searches, fit_mask, eval_frame, override):
    params = {**config.LGBM_PARAMS, **override}
    xs, ys, groups = model.group_frame(x_train[fit_mask], searches[fit_mask], y[fit_mask])
    booster = model.fit(params, xs, ys, groups, config.MAX_BOOST_ROUND)
    x_val = x_train[~fit_mask]
    curve = {r: eval_ndcg(eval_frame, x_val, booster.predict(x_val, num_iteration=r)) for r in ROUNDS}
    return booster, curve


def tune_value(x_train, y, fit_mask, eval_frame):
    x_val = x_train[~fit_mask]
    p = {
        "objective": "binary", "learning_rate": 0.05, "num_leaves": 63,
        "min_data_in_leaf": 1000, "feature_fraction": 0.7, "bagging_fraction": 0.8,
        "bagging_freq": 1, "lambda_l2": 15.0, "n_jobs": -1, "verbose": -1,
    }
    ds_open = lgb.Dataset(x_train[fit_mask], label=(y[fit_mask] > 0).to_numpy().astype(int))
    ds_contact = lgb.Dataset(x_train[fit_mask], label=(y[fit_mask] == 3).to_numpy().astype(int))
    m_open = lgb.train(p, ds_open, num_boost_round=4000, callbacks=[lgb.log_evaluation(0)])
    m_contact = lgb.train(p, ds_contact, num_boost_round=4000, callbacks=[lgb.log_evaluation(0)])
    curve = {}
    best = {}
    for r in [1000, 2000, 4000]:
        expected = m_open.predict(x_val, num_iteration=r) + 2 * m_contact.predict(x_val, num_iteration=r)
        curve[r] = eval_ndcg(eval_frame, x_val, expected)
        best[r] = expected
    return best, curve


def main():
    x_train, y, searches, fit_mask, eval_frame = load_holdout()
    x_val = x_train[~fit_mask]
    print("pctr baseline:", round(eval_ndcg(eval_frame, x_val, x_val["pctr"].to_numpy())), flush=True)

    ranker_preds = {}
    for name, override in {
        "base": {},
        "trunc15": {"lambdarank_truncation_level": 15},
        "leaves63_lr0.003": {"num_leaves": 63, "learning_rate": 0.003},
        "ff0.6_md2000": {"feature_fraction": 0.6, "min_data_in_leaf": 2000},
    }.items():
        booster, curve = tune_ranker(x_train, y, searches, fit_mask, eval_frame, override)
        best = max(curve, key=curve.get)
        ranker_preds[name] = pd.Series(booster.predict(x_val, num_iteration=best)).rank(pct=True).to_numpy()
        print(f"RANKER {name}:", {r: round(v, 4) for r, v in curve.items()}, flush=True)

    best_value, vcurve = tune_value(x_train, y, fit_mask, eval_frame)
    print("VALUE model:", {r: round(v, 4) for r, v in vcurve.items()}, flush=True)

    best_round = max(vcurve, key=vcurve.get)
    value_rank = pd.Series(best_value[best_round]).rank(pct=True).to_numpy()

    for name, rpred in ranker_preds.items():
        for w in [0.25, 0.5]:
            blend = (1 - w) * rpred + w * value_rank
            print(f"BLEND {name} + value w={w}: {eval_ndcg(eval_frame, x_val, blend):.4f}", flush=True)


if __name__ == "__main__":
    main()
