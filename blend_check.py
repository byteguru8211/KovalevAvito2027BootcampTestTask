import numpy as np
import pandas as pd
import lightgbm as lgb

from ranking import config, metrics, model

VALUE_PARAMS = {
    "objective": "binary", "learning_rate": 0.05, "num_leaves": 63,
    "min_data_in_leaf": 1000, "feature_fraction": 0.7, "bagging_fraction": 0.8,
    "bagging_freq": 1, "lambda_l2": 15.0, "seed": 0, "n_jobs": -1, "verbose": -1,
}


def predict_value(x_fit, y_fit, x_other, rounds):
    m_open = lgb.train(VALUE_PARAMS, lgb.Dataset(x_fit, label=(y_fit > 0).to_numpy(np.int8)), num_boost_round=rounds)
    m_contact = lgb.train(VALUE_PARAMS, lgb.Dataset(x_fit, label=(y_fit == 3).to_numpy(np.int8)), num_boost_round=rounds)
    return m_open.predict(x_other) + 2 * m_contact.predict(x_other)


def main():
    with (config.OUT_DIR / "features.pkl").open("rb") as handle:
        x_train, x_test = pd.read_pickle(handle)
    train = pd.read_csv(config.TRAIN_PATH)
    y = train[config.TARGET]
    searches = train[config.GROUP_KEY]
    fit_mask = (train["day"] < train["day"].max()).to_numpy()
    x_val = x_train[~fit_mask]
    eval_frame = pd.DataFrame({
        config.GROUP_KEY: searches[~fit_mask].to_numpy(),
        config.ITEM_KEY: train[config.ITEM_KEY][~fit_mask].to_numpy(),
        config.TARGET: y[~fit_mask].to_numpy(),
    })

    xs, ys, groups = model.group_frame(x_train[fit_mask], searches[fit_mask], y[fit_mask])
    ranker = model.fit(config.LGBM_PARAMS, xs, ys, groups, config.MAX_BOOST_ROUND)
    rank_pct = pd.Series(ranker.predict(x_val)).rank(pct=True).to_numpy()
    print(f"ranker: {metrics.ndcg_at_10(eval_frame.assign(score=rank_pct)):.4f}", flush=True)

    value_results = []
    for rounds in [1500, 3000]:
        value_pred = predict_value(x_train[fit_mask], y[fit_mask], x_val, rounds)
        score = metrics.ndcg_at_10(eval_frame.assign(score=value_pred))
        print(f"value r={rounds}: {score:.4f}", flush=True)
        value_results.append((rounds, score, value_pred))

    best_value = max(value_results, key=lambda item: item[1])[2]
    value_pct = pd.Series(best_value).rank(pct=True).to_numpy()
    for w in [0.1, 0.2, 0.3, 0.5]:
        blend = (1 - w) * rank_pct + w * value_pct
        print(f"blend w={w}: {metrics.ndcg_at_10(eval_frame.assign(score=blend)):.4f}", flush=True)


if __name__ == "__main__":
    main()
