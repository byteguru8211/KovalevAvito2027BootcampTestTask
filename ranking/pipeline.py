import numpy as np
import pandas as pd

from . import config, features, metrics, model


def load_frames() -> tuple:
    return pd.read_csv(config.TRAIN_PATH), pd.read_csv(config.TEST_PATH)


def load_features(train: pd.DataFrame, test: pd.DataFrame, refresh: bool = False) -> tuple:
    cache = config.OUT_DIR / "features.pkl"
    if cache.exists() and not refresh:
        with cache.open("rb") as handle:
            return pd.read_pickle(handle)
    x_train, x_test = features.build_features(train, test)
    x_train, x_test = x_train.astype("float32"), x_test.astype("float32")
    config.OUT_DIR.mkdir(exist_ok=True)
    with cache.open("wb") as handle:
        pd.to_pickle((x_train, x_test), handle)
    return x_train, x_test


def holdout_split(train_ids: pd.DataFrame) -> np.ndarray:
    return (train_ids["day"] < train_ids["day"].max()).to_numpy()


def validate(x_train: pd.DataFrame, y_train: pd.Series, train_ids: pd.DataFrame) -> tuple:
    fit_mask = holdout_split(train_ids)
    searches = train_ids[config.GROUP_KEY]
    xs, ys, groups = model.group_frame(x_train[fit_mask], searches[fit_mask], y_train[fit_mask])

    x_val = x_train[~fit_mask]
    eval_frame = pd.DataFrame({
        config.GROUP_KEY: searches[~fit_mask].to_numpy(),
        config.ITEM_KEY: train_ids[config.ITEM_KEY][~fit_mask].to_numpy(),
        config.TARGET: y_train[~fit_mask].to_numpy(),
    })

    booster = model.fit(config.LGBM_PARAMS, xs, ys, groups, config.MAX_BOOST_ROUND)
    curve = {
        r: metrics.ndcg_at_10(eval_frame.assign(score=booster.predict(x_val, num_iteration=r)))
        for r in config.ROUND_GRID
    }
    best_round = max(curve, key=curve.get)
    baseline = metrics.ndcg_at_10(eval_frame.assign(score=x_val["pctr"].to_numpy()))
    print(f"external NDCG@10 by rounds: { {r: round(v, 4) for r, v in curve.items()} }")
    print(f"best round={best_round} NDCG@10={curve[best_round]:.4f}, pctr baseline={baseline:.4f}")
    return best_round, curve[best_round]


def run(refresh_features: bool = False, fixed_rounds: int | None = None):
    config.OUT_DIR.mkdir(exist_ok=True)
    train, test = load_frames()
    print(f"train rows: {len(train):,}, test rows: {len(test):,}")

    x_train, x_test = load_features(train, test, refresh=refresh_features)
    print(f"feature matrix: {x_train.shape[1]} columns")

    y_train = train[config.TARGET]
    if fixed_rounds is None:
        best_round, _ = validate(x_train, y_train, train)
    else:
        best_round = fixed_rounds
        print(f"using fixed rounds={best_round}")

    xs, ys, groups = model.group_frame(x_train, train[config.GROUP_KEY], y_train)
    final_model = model.fit(config.LGBM_PARAMS, xs, ys, groups, best_round)
    final_model.save_model(config.MODEL_PATH)

    submission = pd.DataFrame({
        config.GROUP_KEY: test[config.GROUP_KEY].to_numpy(),
        config.ITEM_KEY: test[config.ITEM_KEY].to_numpy(),
        "score": final_model.predict(x_test),
    })
    submission.to_csv(config.SUBMISSION_PATH, index=False, float_format="%.9g")
    print(f"submission written to {config.SUBMISSION_PATH}")
    return submission
