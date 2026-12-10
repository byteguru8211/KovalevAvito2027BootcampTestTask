import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config

TOKEN_RE = re.compile(r"[\wё]+", re.UNICODE)
HIDDEN_MARKER = "[скрыто]"


def tokenize(text):
    if not isinstance(text, str):
        return frozenset()
    return frozenset(TOKEN_RE.findall(text.lower()))


def token_overlap_features(data: pd.DataFrame) -> pd.DataFrame:
    query_cache = {value: tokenize(value) for value in data["query"].dropna().unique()}
    title_cache = {value: tokenize(value) for value in data["title"].dropna().unique()}
    queries = [query_cache.get(value, frozenset()) for value in data["query"]]
    titles = [title_cache.get(value, frozenset()) for value in data["title"]]

    coverage, jaccard, contained = [], [], []
    for q_tokens, t_tokens in zip(queries, titles):
        shared = len(q_tokens & t_tokens)
        coverage.append(shared / len(q_tokens) if q_tokens else 0.0)
        union = len(q_tokens | t_tokens)
        jaccard.append(shared / union if union else 0.0)
        contained.append(float(bool(q_tokens) and q_tokens <= t_tokens))

    return pd.DataFrame({
        "q_coverage": np.float32(coverage),
        "q_jaccard": np.float32(jaccard),
        "q_contained": np.float32(contained),
        "q_token_count": np.float32([len(tokens) for tokens in queries]),
        "t_token_count": np.float32([len(tokens) for tokens in titles]),
        "title_has_hidden": data["title"].str.contains(HIDDEN_MARKER, regex=False, na=False).to_numpy(np.float32),
    }, index=data.index)


def tfidf_cosine(data: pd.DataFrame, analyzer: str, ngram_range, max_features: int) -> np.ndarray:
    queries = data["query"].fillna("").astype(str)
    titles = data["title"].fillna("").astype(str)
    vectorizer = TfidfVectorizer(
        analyzer=analyzer, ngram_range=ngram_range, max_features=max_features,
        min_df=5, sublinear_tf=True, dtype=np.float32,
    )
    query_matrix = vectorizer.fit_transform(queries)
    title_matrix = vectorizer.transform(titles)
    cosine = np.asarray(query_matrix.multiply(title_matrix).sum(axis=1)).ravel()
    return cosine.astype(np.float32)


def text_features(data: pd.DataFrame) -> pd.DataFrame:
    feats = token_overlap_features(data)
    feats["cos_word"] = tfidf_cosine(data, "word", (1, 1), 150_000)
    feats["cos_char"] = tfidf_cosine(data, "char_wb", (3, 5), 200_000)
    feats["relevance"] = (feats["cos_word"] + feats["cos_char"]) * 0.5
    return feats


def numeric_features(data: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "log_price": np.log1p(data["price"]).astype(np.float32),
        "log_age": np.log1p(data["item_age_days"]).astype(np.float32),
        "log_views_7d": np.log1p(data["user_views_7d"]).astype(np.float32),
        "log_item_views_7d": np.log1p(data["user_item_views_7d"]).astype(np.float32),
        "logcat_view_share_direct": data["user_logcat_views_7d"] / data["user_views_7d"],
        "log_item_hours_since_view": np.log1p(data["user_item_hours_since_view"]).astype(np.float32),
        "log_logcat_hours_since_view": np.log1p(data["user_logcat_hours_since_view"]).astype(np.float32),
        "log_median_view_price": np.log1p(data["user_logcat_median_view_price_7d"]).astype(np.float32),
        "item_seen_by_user": (data["user_item_views_7d"].fillna(0) > 0).astype(np.float32),
        "no_user_history": (data["user_history_present"].fillna(1) == 0).astype(np.float32),
    }, index=data.index)


def search_features(data: pd.DataFrame) -> pd.DataFrame:
    grouped = data.groupby(config.GROUP_KEY, sort=False)
    feats = pd.DataFrame(index=data.index)
    feats["search_size"] = grouped[config.ITEM_KEY].transform("size").astype(np.float32)

    for column in ("pctr", "relevance", "log_price"):
        values = data[column]
        feats[f"{column}_rank_pct"] = values.groupby(data[config.GROUP_KEY]).rank(pct=True).astype(np.float32)
        feats[f"{column}_vs_search_max"] = (values - grouped[column].transform("max")).astype(np.float32)
        std = grouped[column].transform("std").fillna(1.0)
        feats[f"{column}_search_zscore"] = ((values - grouped[column].transform("mean")) / std).astype(np.float32)

    feats["price_vs_search_min"] = (data["log_price"] - grouped["log_price"].transform("min")).astype(np.float32)
    return feats


def market_features(data: pd.DataFrame) -> pd.DataFrame:
    category_stats = data.groupby("category")["log_price"].agg(["median", "std"])
    feats = data[["category"]].merge(category_stats, on="category", how="left")
    feats["price_vs_category_median"] = (data["log_price"] - feats["median"]).astype(np.float32)
    feats["price_category_zscore"] = ((data["log_price"] - feats["median"]) / feats["std"].fillna(1.0)).astype(np.float32)
    return feats[["price_vs_category_median", "price_category_zscore"]]


def build_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple:
    data = pd.concat([train.drop(columns=[config.TARGET], errors="ignore"), test], ignore_index=True)
    data["query"] = data["query"].str.strip()
    data["title"] = data["title"].str.strip()

    text = text_features(data)
    numeric = numeric_features(data)
    data = data.assign(relevance=text["relevance"], log_price=numeric["log_price"])

    feats = pd.concat([
        data[config.RAW_NUMERIC],
        text,
        numeric,
        search_features(data),
        market_features(data),
    ], axis=1).loc[:, lambda frame: ~frame.columns.duplicated()]

    split = len(train)
    return feats.iloc[:split], feats.iloc[split:]
