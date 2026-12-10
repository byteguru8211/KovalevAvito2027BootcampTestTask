# Архитектура решения

## Общая схема

```
train.csv.gz ─┐
              ├─► features.build_features ─► artifacts/features.pkl (кеш)
test.csv.gz ──┘                                   │
                                                  ▼
                       pipeline.validate (дни 0–3 → день 4, внешняя NDCG@10)
                                                  │ best_round
                                                  ▼
                       pipeline.run: обучение на всём train ─► booster
                                                  │
                                                  ▼
                       predict(test) ─► submission.csv ─► pack_submission.py ─► submission-top10.txt
```

## Модули

| Модуль | Ответственность |
|---|---|
| [ranking/config.py](../ranking/config.py) | Пути (env-переопределяемые: `AVITO_DATA_DIR`, `AVITO_OUT_DIR`, `AVITO_SUBMISSION_PATH`), список сырых колонок, гиперпараметры LightGBM, сетка чисел деревьев |
| [ranking/features.py](../ranking/features.py) | Инженерия признаков; единая функция `build_features(train, test) -> (x_train, x_test)` |
| [ranking/model.py](../ranking/model.py) | `group_frame` — сортировка строк по выдачам и подсчёт размеров групп; `fit` — обёртка `lgb.train` |
| [ranking/metrics.py](../ranking/metrics.py) | `ndcg_at_10` — воспроизведение метрики проверяющей системы, включая tie-break по `item_id` |
| [ranking/pipeline.py](../ranking/pipeline.py) | Кеш признаков, временная валидация, выбор числа деревьев, финальное обучение, запись ответа |
| `run.py` | Точка входа: `--rounds N` (пропуск валидации), `--refresh-features` |
| `scripts/pack_submission.py` | Упаковка `submission.csv` в текстовый ответ (скрипт из материалов задачи) |
| `tune.py` | Сравнение конфигураций LambdaMART по внешней метрике |
| `blend_check.py` | Проверка ансамбля с моделью ожидаемого веса |

## Ключевые контракты

**Группировка списков.** LambdaMART требует, чтобы строки одной выдачи шли подряд,
а `group` содержал размеры групп. `model.group_frame` делает это через
`factorize` + `argsort(kind="stable")`: порядок строк внутри выдачи и между
разными запусками не меняется, что делает обучение детерминированным.

**Признаки считаются по train и test совместно.** Все статистики (TF-IDF,
медианы цен категорий, групповые ранги) строятся только из входных колонок,
`target` не участвует — утечки нет. Разрез на train/test — по позиции после
`concat`, поэтому индексы выравниваются.

**Метрика.** `metrics.ndcg_at_10(frame, score_col)` сортирует внутри каждой
`search_id` по `(-score, item_id)`, берёт первые 10 позиций, считает
`sum(target / log2(pos + 2))` и делит на идеал; усредняет по выдачам с
`target.max() > 0`. Реализация сверена с наивной построчной — совпадает.

## Поток данных в pipeline

1. `load_frames` читает оба датасета.
2. `load_features` берёт `artifacts/features.pkl` или строит признаки (48 колонок,
   float32) и кеширует.
3. `validate` делит по дням (обучение: все дни, кроме последнего; контроль:
   последний день), обучает бустер с запасом деревьев и выбирает `best_round`
   максимумом внешней NDCG@10 по сетке `ROUND_GRID`.
4. Финальная модель обучается на всех днях с `best_round`, сохраняется в
   `artifacts/ranker.txt`, предсказывает test и пишет `submission.csv`.
