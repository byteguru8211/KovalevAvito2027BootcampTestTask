# Признаки (48 колонок)

Все признаки получены из входных колонок; `target` не используется нигде,
включая статистики.

## Сырые числовые (16)

`pctr`, `price`, `item_age_days`, `category`, `location_id`, `day`,
`user_known`, `user_history_present`, `user_views_7d`, `user_item_views_7d`,
`user_logcat_views_7d`, `user_item_hours_since_view`,
`user_logcat_view_share_7d`, `user_logcat_hours_since_view`,
`user_logcat_median_view_price_7d`, `price_vs_user_logcat_median_7d`.

## Текстовая релевантность query/title (8)

| Признак | Смысл |
|---|---|
| `q_coverage` | доля токенов запроса, встречающихся в заголовке |
| `q_jaccard` | Jaccard множеств токенов |
| `q_contained` | 1, если запрос целиком покрыт заголовком |
| `q_token_count`, `t_token_count` | длины в токенах |
| `title_has_hidden` | маркер `[скрыто]` в заголовке |
| `cos_word` | косинус TF-IDF (слова, max_features=150k, min_df=5, sublinear) |
| `cos_char` | косинус TF-IDF (char_wb 3–5, 200k) — ловит морфологию русского языка |
| `relevance` | среднее `cos_word` и `cos_char` |

## Производные числовые (10)

Логи цен, возраста, счётчиков и давности просмотров; доля просмотров категории
у пользователя; `item_seen_by_user` (смотрел ли это объявление за 7 дней);
`no_user_history`.

## Внутри выдач (search_id), 11

Для `pctr`, `relevance`, `log_price`: ранг по перцентили в выдаче, отставание от
максимума выдачи, z-score в выдаче. Плюс `search_size` (число показов в выдаче) и
`price_vs_search_min`.

Эти признаки — самые важные для модели: ранжирование оценивается внутри выдачи,
и относительные сигналы («этот товар дешевле всех в выдаче») переводятся прямо в
порядок, а не в абсолютные значения.

## Рыночные (2)

`price_vs_category_median`, `price_category_zscore` — лог-цена относительно
медианы/разброса цен категории (статистики по train+test).

## Важность (gain, lr=0.005, 2500 деревьев)

| Место | Признак |
|---|---|
| 1 | `pctr_search_zscore` |
| 2 | `relevance_search_zscore` |
| 3 | `pctr` |
| 4 | `pctr_vs_search_max` |
| 5 | `price_vs_user_logcat_median_7d` |
| 6 | `user_item_hours_since_view` |
| 7 | `pctr_rank_pct` |
| 8 | `user_item_views_7d` |
| 9 | `log_price_search_zscore` |
| 10 | `relevance_rank_pct` |

Вывод: сила решения — комбинация «pctr + текстовая релевантность, нормализованные
внутри выдачи», а не отдельные абсолютные признаки.
