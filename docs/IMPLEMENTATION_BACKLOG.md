# AI Sales Request Classifier — Implementation Backlog

**Версия:** 1.1 · **Дата:** 01.12.2026 · решения D1–D8 приняты · **Основа:** [`FINAL_PRODUCT_ARCHITECTURE.md`](FINAL_PRODUCT_ARCHITECTURE.md) (ссылки вида §N — на разделы этого документа)
**Базовый коммит:** `db073d4`

## Правила для всех задач

1. Не изменять: `models/classifier.joblib`, `data/training_v2_synthetic.csv`, `src/evaluate_final.py` (40 кейсов), `src/evaluate_holdout.py` и `src/evaluate_stress.py` (CASES), `reports/*.json`, опубликованные метрики в `README.md` и `reports/*.md`. Проверка в каждом PR: `git diff --stat origin/main -- models data/training_v2_synthetic.csv src/evaluate_final.py src/evaluate_holdout.py src/evaluate_stress.py reports/` — пусто.
2. Не править `src/priority.py` и `src/confidence_gate.py`: это задокументированные версии v1. Новое поведение — в `classifier_core/`.
3. Не подбирать параметры gate или правил по frozen final (40) и по 200 реальным репликам.
4. Все новые тексты в тестах — синтетические, помечены `synthetic: true`.
5. Все 49 существующих тестов продолжают проходить на Python 3.11 и 3.13.
6. В публичный репозиторий не попадают реальные тексты, имена внутренних сервисов, пути и переменные CRM-инфраструктуры.

Обозначение размера: S ≤ 0,5 дня, M ≈ 1 день, L ≈ 2 дня (оценка [Г]).

---

## P0 — обязательно для работающего продукта

### P0-0. Зафиксировать состояние сдачи Capstone
| | |
|---|---|
| Результат | Ветка `product/v1` от `db073d4` (решение D1); тег `capstone-submission-db073d4` по желанию автора; вся работа P0–P1 идёт в этой ветке |
| Файлы | — (git) |
| Зависимости | Решение D1 принято 01.12.2026 |
| Приёмка | `git rev-list -n1 capstone-submission-db073d4` = `db073d4…`; ZIP в комплекте совпадает с тегом |
| Тест | Ручная проверка; CI на ветке зелёный без изменений кода |
| Размер | S |

### P0-1. Каркас пакета и конфигурация
| | |
|---|---|
| Результат | `classifier_core/` с `config.py`; `config/product.yaml` (model, gate, rules, history, api, limits); env-переопределения `CLASSIFIER_CONFIG`, `CLASSIFIER_API_KEY`, `CLASSIFIER_DB_PATH`; новые зависимости с фиксированными версиями в `requirements.txt`; `.gitignore` += `*.db`, `*.sqlite` |
| Файлы | `classifier_core/__init__.py`, `classifier_core/config.py`, `config/product.yaml`, `requirements.txt`, `.gitignore` |
| Зависимости | P0-0 |
| Приёмка | `load_config()` возвращает типизированный объект; неизвестный ключ или неверный тип → понятная ошибка с именем ключа |
| Тест | `tests/product/test_config.py`: дефолты, env-переопределение, ошибка валидации |
| Размер | S |

### P0-2. Схемы данных
| | |
|---|---|
| Результат | pydantic v2 модели `ClassifyRequest`, `ClassifyResponse`, `Category`, `Priority`, `Decision`, `Explanation`, `ModelInfo`, `ReviewRequest`, `HistoryRecord`, `ErrorResponse` строго по §7 |
| Файлы | `classifier_core/schemas.py` |
| Зависимости | P0-1 |
| Приёмка | Валидация `text` 1…2000 после trim, `external_id` ≤ 64 по шаблону, `channel` enum, `action` enum |
| Тест | `tests/product/test_schemas.py`: 10+ параметризованных валидных/невалидных случаев |
| Размер | S |

### P0-3. Model Registry с fingerprint
| | |
|---|---|
| Результат | Загрузка модели по пути из конфига; вычисление SHA-256; **prediction fingerprint** = SHA-256 от `round(predict_proba, 6)` на текстах holdout+stress (импорт CASES без изменения файлов); сравнение с эталоном `models/MODEL_CARD.json`; `ModelInfo{model_id, path, sha256, fingerprint, fingerprint_ok, sklearn_version, classes, data:"synthetic"}`; кэш модели в процессе |
| Файлы | `classifier_core/model_registry.py`, `models/MODEL_CARD.json` (в Git; без бинаря; `model_id = outpeer-capstone-classifier-v1`, эталонный fingerprint, источник — `build_training_v2` + `train`, ссылки на метрики) , `.gitignore` (исключение `!models/MODEL_CARD.json`) |
| Зависимости | P0-1 |
| Приёмка | Демо-модель из `Run Demo.bat` на 3.11 и 3.13 даёт одинаковый fingerprint (SHA может отличаться); подменённая модель → `fingerprint_ok=false`; отсутствие файла → понятная ошибка |
| Тест | `tests/product/test_model_registry.py` (обучает демо-модель во `tmp_path` через `src.train`, сверяет fingerprint; подмена модели на Dummy → false) |
| Размер | M |

### P0-4. ML Engine
| | |
|---|---|
| Результат | `predict(text) → MlResult{probs: dict, top1, top2, p1, p2, margin, known_tokens, model_top1}`; модель получает исходный текст после `strip` (без `ё→е`, §8) |
| Файлы | `classifier_core/ml_engine.py` |
| Зависимости | P0-3 |
| Приёмка | Для «Привет» `known_tokens = 0`, `model_top1 = technical_question`, `p1 ≈ 0,284`; для текстов stress результат `top1` совпадает с `model.predict` |
| Тест | `tests/product/test_ml_engine.py` |
| Размер | S |

### P0-5. Rules Engine v2
| | |
|---|---|
| Результат | Уровни `CRITICAL / HIGH / MEDIUM / LOW`; правила из `config/rules_v2.yaml` (группы: `critical`, `urgent`, `deferred`, `manager_required`, `negation`); нормализация `lower`, `ё→е`, пробелы; словоформы через корни-регулярки (`срочн\w*`, `останов\w*`, `не работа\w*`, `авари\w*`, `сломал\w*`, `пациент\w*` и т.п.); результат `RulesResult{level, label, rules_fired:[{id, group, match}], conflict, manager_required}`; `rules_version: v1` вызывает `src.priority.assess_priority` для совместимости |
| Файлы | `classifier_core/rules_engine.py`, `config/rules_v2.yaml` |
| Зависимости | P0-1 |
| Приёмка | Все 6 тестов `tests/test_priority.py` проходят и через v2 (те же уровни, где они определены в v1); «остановилось производство» → CRITICAL; «срочная помощь» → HIGH; «пока изучаем, но срочно» → HIGH и `conflict=true`; «претензия», «тендер» → `manager_required=true` |
| Тест | `tests/product/test_rules_engine.py` (≥ 25 параметризованных случаев, включая отрицания «не срочно», «не очень срочно») |
| Размер | M |

### P0-6. Decision Gate v1
| | |
|---|---|
| Результат | `decide(ml, rules, cfg) → Decision{status, review_required, reasons[], suggested_action, show_second}` по таблице §9.2; `AUTO` недостижим при `auto_enabled=false`; `review_required` всегда `true` в v1 |
| Файлы | `classifier_core/gate.py` |
| Зависимости | P0-4, P0-5 |
| Приёмка | Нулевой вектор → `UNKNOWN`; CRITICAL → `NEEDS_REVIEW` с причиной `critical_priority`; ни одна комбинация входов не даёт `AUTO` |
| Тест | `tests/product/test_gate.py`: таблица решений (≥ 15 строк) + hypothesis-подобный перебор сетки p1/margin/known_tokens (без внешней библиотеки) |
| Размер | M |

### P0-7. Объяснение решения
| | |
|---|---|
| Результат | Топ-3 признака по вкладу `tfidf_value × coef[top1]` с положительным знаком; текстовое пояснение; для `UNKNOWN` — «В тексте нет слов, известных модели» |
| Файлы | `classifier_core/explain.py` |
| Зависимости | P0-4 |
| Приёмка | Для «Прошу направить коммерческое предложение…» среди топ-3 есть «коммерческое предложение» или «коммерческое» |
| Тест | `tests/product/test_explain.py` |
| Размер | S |

### P0-8. Маскирование ПДн
| | |
|---|---|
| Результат | `redact(text) → (masked, counts)`: телефоны KZ/RU форматов, e-mail, 12-значные ИИН/БИН, 16-значные номера карт; SHA-256 исходного текста |
| Файлы | `classifier_core/redaction.py` |
| Зависимости | P0-1 |
| Приёмка | Синтетические примеры `+7 701 123 45 67`, `8(727)1234567`, `test@example.com`, `123456789012` маскируются; обычные числа (кол-во, артикулы ≤ 10 цифр) не трогаются |
| Тест | `tests/product/test_redaction.py` (≥ 15 случаев) |
| Размер | S |

### P0-9. Request History (SQLite)
| | |
|---|---|
| Результат | Таблица `classifications` (request_id, created_at, channel, external_id, text_sha256, text_len, text_masked NULL, text_raw NULL, model_*, rules_*, decision_*, final_category, final_priority, review_action, reviewer, reviewed_at, comment, model_id, rules_version, gate_version); индексы по `created_at`, `decision_status`; миграция при старте `CREATE TABLE IF NOT EXISTS` + `schema_version`; методы `save`, `get`, `list(status, limit, offset)`, `review` |
| Файлы | `classifier_core/history.py` |
| Зависимости | P0-2, P0-8 |
| Приёмка | По умолчанию `text_masked` и `text_raw` = NULL (D5); повторное ревью → `AlreadyReviewed`; БД в `tmp_path` в тестах |
| Тест | `tests/product/test_history.py` |
| Размер | M |

### P0-10. Service (оркестрация)
| | |
|---|---|
| Результат | `ClassifierService.classify(req) → ClassifyResponse`, `review(id, req)`, `list`, `get`, `model_info()`; один экземпляр на процесс |
| Файлы | `classifier_core/service.py` |
| Зависимости | P0-3…P0-9 |
| Приёмка | Ответ полностью соответствует §7.1; ручные тесты автора T1–T3 дают ожидания §16 п.3 архитектуры |
| Тест | `tests/product/test_service.py` |
| Размер | M |

### P0-11. Backend API
| | |
|---|---|
| Результат | `api/main.py` (FastAPI): маршруты §7.2, ошибки §7.3, `X-API-Key` с `hmac.compare_digest`, лимит тела 16 КБ, загрузка модели в `lifespan`, логирование без текста, OpenAPI |
| Файлы | `api/__init__.py`, `api/main.py`, `api/errors.py` |
| Зависимости | P0-10 |
| Приёмка | Все коды ошибок §7.3 воспроизводимы; `/ready` = 503 при несовпадении fingerprint; без ключа в конфиге сервер отказывается слушать не-`127.0.0.1` |
| Тест | `tests/product/test_api_contract.py` (TestClient), `tests/product/openapi_snapshot.json` + тест сравнения схемы |
| Размер | L |

### P0-12. Streamlit UI поверх ядра
| | |
|---|---|
| Результат | `app/streamlit_app.py` переписан: `st.cache_resource` для сервиса; карточка результата (статус цветом: UNKNOWN серый, NEEDS_REVIEW жёлтый, SUGGESTED синий; CRITICAL красная плашка); категория + альтернатива; уверенность с подписью «не откалибрована»; приоритет + сработавшие правила; «почему» (топ-слова); блок действий менеджера (подтвердить / исправить / вне темы); вкладка «История» (последние 50, фильтр по статусу); вкладка «О модели» (model_id, fingerprint, ограничения, ссылки на метрики); прежние предупреждения о синтетике сохранены |
| Файлы | `app/streamlit_app.py`, при необходимости `app/components.py` |
| Зависимости | P0-10 |
| Приёмка | UI не импортирует `joblib` и `src.priority` напрямую; сценарии T1–T3 отображаются по §16 п.3–5 |
| Тест | `tests/product/test_streamlit_app.py` на `streamlit.testing.v1.AppTest`: ввод T1–T3, пустой ввод, ревью, история; `tests/test_streamlit_smoke.py` проходит |
| Размер | L |

### P0-13. Запуск без переобучения и без сети
| | |
|---|---|
| Результат | `scripts/setup_windows.bat` (venv, install, build CSV, train demo, запись fingerprint), `scripts/run_demo.bat` (только streamlit; при отсутствии модели — сообщение «запустите setup»), `scripts/run_api.bat`; `Run Demo.bat` не изменяется до решения D1 |
| Файлы | `scripts/*.bat`, `README.md` (новый раздел «Продукт», старые разделы и метрики не трогать) |
| Зависимости | P0-3, P0-11, P0-12 |
| Приёмка | Второй запуск `run_demo.bat` с отключённой сетью открывает страницу; `setup` не трогает `models/classifier.joblib` |
| Тест | Ручной чек-лист в PR на Windows + `tests/product/test_scripts_static.py` (скрипты не содержат `--overwrite` и путей `models\classifier.joblib`) |
| Размер | S |

### P0-14. Продуктовые сценарии и CI
| | |
|---|---|
| Результат | `tests/fixtures/product_scenarios.yaml` (≥ 30 синтетических сценариев по §13: ожидаемые `status`, `priority.level`, опционально `category`); тест изоляции от frozen final/holdout/stress по тексту и по нормализованному тексту без цифр; шаг CI `python -m pytest -q tests/product` |
| Файлы | `tests/fixtures/product_scenarios.yaml`, `tests/product/test_scenarios.py`, `tests/product/test_scenarios_isolation.py`, `.github/workflows/python-tests.yml` (только добавление шага) |
| Зависимости | P0-10 |
| Приёмка | CI зелёный на 3.11 и 3.13; существующие шаги workflow не изменены |
| Тест | сами тесты |
| Размер | M |

### P0-15. Проверка неизменности опубликованного
| | |
|---|---|
| Результат | Тест, что `reports/*.json` и CASES в `src/evaluate_final.py`, `src/evaluate_holdout.py`, `src/evaluate_stress.py` имеют записанные SHA-256 |
| Файлы | `tests/product/test_frozen_assets_unchanged.py`, `tests/product/frozen_hashes.json` |
| Зависимости | P0-0 |
| Приёмка | Любая правка этих файлов роняет CI |
| Тест | сам тест |
| Размер | S |

---

## P1 — для качественной демонстрации

### P1-1. Расчёт параметров gate на OOF
| | |
|---|---|
| Результат | `src/evaluate_gate.py` (новый, исследовательский): на template-held-out OOF обучающих данных считает распределение `margin`, `known_tokens`, coverage и точность по статусам для сетки параметров; выбирает значения по заранее записанному правилу (например, точность внутри `SUGGESTED` ≥ точности всех + 0,15 при coverage ≥ 10 %); пишет `reports/gate_v1_calibration.json`; диагностически считает долю статусов на 200 реальных репликах **без** подбора (только агрегаты, только у автора локально) |
| Файлы | `src/evaluate_gate.py`, `reports/gate_v1_calibration.json`, `config/product.yaml` |
| Зависимости | P0-6 |
| Приёмка | Правило выбора записано в файле **до** запуска; frozen final не загружается (тест проверяет отсутствие импорта `evaluate_final`) |
| Тест | `tests/product/test_gate_calibration.py`: детерминизм JSON, отсутствие final в источниках |
| Размер | M |

### P1-2. Документ интеграции с CRM
| | |
|---|---|
| Результат | `docs/CRM_INTEGRATION_GUIDE.md`: поток §11.3, `curl`-примеры, маппинг полей, обработка 4xx/5xx/таймаутов (CRM показывает «классификатор недоступен» и продолжает работу), идемпотентность; без имён внутренних сервисов |
| Файлы | `docs/CRM_INTEGRATION_GUIDE.md` |
| Зависимости | P0-11 |
| Приёмка | Все примеры выполняются против локального API (скрипт `scripts/crm_contract_demo.py`) |
| Тест | `tests/product/test_crm_contract_demo.py` вызывает скрипт с TestClient |
| Размер | S |

### P1-3. Идемпотентность по external_id
| | |
|---|---|
| Результат | Повтор `POST /v1/classify` с тем же `external_id` и тем же `text_sha256` в течение 24 ч возвращает ту же запись (`200`, заголовок `Idempotent-Replay: true`) |
| Файлы | `classifier_core/history.py`, `classifier_core/service.py`, `api/main.py` |
| Зависимости | P0-9, P0-11 |
| Приёмка | Две одинаковые отправки → одна запись в БД |
| Тест | `tests/product/test_idempotency.py` |
| Размер | S |

### P1-4. Retention и очистка истории
| | |
|---|---|
| Результат | `history.retention_days` в конфиге; команда `python -m classifier_core.history purge`; кнопка «Очистить демо-историю» в UI |
| Файлы | `classifier_core/history.py`, `app/streamlit_app.py` |
| Зависимости | P0-9 |
| Приёмка | Записи старше N дней удаляются; счётчик удалённых в выводе |
| Тест | `tests/product/test_history_retention.py` |
| Размер | S |

### P1-5. Демо-набор для защиты
| | |
|---|---|
| Результат | Кнопки «Пример» в UI с 6 подготовленными синтетическими текстами (по одному на класс + вне темы + критичный), подписаны «синтетический пример» |
| Файлы | `app/streamlit_app.py`, `tests/fixtures/product_scenarios.yaml` (переиспользование) |
| Зависимости | P0-12, P0-14 |
| Приёмка | Каждый пример даёт ожидаемый статус из фикстуры |
| Тест | AppTest-сценарий нажатия всех кнопок |
| Размер | S |

### P1-6. Makefile / кроссплатформенный запуск
| | |
|---|---|
| Результат | `Makefile` с целями `setup`, `demo`, `api`, `test`, `test-product`; раздел README |
| Файлы | `Makefile`, `README.md` |
| Зависимости | P0-13 |
| Приёмка | `make test` на Linux проходит |
| Тест | CI-шаг `make test-product` (опционально) |
| Размер | S |

### P1-7. Структурное логирование
| | |
|---|---|
| Результат | JSON-логи: `request_id`, `channel`, `text_len`, `status`, `priority`, `model_id`, `duration_ms`; без текста |
| Файлы | `classifier_core/logging.py`, `api/main.py` |
| Зависимости | P0-11 |
| Приёмка | В логах теста отсутствует любая подстрока входного текста длиной > 5 символов |
| Тест | `tests/product/test_logging_no_text.py` (caplog) |
| Размер | S |

### P1-8. Синхронизация документации
| | |
|---|---|
| Результат | README: раздел «Продукт v1» (что делает, чего не делает, ограничения); ссылка на этот backlog; `RUBRIC_ALIGNMENT.md` не меняется до сдачи |
| Файлы | `README.md`, `docs/*` |
| Зависимости | P0-* |
| Приёмка | Нет новых числовых утверждений о качестве без ссылки на JSON |
| Тест | `tests/product/test_docs_claims.py`: запрещённые фразы («production-ready», «откалиброван», «проверено на реальных клиентах») отсутствуют в `docs/`, `app/`, `api/` |
| Размер | S |

---

## P2 — дальнейшее развитие (после сдачи Capstone)

| ID | Результат | Файлы/модули | Зависимости | Критерий приёмки | Тест |
|---|---|---|---|---|---|
| P2-1 | **Модель v2 как отдельный эксперимент**: протокол (`docs/MODEL_V2_PROTOCOL.md`) до сбора данных; реальные обезличенные тексты с ручной проверкой разметки человеком; класс `other`; split по чатам; новый замороженный тест; калибровка (`CalibratedClassifierCV`) | `src/v2/*`, `models/v2/` (вне Git), `reports/v2/*` | Решение D7, разрешение на данные | Метрики v2 публикуются отдельно; v1 и её метрики не меняются; продукт переключается конфигом `model.id` | `tests/v2/*`, сравнение v1/v2 на одном новом тесте |
| P2-2 | Режим `AUTO` для класса, где v2 покажет точность ≥ согласованного порога на новом тесте | `classifier_core/gate.py`, конфиг | P2-1 | Включается только флагом и только для перечисленных классов | `test_gate.py` расширение |
| P2-3 | Мульти-интент (несколько меток) | `classifier_core/ml_engine.py`, схемы `categories[]` | P2-1 | Обратная совместимость API v1 (`category` остаётся) | contract-тест v1 + v1.1 |
| P2-4 | Лемматизация (pymorphy3) только в модели v2 | `src/v2/*` | P2-1 | Не применяется к модели v1 | тест, что v1 fingerprint не изменился |
| P2-5 | Перевод QA-интеграции CRM с прямой загрузки joblib на вызов API | вне этого репозитория | D8, P1-2 | Приёмка через основной CRM UI | e2e в QA-контуре CRM |
| P2-6 | Dockerfile + compose (api + volume для БД) | `Dockerfile`, `docker-compose.yml` | P0-11 | `docker compose up` → `/ready` 200 | CI build job |
| P2-7 | Аутентификация пользователей UI и роли (менеджер/админ) | `app/`, `api/` | P0-12 | Ревью записывается от аутентифицированного пользователя | API + AppTest |
| P2-8 | Rate limiting и метрики (Prometheus `/metrics`) | `api/` | P0-11 | 429 при превышении | contract-тест |
| P2-9 | Экспорт отревьюенных записей в CSV для будущей разметки (только маскированный текст, по решению автора) | `classifier_core/history.py` | P0-9, решение D5 | Экспорт без `text_raw` | `test_history_export.py` |
| P2-10 | Мониторинг дрейфа: доля `UNKNOWN`, распределение категорий по неделям | `classifier_core/history.py`, UI | P0-9 | График в UI | unit-тест агрегатов |

---

## Граф зависимостей (P0)

```text
P0-0 ─► P0-1 ─┬─► P0-2 ─┐
              ├─► P0-3 ─► P0-4 ─┬─► P0-6 ─┐
              ├─► P0-5 ─────────┘         │
              ├─► P0-8 ─► P0-9 ───────────┤
              │          P0-4 ─► P0-7 ────┤
              │                           ▼
              │                         P0-10 ─┬─► P0-11 ─┐
              │                                ├─► P0-12 ─┼─► P0-13
              │                                └─► P0-14  │
P0-0 ─► P0-15                                              ▼
                                                         (P1)
```

## Определение готовности (Definition of Done) для каждой задачи

1. Код и тесты в одном PR в ветку `product/v1`.
2. `python -m pytest -q` зелёный локально и в CI (3.11, 3.13).
3. Проверка правила 1 (frozen-пути) пустая; P0-15 зелёный.
4. Новые тексты синтетические и помечены.
5. Документация обновлена в том же PR, без новых непроверенных числовых утверждений.
