# AI Sales ML Capstone — Outpeer.kz

> Публичная копия рабочего репозитория (снимок `main` @ `516b4f6`, 01.12.2026) без истории коммитов. Код, данные, тесты и отчёты совпадают; в отчётах о CRM-демо обезличены служебные детали инфраструктуры (имена сервисов, внутренние пути, идентификаторы деплоя).

**Тема:** ML-классификация и приоритизация клиентских запросов в медицинской торгово-производственной компании.

## Текущий результат (синтетические данные)

- Четыре класса: цена, технический вопрос, доставка, сервис.
- Обучающий набор v2: **294 синтетических запроса**.
- TF-IDF + Logistic Regression; DummyClassifier для baseline; Logistic Regression и LinearSVC сравниваются с 3-fold CV и отдельным development split.
- Внутренний split: Macro-F1 **0.892**, DummyClassifier **0.102** (N=74). Оценка оптимистична: split идёт по строкам, и 30 из 74 тестовых строк отличаются от строки train только числом (шаблонная утечка, см. `reports/EVALUATION_PROTOCOL.md`, §2.1).
- Template-held-out CV (диагностика, только обучающие данные): Macro-F1 **0.665 ± 0.098** (4 фолда × 5 seed, 85 шаблонов). Шаблон целиком в одном фолде.
- Диагностический holdout: Macro-F1 **0.719**, 9 ошибок (N=32); ранее просмотрен, не является независимым тестом.
- Замороженный финальный синтетический тест: Macro-F1 **0.622**, accuracy **0.625**, 15 ошибок (N=40); не проверен на реальных клиентах.
- Stress suite (N=24, **диагностика; набор просматривался в ходе разработки**): v2 Macro-F1 **0.875**, accuracy 0.875, 3 ошибки; историческое значение v1 — Macro-F1 **0.755**, accuracy 0.750. Не является независимой оценкой.
- **Реальные сообщения (диагностика, 01.12.2026):** 200 обезличенных входящих реплик из WhatsApp ТезФарм, разметка ИИ-аннотатором в два независимых прохода (κ = 0.874), человеком не верифицирована. В 4 класса попадают 37 %; Macro-F1 по 3 классам (N = 72) **0.324** (95 % ДИ 0.22–0.43) при базовой 0.238; ни одна реплика не достигла уверенности 0.72. Тексты в репозиторий не входят; см. `reports/REAL_WORLD_VALIDATION.md`.
- Уверенность модели (max `predict_proba`) не откалибрована и сжата: на формулировках, которых нет в обучении, медиана около 0.34, максимум 0.66. Пороги 0.72 (QA Sandbox) и 0.80 (`src/confidence_gate.py`) не пропускают ни одного нового запроса, поэтому каждый результат проверяет менеджер (`reports/confidence_analysis.json`).
- Приоритизация реализована **правилами**, а не обученной ML-моделью.
- Основная live-демонстрация: локальный Streamlit (`app/streamlit_app.py`, `Run Demo.bat`), воспроизводимый из этого репозитория. Дополнительно — интерфейс «Песочница» в TezPharm CRM с изолированным QA backend, только после успешной приёмки; приёмка пока не пройдена.

## Демонстрация в TezPharm CRM

Дополнительная (необязательная) демонстрация — существующая страница «Песочница» основной CRM TezPharm; показывается только после успешной приёмки через основной CRM UI. Запрос проходит по цепочке CRM UI → server-side QA bridge → отдельный QA backend → замороженный Capstone classifier. Модель включена только для `ENV=qa` и `channel=sandbox`; Production ML inference и внешняя доставка отключены. Подробные runtime evidence и ограничения: [reports/CRM_INTEGRATION_EVIDENCE.md](reports/CRM_INTEGRATION_EVIDENCE.md).

Streamlit — основной интерфейс live-демонстрации на защите. CRM Sandbox не заменяет его и не используется, пока приёмка не пройдена.

## Business Understanding

Бизнес-контекст, заинтересованные стороны, определения классов, обзор существующих подходов, требования, метрики успеха, ограничения и источники исследования описаны в [reports/BUSINESS_UNDERSTANDING.md](reports/BUSINESS_UNDERSTANDING.md).

## Запуск на Windows без PowerShell

Дважды щёлкните `Run Demo.bat` в Проводнике. При первом запуске файл создаст `.venv`, установит закреплённые зависимости, сформирует отдельный synthetic demo dataset, обучит модель в `models/demo/` и запустит Streamlit. Финальные локальные артефакты и frozen test не перезаписываются.

## Воспроизведение (Python 3.11+)

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.build_training_v2 --output data/demo_training_v2_synthetic.csv
python -m src.compare_models --csv data/demo_training_v2_synthetic.csv  # GridSearchCV внутри train-partition; сравнение на отдельном dev split
python -m src.evaluate_grouped_cv --csv data/demo_training_v2_synthetic.csv  # template-held-out CV, только обучающие данные
python -m src.eda --csv data/demo_training_v2_synthetic.csv --output-dir reports/eda-demo
python -m src.eda_hypotheses --csv data/demo_training_v2_synthetic.csv --output reports/eda-demo/hypothesis_tests.json  # проверка гипотез EDA
python -m src.evaluate_confidence --csv data/demo_training_v2_synthetic.csv --output reports/eda-demo/confidence_analysis.json  # пороги уверенности, без финального теста
python -m src.train data/demo_training_v2_synthetic.csv --output-dir models/demo --demo
python -m streamlit run app/streamlit_app.py
```

Проверено 01.12.2026 в чистом venv (Python 3.11 и 3.13; scikit-learn 1.9.1): demo-набор совпадает побайтно (SHA-256 `0ae86d05…4636`, 294 строки), повторное обучение в том же окружении даёт побайтно тот же `classifier.joblib`, internal 0.892, holdout 0.719, stress v2 0.875, template-held-out 0.665 ± 0.098. Эти значения закреплены тестом `tests/test_recorded_metrics.py`, а CI сверяет `reports/*.json` со свежим запуском. SHA-256 файла `classifier.joblib` зависит от окружения (Python/numpy): на 3.11 и 3.13 хэши разные, а `predict_proba` на holdout и stress совпадает точно (разница 0.0). Поэтому происхождение модели сверяйте по предсказаниям, а не только по хэшу.

**Безопасность воспроизведения:** команды выше создают отдельный демонстрационный набор в `data/demo_training_v2_synthetic.csv`, EDA в `reports/eda-demo/` и модель в `models/demo/`. Они не перезаписывают замороженный обучающий набор, сохранённую финальную модель и отчёт финальной оценки. Streamlit сначала использует `models/demo/classifier.joblib`, если он существует; иначе — локальную `models/classifier.joblib`.

**Важно:** `python -m src.evaluate_final` уже выполнялся для зафиксированной версии. Не запускайте его повторно ради улучшения результата и не используйте финальные 40 примеров для настройки. Не обучайте demo-модель в каталоге `models/` по умолчанию. Код это блокирует: `src.train` не перезапишет `models/classifier.joblib`, `src.build_training_v2` — `data/training_v2_synthetic.csv`, а `src.evaluate_holdout` и `src.evaluate_stress` — уже существующий отчёт, пока не передан явный флаг `--overwrite`.

## Отчеты и артефакты

- `reports/BUSINESS_UNDERSTANDING.md` — бизнес-контекст и обзор подходов.
- `reports/DEFENSE_OUTLINE.md` — 10-минутный план защиты.
- `reports/EVALUATION_PROTOCOL.md` — зафиксированные результаты и правила оценки.
- `reports/NEXT_VALIDATION.md` — статус готовности и оставшиеся шаги.
- `data/demo_synthetic.csv` — публичный пример синтетических данных (240 строк, 4 класса).
- `reports/eda/summary.json` и `reports/eda/class_counts.csv` — EDA evidence for the synthetic training v2 dataset.
- `reports/eda/hypothesis_tests.json`, `reports/eda/*.png` — проверка гипотез EDA (Kruskal-Wallis, хи-квадрат) и графики; только синтетические данные.
- `reports/RUBRIC_ALIGNMENT.md` — evidence mapped to the official Outpeer Capstone rubric.
- `reports/MODEL_COMPARISON.md` — development-only GridSearchCV comparison of Logistic Regression and LinearSVC.
- `reports/model_comparison.json` — GridSearchCV и сравнение LR/LinearSVC только на development split; финальный тест не используется.
- `reports/template_heldout_cv.json` — template-held-out CV на обучающих данных (диагностика шаблонной утечки); сохранённая модель не меняется.
- `reports/confidence_analysis.json` — покрытие и точность при порогах уверенности 0.50 / 0.72 / 0.80 (OOF по шаблонам, holdout, stress; финальный тест не используется).
- `reports/REAL_WORLD_VALIDATION.md`, `reports/real_world_validation.json` — диагностика замороженной модели на 200 реальных обезличенных сообщениях (только агрегаты; `src/evaluate_real_world.py`).
- `FINAL_TECHNICAL_AUDIT.md` — финальный технический аудит 01.12.2026: проверки, исправления, остаточные риски.

Локальные артефакты автора (каталог `models/` исключён из Git, в репозитории их нет):
- `models/classifier.joblib` — замороженная модель;
- `models/metrics.json` — внутренний split;
- `models/holdout_metrics.json` — диагностический набор;
- `models/final_synthetic_metrics.json` — сохранённая финальная синтетическая оценка (значения перенесены в `reports/EVALUATION_PROTOCOL.md`);
- `models/stress_metrics.json` — стресс-проверка (диагностика; набор просматривался в ходе разработки).

## CI

GitHub Actions запускает pytest на Python 3.11 и 3.13 для push и pull request в `main`. Workflow запускает только автоматические тесты; он не запускает финальную оценку и не изменяет frozen test set.

## Ограничения и безопасность

Все публичные обучающие и тестовые тексты — синтетические. Нет доказательств качества на реальных обращениях, калибровки вероятностей, экономического эффекта или обученной ML-модели приоритета. Для следующего этапа нужны разрешённые обезличенные обращения, согласованная ручная разметка, разделение по клиентам/диалогам и новая внешняя оценка. В текущем CSV нет идентификаторов диалогов/клиентов, поэтому group-aware split по клиентам/диалогам для этого набора не подтверждён и не заявляется. Отдельно выполнена диагностическая группировка по шаблону генератора (`src/evaluate_grouped_cv.py`); это не замена разделения по клиентам.

Не публиковать персональные данные, БИНы клиентов, секреты и переписки. Нет Production ML inference, обработки реальных клиентских обращений моделью или автоматической доставки сообщений. CRM UI используется только как вход в изолированную QA Sandbox; QA Outbox delivery отключён. Интеграция не подтверждает качество модели на реальном клиентском потоке. Загружать joblib только из доверенных источников.
