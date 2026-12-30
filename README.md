# ПУ2. Вибрация насоса: вторая гармоника и сетевая наводка

## Куда положить входные файлы

В папку `data/` рядом с `README.md`:

- `signals.csv` — журнал регистратора;
- `runs.csv` — паспорта прогонов;
- `reference.csv` — эталон для проверки.

## Установка зависимостей

Один раз из корня проекта:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Запуск расчёта

```
.venv\Scripts\python -m src.main
```

Скрипт заново готовит данные из `signals.csv` и `runs.csv` и создаёт в корне:

- `cleaning.csv` — журнал исправлений (ключ, поле, причина, старое и новое значение);
- `defects.csv` — число дефектов каждого типа по прогонам;
- `prepared.csv` — подготовленная таблица;
- `components.csv` — ключ, время, `velocity_mm_s`, `mean5_mm_s` и пять восстановленных рядов;
- `metrics.csv` — метрики по прогонам;
- `summary.csv` — сводка по режимам.

Графики сохраняются в `figures/`.

## Тесты

```
.venv\Scripts\python -m pytest -q
```

## Структура

- `src/prepare.py` — подготовка данных в pandas;
- `src/processing.py` — спектр, маски, восстановление, скользящее среднее;
- `src/main.py` — расчёт, таблицы, графики и дополнительное задание SciPy;
- `tests/` — pytest;
- `REPORT.md` — краткий отчёт.
