# Классификация изображений Fashion-MNIST

Учебный проект (вариант 4): сравнение SimpleCNN и ResNet18 (transfer learning),
веб-сервис FastAPI с загрузкой PNG/JPG.

## Результаты (тест)

| Метрика | Значение |
|---|---|
| Лучшая конфигурация | SimpleCNN, lr=1e-3, dropout=0.3, batch=64 |
| Accuracy | 0.929 |
| F1-macro | 0.929 |

ResNet18 с замороженным backbone (вход 64×64) набрал ~0.77 F1 — на мелкой
grayscale-сетке Fashion-MNIST компактная CNN оказывается сильнее. Числа —
из `reports/test_metrics.json` и `reports/comparison.csv`.

## Быстрый старт

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
# для тестов и пересборки ноутбука/презентации:
pip install -r requirements-dev.txt
```

Fashion-MNIST скачается при первом запуске. Готовая модель:
`artifacts/best_model.pth`. Переобучение сетки с нуля (на CPU — несколько часов,
лимит 45 эпох с ранней остановкой):

```bash
python scripts/train_all.py
```

Сервис:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Интерфейс: http://127.0.0.1:8000  
Примеры: `data/samples/`  
Swagger: http://127.0.0.1:8000/docs

## Эндпоинты

| Метод | Путь | Описание |
|---|---|---|
| GET | `/` | HTML-интерфейс |
| POST | `/predict` | одно изображение → класс + вероятности; поле формы `invert` (`auto`/`true`/`false`) |
| POST | `/predict/batch` | пакет изображений (инверсия всегда в режиме `auto`, без поля `invert`) |
| GET | `/model/info` | архитектура и метрики |

## Исследование

- `notebooks/01_research.ipynb` — локальный прогон
- `notebooks/01_research_colab.ipynb` — версия для Google Colab
- `reports/comparison.csv` — сравнение конфигураций
- `reports/tuning.csv` — вся сетка экспериментов (6 конфигураций)
- `reports/chosen_config.json` — победитель (читает сервис)
- `reports/test_metrics.json` — метрики теста
- `reports/error_analysis.json` — разбор ошибок

```bash
python scripts/build_notebook.py
python scripts/run_notebook.py --notebook notebooks/01_research.ipynb
python scripts/build_colab_notebook.py
```

## Тесты и проверки

```bash
python -m pytest tests/ -q
python scripts/verify.py
python scripts/check_deliverables.py
```

Скриншоты интерфейса для презентации снимаются автоматически с живого сервиса:

```bash
py -3 -m playwright install chromium   # один раз
uvicorn app.main:app --host 127.0.0.1 --port 8000   # в отдельном окне
python scripts/capture_ui.py
```

## Данные

Fashion-MNIST (Zalando Research, MIT). После первого запуска файлы лежат
в `data/fashion_mnist/`. Манифест и SHA-256: `data/manifest.csv`.

## Презентация

`presentation.pptx` (11 слайдов):

```bash
python scripts/build_presentation.py
```
