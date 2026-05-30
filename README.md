# FinReports Intelligence

RAG-система для анализа финансовой отчётности. Принимает PDF-отчёты (РСБУ/МСФО), извлекает финансовые факты, строит point-in-time признаки и отвечает на вопросы по отчётности с цитатами страниц.

## Что умеет

- Парсит PDF с текстовым слоем и сканы (OCR через Tesseract)
- Извлекает 15+ финансовых метрик: выручка, прибыль, активы, капитал, ratios
- Защита от look-ahead leakage: использует только отчёты, доступные на выбранную дату
- RAG с двухэтапным поиском: FAISS → cross-encoder reranker → GPT-4o-mini
- Веб-интерфейс с историей чата и цитатами источников

## Архитектура

```
PDF
 ├─ pdfplumber (текстовый слой)
 └─ Tesseract OCR (сканы/изображения)
        │
        ▼
   SQLite (parsed_pages, parsed_tables)
        │
   ┌────┴────┐
   │         │
   ▼         ▼
Fact       Smart
Extraction Chunker
(regex)    (line-aware + structured)
   │         │
   ▼         ▼
financial  multilingual-e5-small
_facts     (embeddings, локально)
   │         │
   ▼         ▼
features   FAISS index
_asof      (111 векторов)
.parquet        │
           FAISS top-20
                │
           mmarco cross-encoder
           (reranker, локально)
                │
           top-12 чанков
                │
           llm7.io / GPT-4o-mini
                │
           Ответ + citations
```

### Ключевые решения

**Time-aware фильтр** — единый принцип для всего проекта:
```python
# Правильно: available_from — дата публикации отчёта
allowed = facts[facts.available_from <= as_of_date]

# Неправильно: period_end — конец отчётного периода (раньше публикации)
wrong = facts[facts.period_end <= as_of_date]  # look-ahead leakage!
```

**Two-stage retrieval** — FAISS даёт scores 0.83–0.87 для всех чанков (слишком близко), cross-encoder разделяет на 9.5 vs 6.8:
```
Вопрос → e5-small → FAISS top-20 → mmarco reranker → top-12 → LLM
```

**Smart chunking** — финансовые страницы парсятся построчно в структуру:
```
[Документ: X5 | Q1 2026 | Раздел: Отчёт о финансовых результатах | Страница: 3]

Выручка [2110]: 22,837,333 | пред.: 26,173,764
Себестоимость продаж: -16,279,188 | пред.: -19,533,045
```

## Установка

```bash
git clone <repo>
cd finreports-intelligence

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Системные зависимости (Ubuntu/Debian):
```bash
sudo apt install tesseract-ocr tesseract-ocr-rus poppler-utils
```

## Конфигурация

Создай `.env` или экспортируй переменную:
```bash
export OPENAI_API_KEY="your-key"
```

По умолчанию используется [llm7.io](https://llm7.io) (бесплатный OpenAI-совместимый API). Настройки в [src/finreports/config.py](src/finreports/config.py):
```python
OPENAI_API_BASE_URL = "https://api.llm7.io/v1"
OPENAI_CHAT_MODEL   = "default"
```

## Добавление отчётов

1. Положи PDF в `data/raw/reports/`
2. Добавь запись в `data/metadata/documents.yaml`:

```yaml
documents:
  - document_id: x5_q1_2026_rsbu
    ticker: X5
    company_name: ПАО Корпоративный центр ИКС 5
    file_path: data/raw/reports/kcz-iks-5_rsbu_bo-1kv2026.pdf
    document_type: quarterly_report
    fiscal_year: 2026
    fiscal_period: Q1
    period_start: "2026-01-01"
    period_end: "2026-03-31"
    publication_date: "2026-04-30"
    available_from: "2026-04-30"   # ← дата публикации, не конец периода
    source: manual_upload
```

## Запуск pipeline

```bash
# 1. Инициализация БД
finreports init-db

# 2. Загрузка реестра документов
finreports load-registry

# 3. Парсинг PDF (text + OCR)
finreports parse-pdfs

# 4. Извлечение финансовых фактов
finreports extract-facts

# 5. Построение финансовых признаков на дату
finreports build-features --as-of-date 2026-05-30

# 6. Проверка отсутствия утечки данных
finreports check-leakage --as-of-date 2026-05-30

# 7. Построение RAG-индекса
finreports build-rag-index

# 8. Вопрос по отчётности
finreports ask \
  --ticker X5 \
  --as-of-date 2026-05-30 \
  --question "Каково финансовое положение компании?"
```

## Веб-интерфейс

```bash
export OPENAI_API_KEY="your-key"
streamlit run app/main.py
```

Открыть: http://localhost:8501

![UI](docs/ui_preview.png)

## Структура проекта

```
finreports-intelligence/
├── app/
│   └── main.py                  # Streamlit веб-интерфейс
├── data/
│   ├── metadata/
│   │   └── documents.yaml       # Реестр PDF-документов
│   ├── raw/reports/             # PDF-файлы
│   └── processed/               # Parquet-артефакты, FAISS индекс
├── src/finreports/
│   ├── config.py                # Пути, константы, настройки моделей
│   ├── models.py                # SQLAlchemy модели (6 таблиц)
│   ├── database.py              # init_db, get_session
│   ├── cli.py                   # CLI команды (typer)
│   ├── registry/
│   │   ├── load_registry.py     # YAML → SQLite
│   │   └── validate_registry.py # Валидация метаданных
│   ├── parsing/
│   │   ├── pdf_text.py          # Hybrid parser: pdfplumber + OCR
│   │   └── pdf_tables.py        # Извлечение таблиц
│   ├── extraction/
│   │   ├── metric_dictionary.py # Словарь метрик (RU + EN синонимы)
│   │   ├── extract_facts.py     # Regex-экстрактор с РСБУ-спецификой
│   │   └── validate_facts.py    # Санity-checks фактов
│   ├── timeaware/
│   │   ├── asof.py              # Фильтры available_from <= as_of_date
│   │   └── leakage_checks.py    # Проверка и демо leakage
│   ├── features/
│   │   ├── ratios.py            # 12 финансовых коэффициентов
│   │   └── build_features.py    # features_asof.parquet
│   └── rag/
│       ├── chunking.py          # Smart chunker (line-aware + structured)
│       ├── embeddings.py        # multilingual-e5-small (локально)
│       ├── vector_store.py      # FAISS IndexFlatIP
│       ├── reranker.py          # cross-encoder mmarco (локально)
│       ├── retriever.py         # Two-stage retrieval
│       ├── prompts.py           # Prompt builder с инструкциями
│       ├── answer.py            # Полный RAG pipeline
│       └── citations.py        # Парсинг [N] цитат из ответа
└── tests/
    ├── test_registry.py
    ├── test_asof.py
    └── test_citations.py
```

## Стек

| Компонент | Технология |
|---|---|
| БД | SQLite + SQLAlchemy |
| PDF парсинг | pdfplumber + pytesseract + pdf2image |
| Embeddings | `intfloat/multilingual-e5-small` |
| Vector store | FAISS (IndexFlatIP) |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| LLM | GPT-4o-mini via llm7.io |
| UI | Streamlit |
| CLI | Typer + Rich |
| Data | Pandas + Pyarrow (Parquet) |

## Известные ограничения

- OCR-шум: числа иногда слипаются с РСБУ-кодами строк (`2400 683 582` → нужно читать как `683 582`)
- Словарь метрик заточен под РСБУ; для МСФО/US GAAP нужно расширять `metric_dictionary.py`
- Reranker обучен на MS MARCO; для финансовых текстов возможна дополнительная fine-tuning
- Streamlit-сессия не персистентна: история чата сбрасывается при перезагрузке страницы
