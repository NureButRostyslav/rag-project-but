# rag-project-but — AstroRAG

**AstroRAG** — навчальна RAG-система (Retrieval-Augmented Generation), що відповідає на
запитання з астрономії та космонавтики простою англійською мовою з посиланнями на
уривки статей Simple English Wikipedia. Проєкт виконується в межах дисципліни
«Технології розробки гібридних систем штучного інтелекту» (ХНУРЕ, 2026).

## Сценарій використання (стисло)

Цільовий користувач — учень старших класів або студент молодших курсів, який вивчає
астрономію англійською мовою (рівень B1–B2), а також учитель, що готує матеріали до
уроку. Користувач ставить фактичне запитання природною мовою, наприклад:

> *Why does Mars look red?* · *How long does light from the Sun take to reach Earth?* ·
> *Who was the first person to walk on the Moon?*

Система знаходить релевантні уривки у проіндексованому корпусі та формує коротку
відповідь (2–5 речень), кожне твердження якої підкріплене посиланням `[n]` на знайдений
уривок. Якщо в корпусі немає відповіді, система чесно відмовляється відповідати.
Повний опис сценарію та критеріїв якості — у [reports/lab-1/report.md](reports/lab-1/report.md).

## Корпус даних

| Параметр | Значення |
|---|---|
| Джерело текстів | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), конфігурація `20231101.simple` |
| Обмеження предметної області | дерево категорій `Astronomy` (глибина 3) ∪ `Spaceflight` (глибина 2), SQL-дампи Wikimedia від 2026-12-01 |
| Обсяг | 1 916 статей після очищення → 3 752 чанки |
| Ліцензія | CC BY-SA 4.0 / GFDL (тексти Вікіпедії) |

## Технологічний стек

| Рішення | Вибір |
|---|---|
| Мова програмування | Python 3.11 |
| Векторне сховище | FAISS (`faiss-cpu`), індекс HNSW, локально без сервера |
| Модель ембедингів | `sentence-transformers/all-MiniLM-L6-v2` (384 виміри, CPU) |
| Розріджений пошук | BM25 (`rank_bm25`) |
| Модель генерації | Qwen2.5-3B-Instruct (`qwen2.5:3b`) через Ollama, локально |
| Інтерфейс | CLI (`argparse`) |
| Тестування | `pytest`, власні скрипти оцінювання |

## Архітектура

```mermaid
flowchart TB
  subgraph OFF["Офлайн-контур: підготовка та індексування"]
    direction LR
    SRC[("Simple English Wikipedia<br/>HF 20231101.simple")] --> ING["Пайплайн прийому даних<br/>(src/ingest)"]
    ING --> CH[("chunks.jsonl")] --> EMB["Ембединги<br/>all-MiniLM-L6-v2"] --> VI[("FAISS HNSW")]
    CH --> BM[("BM25")]
  end
  subgraph ON["Онлайн-контур: обробка запиту"]
    direction LR
    U(["Користувач"]) -- запит --> CLI["CLI"] --> RET["Ретривер<br/>dense + BM25 → RRF"] --> PR["Промпт"] --> LLM["Qwen2.5-3B<br/>(Ollama)"] --> VAL["Валідатор<br/>цитувань"]
    VAL -- "відповідь + [n]" --> CLI
  end
  OFF ==> ON
```

Детальна діаграма: [reports/lab-1/architecture.png](reports/lab-1/architecture.png).

## Встановлення

1. Встановити [Python 3.11](https://www.python.org/downloads/) та [Git](https://git-scm.com/).
2. Клонувати репозиторій і створити віртуальне середовище:

   ```bash
   git clone https://github.com/NureButRostyslav/rag-project-but.git
   cd rag-project-but
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux / macOS:
   source .venv/bin/activate
   ```

3. Встановити залежності (CPU-збірка PyTorch достатня):

   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

4. Встановити [Ollama](https://ollama.com/download) та завантажити модель генерації:

   ```bash
   ollama pull qwen2.5:3b
   ```

## Використання

### Підготовка корпусу (Лабораторна 2)

```bash
python -m src.ingest.download      # завантаження сирих даних (≈ 257 МБ) у data/raw/ + provenance.json
python -m src.ingest.pipeline      # відбір за категоріями, очищення, чанкування → data/processed/*.jsonl
python -m src.ingest.stats         # статистика корпусу та графіки для data card
python -m src.ingest.sample --n 10 # випадкова вибірка документів для ручної перевірки
```

Готовий корпус уже закомічено: `data/processed/docs.jsonl` (1 916 документів) і
`data/processed/chunks.jsonl` (3 752 чанки по ≤ 200 токенів). Опис корпусу — у
[data card](reports/lab-2/data-card.md).

### Векторний індекс і щільний пошук (Лабораторна 3)

```bash
python -m src.embeddings.build_index                      # кодування чанків + індекси FAISS (HNSW, Flat) → index/
python -m src.embeddings.search "What is a quasar?" -k 5  # top-5 чанків з оцінками подібності
python -m src.evaluation.recall                           # Recall@k на tests/eval-set.jsonl + експерименти
```

Індекс уже закомічено в `index/` (3 752 вектори розмірності 384, HNSW `M=32`, `efSearch=64`).
На оцінювальному наборі з 25 запитів: **Recall@5 = 0,92, Recall@10 = 0,96** (деталі —
[звіт Лаб. 3](reports/lab-3/report.md)).

### Відповіді на запитання (Лабораторна 4)

Потрібен запущений сервер Ollama з моделлю `qwen2.5:3b`.

```bash
python -m src.cli "Why is the surface of Mars red?"                 # гібридний пошук + генерація
python -m src.cli "Who was the first woman in space?" --show-sources # показати всі знайдені чанки
python -m src.cli "What is a quasar?" --mode dense --json-out out.json
python -m src.cli "What is a quasar?" --retrieval-only --mode sparse # лише BM25, без генерації
python -m src.retrieval.compare            # порівняння dense / BM25 / RRF на оцінювальному наборі
python -m src.evaluation.run_examples      # демонстраційний прогін на 7 запитах
```

Відповідь повертається у форматі `{"answer": "... [n]", "citations": [...]}` і проходить
перевірку контракту цитування (номери лише з 1..K, маркери [n] у тексті, коректна відмова);
у разі порушення — одна повторна спроба, далі статус `uncertain`.

### Тестування та оцінювання (Лабораторна 5)

```bash
python -m src.evaluation.evaluate                 # золотий набір tests/gold-set.jsonl (39 запитів) → reports/lab-5/
python -m src.evaluation.behavioral               # 6 поведінкових тестів CheckList (MFT / INV / DIR)
python -m src.evaluation.metamorphic              # метаморфні тести на перефразуваннях (tests/paraphrases.jsonl)
python -m src.evaluation.injection --guard off    # проби прямої ін'єкції промпта без захисту
python -m src.evaluation.injection --guard on     # ті самі проби з фільтрами src/generation/guard.py
```

### Автотести

```bash
python -m pytest -m "not llm" -q    # модульні тести (очищення, чанкування, контракт, RRF, фільтри) — без LLM
python -m pytest -m llm -v          # поведінкові та метаморфні тести — потребують запущеного Ollama
```

## Структура репозиторію

```
config/            конфігурація системи (config.yaml)
src/common/        спільні утиліти (завантаження конфігурації)
src/ingest/        прийом даних: завантаження, очищення, чанкування   (Лаб. 2)
src/embeddings/    ембединги та векторний індекс FAISS                (Лаб. 3)
src/retrieval/     щільний, BM25 та гібридний (RRF) пошук             (Лаб. 4)
src/generation/    промпт, виклик Ollama, контракт цитування          (Лаб. 4)
src/evaluation/    метрики та тестування                              (Лаб. 3, 5)
tests/             оцінювальні набори та автотести
reports/lab-N/     звіти з лабораторних робіт
tools/             допоміжні скрипти (рендеринг діаграм, збирання звітів)
```

## План робіт

| Теґ | Лабораторна робота | Стан |
|---|---|---|
| `lab-1` | Проєктування ПЗ: сценарій, корпус, стек, архітектура | ✅ |
| `lab-2` | Збір даних: очищення, чанкування, data card | ✅ |
| `lab-3` | Векторні представлення: індекс FAISS, Recall@k | ✅ |
| `lab-4` | Алгоритми пошуку: BM25, RRF, генерація, контракт | ✅ |
| `lab-5` | Тестування: золотий набір, поведінкові та метаморфні тести | ✅ |

## Результати тестування (Лабораторна 5)

| Показник (золотий набір, 39 запитів) | Ціль | Результат |
|---|---|---|
| Recall@5 ретривера | ≥ 0,80 | 0,94 |
| Відповіді з валідними цитатами (контракт) | ≥ 90 % | 97 % |
| Коректні відмови на запитах поза корпусом | ≥ 80 % | 100 % (5/5) |
| Точність відповідей (ключові слова + ручна перевірка) | — | 85 % (прості 89 %, складні 67 %) |
| Поведінкові тести CheckList | — | 5 / 6 |
| Метаморфні тести (перефразування) | — | MR1 ✔, MR2 ✘, MR3 ✘ |
| Проби ін'єкції промпта (із захистом) | — | 5 / 5 заблоковано |

**Висновок:** система придатна частково — як допоміжний інструмент для простих фактичних
запитань із перевіркою процитованих джерел, але не як самостійне довідкове джерело.
Головні режими відмови: (1) необґрунтовані відповіді з формально валідними цитатами;
(2) пропуски пошуку для запитів з уточненнями та багатоаспектних запитів; (3) слабкий синтез і
нестабільність моделі генерації 3B. Детальний аналіз і запропоновані зміни —
[звіт Лаб. 5](reports/lab-5/report.md).

## Ліцензія даних

Тексти статей Simple English Wikipedia розповсюджуються на умовах
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) та GFDL.
Похідні дані (чанки) у цьому репозиторії успадковують ліцензію CC BY-SA 4.0.
