# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Web application for analyzing sentiment on Zhihu (知乎) discussion threads. Given a Zhihu question URL, the app scrapes all answers and comments, runs Chinese sentiment analysis, generates summaries and word clouds, and visualizes results in an interactive dashboard.

## Tech Stack

- **Scraping**: Playwright — loads Zhihu page with auth cookies, then calls the v4 API (`/api/v4/questions/{id}/answers`) via the browser's `fetch()` to bypass `x-zse-96` signature requirements
- **Backend**: FastAPI — serves API endpoints and the frontend HTML
- **Sentiment Analysis**: `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` (XLM-RoBERTa) via HuggingFace Transformers — 3-class output (positive/neutral/negative), runs on MPS (Apple Silicon)
- **Summarization**: Three modes:
  - Default: Qwen 3.6 Plus API via DashScope (`QWEN_TOKEN` env var required)
  - `--llm`: Qwen3.5-9B-4bit via MLX (`mlx-lm`) — local abstractive summaries on Apple Silicon
  - `--no-llm`: TF-IDF extractive (jieba + scikit-learn) — picks top sentences per sentiment group
- **Word Cloud**: jieba for Chinese word segmentation + echarts-wordcloud for rendering
- **Frontend**: Single-page HTML with ECharts 5 + echarts-wordcloud (CDN) — no build step
- **Auth**: Cookies loaded from `zhihu_cookies.tsv` (browser-exported TSV format)

## Architecture

```
zhihu_anal/
├── scraper/
│   ├── cookies.py          # Parse zhihu_cookies.tsv → Playwright cookie format
│   └── fetch_answers.py    # Fetch answers + comments via Zhihu v4 API
├── analysis/
│   ├── clean.py            # HTML stripping, emoji handling, paragraph splitting
│   ├── sentiment.py        # XLM-RoBERTa model wrapper (3-class, batched)
│   ├── summarize.py        # Word frequencies (jieba), extractive summary (TF-IDF), LLM summary (Qwen API / MLX)
│   ├── pipeline.py         # Orchestration: clean → analyze → summarize → save
│   └── run.py              # CLI entry point
├── api/
│   └── main.py             # FastAPI app (serves dashboard + API + SSE pipeline)
├── frontend/
│   └── index.html          # Dashboard (ECharts + echarts-wordcloud, inline CSS/JS)
├── data/                   # Scraped JSON + analysis results (gitignored)
├── start.command           # Double-click to launch (macOS)
└── zhihu_cookies.tsv       # Auth cookies for Zhihu access
```

## Key Design Decisions

- Scraper uses Playwright to load the page, then calls Zhihu's undocumented v4 API directly via browser `fetch()` — this lets the browser handle the `x-zse-96` signature natively
- Comments are fetched per-answer via `/api/v4/answers/{id}/root_comments` with pagination
- Cached data: scraper skips comment fetching for answers already in `data/question_{id}.json`; the `/api/run` endpoint skips scraping/analysis if cached files exist
- Long answers are split into paragraph chunks (max 400 chars) at Chinese sentence boundaries before sentiment analysis, then mean-aggregated
- Summary stats include both unweighted and vote-weighted sentiment averages; weighting uses `max(1, log(voteup + 1))` to dampen outliers
- The sentiment model is loaded once at FastAPI startup (via lifespan) to avoid reload cost per request
- LLM summarization generates per-answer key points for top positive/negative answers and group opinion summaries
- `HF_TOKEN` env var should be set for authenticated HuggingFace model downloads
- `QWEN_TOKEN` env var required for Qwen API summarization (default mode)

## Development Commands

```bash
# Install dependencies
pip install -r requirements.txt
playwright install

# Run the web app
python -m uvicorn api.main:app --reload
# Then open http://localhost:8000

# Run sentiment analysis CLI
python -m analysis.run data/question_<id>.json              # Qwen API summaries (default)
python -m analysis.run data/question_<id>.json --llm        # local MLX summaries (Qwen3.5-9B)
python -m analysis.run data/question_<id>.json --no-llm     # TF-IDF extractive only
python -m analysis.run data/question_<id>.json -n 3         # test on 3 answers

# Run scraper standalone
python -m scraper.fetch_answers "https://www.zhihu.com/question/<id>"

# Force re-scrape/re-analyze (delete cached files)
rm data/question_<id>.json      # re-scrape
rm data/analysis_<id>.json      # re-analyze
```

## Data Flow

1. **Scrape** → `data/question_{id}.json` (answers + comments, raw)
2. **Analyze** → `data/analysis_{id}.json` (cleaned text + sentiment scores + word frequencies + summaries)
3. **Visualize** → Dashboard reads from `/api/analysis/{id}` endpoint

## Dashboard Sections

1. KPI cards (total answers, weighted/unweighted positive%, total comments)
2. Sentiment donut charts (answers vs comments)
3. Scatter plot (votes vs sentiment) + bar chart (sentiment by vote range)
4. Word cloud (top 100 Chinese words via jieba segmentation)
5. Opinion summary (3 columns: positive/neutral/negative — extractive or LLM-generated)
6. Top positive/negative answer cards (with key points summary, expandable full text)
7. Sortable answer table (with pos/neu/neg scores, expandable rows)
