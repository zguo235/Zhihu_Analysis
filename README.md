# Zhihu Sentiment Analysis (知乎舆情分析)

Analyze public opinion on any Zhihu question. Paste a URL, and the app scrapes all answers and comments, runs Chinese sentiment analysis, generates word clouds and summaries, and visualizes everything in an interactive dashboard.

## Quick Start

```bash
# Install
pip install -r requirements.txt
playwright install

# Set environment variables
export HF_TOKEN="your_huggingface_token"
export QWEN_TOKEN="your_dashscope_api_key"  # for LLM summarization

# Launch (or double-click start.command on macOS)
python -m uvicorn api.main:app --reload
# Open http://localhost:8000
```

Paste a Zhihu question URL (e.g. `https://www.zhihu.com/question/12345`) into the input bar and click **Analyze**.

## How It Works

1. **Scrape** — Playwright loads the Zhihu page with auth cookies, then calls the v4 API via the browser's `fetch()` to collect all answers and comments
2. **Analyze** — XLM-RoBERTa classifies each answer and comment as positive/neutral/negative; jieba segments text for word frequency analysis
3. **Summarize** — Qwen 3.6 Plus API (default), local Qwen3.5-9B via MLX (`--llm`), or TF-IDF extractive (`--no-llm`)
4. **Visualize** — ECharts dashboard with KPIs, donut charts, scatter plots, word cloud, opinion summaries, and a sortable answer table

## Dashboard

- **KPI cards** — total answers, vote-weighted positive%, unweighted positive%, total comments
- **Sentiment donuts** — answer vs comment sentiment distribution
- **Scatter plot** — votes vs sentiment (bubble size = comment count)
- **Vote range bar** — average sentiment by vote bracket (0-10, 10-50, 50+)
- **Word cloud** — top 100 Chinese words across all answers
- **Opinion summary** — key themes per sentiment group (positive/neutral/negative)
- **Top answer cards** — most positive and most negative answers with LLM-generated key points
- **Answer table** — sortable by votes, sentiment scores, time; expandable rows with full text

## CLI Usage

```bash
# Scrape a question
python -m scraper.fetch_answers "https://www.zhihu.com/question/<id>"

# Analyze with Qwen API summarization (default)
python -m analysis.run data/question_<id>.json

# Analyze with local MLX LLM
python -m analysis.run data/question_<id>.json --llm

# Analyze without LLM (TF-IDF only)
python -m analysis.run data/question_<id>.json --no-llm

# Test on a few answers
python -m analysis.run data/question_<id>.json -n 3
```

## Requirements

- Python 3.11+
- macOS with Apple Silicon (for MPS acceleration and MLX)
- Zhihu auth cookies in `zhihu_cookies.tsv`
- `HF_TOKEN` for HuggingFace model downloads
- `QWEN_TOKEN` for Qwen API summarization (optional)

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Scraping | Playwright + Zhihu v4 API |
| Sentiment | XLM-RoBERTa (twitter-xlm-roberta-base-sentiment-multilingual) |
| Summarization | Qwen 3.6 Plus API / Qwen3.5-9B MLX / TF-IDF |
| Word Segmentation | jieba |
| Backend | FastAPI |
| Frontend | ECharts 5 + echarts-wordcloud (single HTML, no build step) |
