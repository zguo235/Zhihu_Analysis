"""FastAPI app serving the Zhihu sentiment analysis dashboard."""

import asyncio
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from analysis.sentiment import SentimentAnalyzer

DATA_DIR = Path(__file__).parent.parent / "data"
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

QUESTION_ID_RE = re.compile(r"\d+")
ZHIHU_HOSTS = {"zhihu.com", "www.zhihu.com"}
ZHIHU_QUESTION_PATH_RE = re.compile(r"^/question/(\d+)")


def _validate_question_id(question_id: str) -> str:
    """Ensure question_id is purely numeric to block path traversal."""
    if not QUESTION_ID_RE.fullmatch(question_id):
        raise HTTPException(400, "Invalid question_id")
    return question_id


def _validate_zhihu_url(url: str) -> str:
    """Ensure the URL is a Zhihu question URL and return the question_id."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in ZHIHU_HOSTS:
        raise HTTPException(400, "URL must be a zhihu.com question URL")
    m = ZHIHU_QUESTION_PATH_RE.match(parsed.path or "")
    if not m:
        raise HTTPException(400, "URL must match /question/<id>")
    return m.group(1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the sentiment model once at startup so /api/run doesn't pay the
    # model-load cost on every request.
    app.state.analyzer = SentimentAnalyzer()
    yield


app = FastAPI(title="Zhihu Sentiment Dashboard", lifespan=lifespan)


class RunRequest(BaseModel):
    url: str


@app.get("/")
async def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/analyses")
async def list_analyses():
    results = []
    for f in sorted(DATA_DIR.glob("analysis_*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        results.append({
            "question_id": data["question_id"],
            "question_title": data["question_title"],
            "answer_count": data["answer_count"],
        })
    return results


@app.get("/api/analysis/{question_id}")
async def get_analysis(question_id: str):
    _validate_question_id(question_id)
    path = DATA_DIR / f"analysis_{question_id}.json"
    if not path.exists():
        raise HTTPException(404, "Analysis not found")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/api/run")
async def run_pipeline(req: RunRequest):
    """Run the full pipeline: scrape → analyze → return question_id.

    Streams progress as Server-Sent Events so the frontend can show
    real-time status updates.
    """
    question_id = _validate_zhihu_url(req.url)
    _validate_question_id(question_id)  # belt-and-suspenders
    analyzer = app.state.analyzer

    async def event_stream():
        scraped_path = DATA_DIR / f"question_{question_id}.json"
        analysis_path = DATA_DIR / f"analysis_{question_id}.json"

        # Skip scraping if cached data exists
        if scraped_path.exists():
            yield _sse("progress", "Found cached scraped data, skipping scraper")
            scraped = json.loads(scraped_path.read_text(encoding="utf-8"))
            answer_count = scraped.get("answer_count", 0)
            yield _sse("progress", f"Cached: {answer_count} answers with comments")
        else:
            yield _sse("progress", "Starting scraper...")
            from scraper.fetch_answers import fetch_question_answers

            scraped = await fetch_question_answers(req.url)
            answer_count = scraped.get("answer_count", 0)
            yield _sse("progress", f"Scraped {answer_count} answers with comments")

        # Skip analysis if cached result exists
        if analysis_path.exists():
            yield _sse("progress", "Found cached analysis, skipping analysis")
            yield _sse("done", question_id)
            return

        # --- Analyze ---
        yield _sse("progress", "Running sentiment analysis...")
        result = await asyncio.to_thread(_run_analysis, question_id, analyzer)
        yield _sse("progress",
                    f"Analysis complete: {result['answer_count']} answers")

        yield _sse("done", question_id)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def _run_analysis(question_id: str, analyzer: SentimentAnalyzer) -> dict:
    """Run sentiment analysis synchronously (called in a thread)."""
    from analysis.pipeline import analyze_question, load_data, save_results
    from analysis.summarize import QwenAPISummarizer

    data_path = DATA_DIR / f"question_{question_id}.json"
    data = load_data(data_path)

    llm = QwenAPISummarizer()
    result = analyze_question(data, analyzer, llm=llm)

    output_path = DATA_DIR / f"analysis_{question_id}.json"
    save_results(result, output_path)
    return result


def _sse(event: str, data: str) -> str:
    # json-encode the payload so embedded newlines (or other control chars)
    # cannot break SSE framing.
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
