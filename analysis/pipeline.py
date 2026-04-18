"""End-to-end sentiment analysis pipeline for Zhihu data."""

import json
import math
from dataclasses import asdict
from pathlib import Path

from analysis.clean import clean_answer_html, clean_comment_text, split_into_paragraphs
from analysis.sentiment import SentimentAnalyzer
from analysis.summarize import (
    LLMSummarizer,
    QwenAPISummarizer,
    compute_extractive_summary,
    compute_word_frequencies,
    summarize_single_answer,
)


def load_data(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _analyze_comments(raw_comments: list[dict],
                      analyzer: SentimentAnalyzer) -> list[dict]:
    """Clean and analyze a flat list of comments (root or replies)."""
    if not raw_comments:
        return []

    texts = [clean_comment_text(c.get("content", "")) for c in raw_comments]
    # Filter out empty texts, keep index mapping
    non_empty = [(i, t) for i, t in enumerate(texts) if t]
    indices, valid_texts = zip(*non_empty) if non_empty else ([], [])
    sentiments = analyzer.analyze_batch(list(valid_texts)) if valid_texts else []
    sent_by_idx = dict(zip(indices, sentiments))

    results = []
    for i, comment in enumerate(raw_comments):
        cleaned = texts[i]
        sentiment = sent_by_idx.get(i)

        entry = {
            "id": comment.get("id"),
            "author_name": comment.get("author_name", ""),
            "content_cleaned": cleaned,
            "like_count": comment.get("like_count", 0),
        }
        if comment.get("reply_to"):
            entry["reply_to"] = comment["reply_to"]
        if sentiment:
            entry["sentiment"] = asdict(sentiment)

        # Process nested replies
        replies = comment.get("replies", [])
        if replies:
            entry["replies"] = _analyze_comments(replies, analyzer)

        results.append(entry)

    return results


def analyze_question(data: dict, analyzer: SentimentAnalyzer,
                     max_answers: int | None = None,
                     llm: LLMSummarizer | QwenAPISummarizer | None = None) -> dict:
    """Run sentiment analysis on all answers and their comments."""
    raw_answers = data.get("answers", [])
    if max_answers is not None:
        raw_answers = raw_answers[:max_answers]

    analyzed_answers = []
    for i, ans in enumerate(raw_answers):
        answer_id = ans.get("id")
        author = ans.get("author_name", "")
        print(f"  [{i + 1}/{len(raw_answers)}] answer {answer_id} by {author}")

        # Clean and analyze answer content
        cleaned = clean_answer_html(ans.get("content", ""))
        paragraphs = split_into_paragraphs(cleaned)

        if paragraphs:
            sentiment = analyzer.analyze_long_text(paragraphs)
        else:
            sentiment = analyzer.analyze(cleaned) if cleaned else None

        # Analyze comments
        comments = _analyze_comments(ans.get("comments", []), analyzer)

        entry = {
            "id": answer_id,
            "author_name": author,
            "author_headline": ans.get("author_headline", ""),
            "voteup_count": ans.get("voteup_count", 0),
            "comment_count": ans.get("comment_count", 0),
            "content_cleaned": cleaned,
            "created_time": ans.get("created_time"),
            "updated_time": ans.get("updated_time"),
            "comments": comments,
        }
        if sentiment:
            entry["sentiment"] = asdict(sentiment)

        analyzed_answers.append(entry)

    summary = compute_summary(analyzed_answers, llm=llm)

    return {
        "question_title": data.get("question_title", ""),
        "question_id": data.get("question_id", ""),
        "answer_count": len(analyzed_answers),
        "summary": summary,
        "answers": analyzed_answers,
    }


def compute_summary(answers: list[dict],
                    llm: LLMSummarizer | QwenAPISummarizer | None = None) -> dict:
    """Compute aggregate sentiment statistics, weighted by voteup_count."""
    answer_dist = {"positive": 0, "negative": 0, "neutral": 0}
    # Unweighted
    answer_probs = []
    # Weighted by log(voteup + 1), min weight = 1
    weighted_pos_sum = 0.0
    weight_total = 0.0

    comment_dist = {"positive": 0, "negative": 0, "neutral": 0}
    comment_probs = []

    for ans in answers:
        s = ans.get("sentiment")
        if s:
            weight = max(1.0, math.log(ans.get("voteup_count", 0) + 1))
            answer_dist[s["label"]] += 1
            answer_probs.append(s["positive_prob"])
            weighted_pos_sum += s["positive_prob"] * weight
            weight_total += weight

        for c in ans.get("comments", []):
            cs = c.get("sentiment")
            if cs:
                comment_dist[cs["label"]] += 1
                comment_probs.append(cs["positive_prob"])
            for r in c.get("replies", []):
                rs = r.get("sentiment")
                if rs:
                    comment_dist[rs["label"]] += 1
                    comment_probs.append(rs["positive_prob"])

    # Top answers by sentiment, sorted by voteup_count within each group
    with_sentiment = [a for a in answers if a.get("sentiment")]
    positive_answers = [a for a in with_sentiment if a["sentiment"]["label"] == "positive"]
    negative_answers = [a for a in with_sentiment if a["sentiment"]["label"] == "negative"]
    positive_answers.sort(key=lambda a: a["voteup_count"], reverse=True)
    negative_answers.sort(key=lambda a: a["voteup_count"], reverse=True)
    def _summarize(text):
        if llm:
            return llm.summarize_answer(text)
        return summarize_single_answer(text)

    print("summarizing top answers...")
    most_positive = []
    for a in positive_answers[:5]:
        print(f"  summarizing positive: {a['author_name']}")
        most_positive.append({
            "id": a["id"], "author": a["author_name"],
            "voteup_count": a["voteup_count"],
            "positive_prob": round(a["sentiment"]["positive_prob"], 3),
            "key_points": _summarize(a.get("content_cleaned", "")),
        })
    most_negative = []
    for a in negative_answers[:5]:
        print(f"  summarizing negative: {a['author_name']}")
        most_negative.append({
            "id": a["id"], "author": a["author_name"],
            "voteup_count": a["voteup_count"],
            "negative_prob": round(a["sentiment"]["negative_prob"], 3),
            "key_points": _summarize(a.get("content_cleaned", "")),
        })

    # Sentiment by voteup range
    buckets = {"0-10": [], "10-50": [], "50+": []}
    for ans in answers:
        s = ans.get("sentiment")
        if not s:
            continue
        v = ans.get("voteup_count", 0)
        if v >= 50:
            buckets["50+"].append(s["positive_prob"])
        elif v >= 10:
            buckets["10-50"].append(s["positive_prob"])
        else:
            buckets["0-10"].append(s["positive_prob"])

    sentiment_by_voteup = {
        k: round(sum(v) / len(v), 3) if v else None
        for k, v in buckets.items()
    }

    return {
        "answer_sentiment_distribution": answer_dist,
        "comment_sentiment_distribution": comment_dist,
        "avg_answer_positive_prob": round(
            sum(answer_probs) / len(answer_probs), 3
        ) if answer_probs else None,
        "weighted_answer_positive_prob": round(
            weighted_pos_sum / weight_total, 3
        ) if weight_total else None,
        "avg_comment_positive_prob": round(
            sum(comment_probs) / len(comment_probs), 3
        ) if comment_probs else None,
        "most_positive_answers": most_positive,
        "most_negative_answers": most_negative,
        "sentiment_by_voteup_range": sentiment_by_voteup,
        "word_frequencies": compute_word_frequencies(answers),
        "text_summary": _compute_text_summary(answers, llm),
    }


def _compute_text_summary(answers, llm):
    """Compute text summary using LLM if available, else TF-IDF extraction."""
    if not llm:
        return compute_extractive_summary(answers)

    # Group answer texts by sentiment label
    groups: dict[str, list[str]] = {"positive": [], "neutral": [], "negative": []}
    for ans in answers:
        s = ans.get("sentiment")
        text = ans.get("content_cleaned", "")
        if s and text:
            label = s.get("label", "neutral")
            if label in groups:
                groups[label].append(text)

    result = {}
    for label, texts in groups.items():
        print(f"  LLM summarizing {label} group ({len(texts)} answers)...")
        summary = llm.summarize_group(texts, label)
        result[label] = summary
    return result


def save_results(result: dict, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"results saved to {output_path}")
