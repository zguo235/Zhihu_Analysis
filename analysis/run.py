"""CLI for running sentiment analysis on scraped Zhihu data."""

import argparse
from pathlib import Path

from analysis.pipeline import analyze_question, load_data, save_results
from analysis.sentiment import SentimentAnalyzer


def main():
    parser = argparse.ArgumentParser(
        description="Analyze sentiment of Zhihu answers and comments",
    )
    parser.add_argument("input", help="Path to scraped JSON file")
    parser.add_argument(
        "-o", "--output",
        help="Output JSON path (default: data/analysis_<qid>.json)",
    )
    parser.add_argument(
        "-n", "--max-answers", type=int, default=None,
        help="Analyze only first N answers (for testing)",
    )
    parser.add_argument(
        "--device", default=None,
        help="Force device: cpu, cuda, mps",
    )
    summary_group = parser.add_mutually_exclusive_group()
    summary_group.add_argument(
        "--no-llm", action="store_true",
        help="Use TF-IDF extractive summarization only (no LLM)",
    )
    summary_group.add_argument(
        "--llm", action="store_true",
        help="Use local MLX LLM (Qwen3.5-9B) instead of Qwen API",
    )
    args = parser.parse_args()

    data = load_data(args.input)
    print(f"loaded {len(data.get('answers', []))} answers from {args.input}")

    analyzer = SentimentAnalyzer(device=args.device)

    llm = None
    if args.no_llm:
        pass  # TF-IDF only
    elif args.llm:
        from analysis.summarize import LLMSummarizer
        llm = LLMSummarizer()
    else:
        # Default: Qwen API
        from analysis.summarize import QwenAPISummarizer
        llm = QwenAPISummarizer()

    print("analyzing sentiment...")
    result = analyze_question(data, analyzer, max_answers=args.max_answers, llm=llm)

    output_path = args.output
    if not output_path:
        qid = data.get("question_id", "unknown")
        output_path = Path("data") / f"analysis_{qid}.json"

    save_results(result, output_path)

    # Print summary
    s = result["summary"]
    print(f"\n{'=' * 50}")
    print(f"Question: {result['question_title']}")
    print(f"Answers analyzed: {result['answer_count']}")
    print(f"Answer sentiment: {s['answer_sentiment_distribution']}")
    print(f"Comment sentiment: {s['comment_sentiment_distribution']}")
    print(f"Avg answer positive prob: {s['avg_answer_positive_prob']} (unweighted)")
    print(f"Avg answer positive prob: {s['weighted_answer_positive_prob']} (weighted by voteup)")
    print(f"Avg comment positive prob: {s['avg_comment_positive_prob']}")
    print(f"Sentiment by voteup range: {s['sentiment_by_voteup_range']}")


if __name__ == "__main__":
    main()
