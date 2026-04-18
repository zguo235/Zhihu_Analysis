"""Sentiment analysis using cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual.

This model outputs 3 classes natively (positive, neutral, negative) and was
trained on social media text across multiple languages including Chinese.
"""

from dataclasses import dataclass

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual"

# Label mapping for this model: 0=negative, 1=neutral, 2=positive
LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}


@dataclass
class SentimentResult:
    label: str  # "positive", "negative", or "neutral"
    score: float  # confidence for the predicted label
    positive_prob: float
    negative_prob: float
    neutral_prob: float


def _detect_device(preference: str | None = None) -> torch.device:
    if preference:
        return torch.device(preference)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class SentimentAnalyzer:
    """Wraps the XLM-RoBERTa multilingual sentiment model."""

    def __init__(self, model_name: str = MODEL_NAME,
                 device: str | None = None):
        self.device = _detect_device(device)
        print(f"loading model {model_name} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        print("model loaded.")

    def _probs_to_result(self, probs: list[float]) -> SentimentResult:
        """Convert [negative, neutral, positive] probabilities to result."""
        neg, neu, pos = probs[0], probs[1], probs[2]
        max_idx = probs.index(max(probs))
        label = LABEL_MAP[max_idx]
        return SentimentResult(
            label=label, score=max(probs),
            positive_prob=pos, negative_prob=neg, neutral_prob=neu,
        )

    def analyze(self, text: str) -> SentimentResult:
        """Analyze a single text chunk."""
        inputs = self.tokenizer(
            text, return_tensors="pt",
            max_length=512, truncation=True, padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        return self._probs_to_result(probs)

    def analyze_long_text(self, paragraphs: list[str]) -> SentimentResult:
        """Analyze paragraph chunks and return mean-aggregated result."""
        if not paragraphs:
            return SentimentResult("neutral", 0.5, 0.0, 0.0, 1.0)
        results = [self.analyze(p) for p in paragraphs]
        avg_pos = sum(r.positive_prob for r in results) / len(results)
        avg_neg = sum(r.negative_prob for r in results) / len(results)
        avg_neu = sum(r.neutral_prob for r in results) / len(results)
        return self._probs_to_result([avg_neg, avg_neu, avg_pos])

    def analyze_batch(self, texts: list[str],
                      batch_size: int = 16) -> list[SentimentResult]:
        """Analyze multiple texts in batches."""
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = self.tokenizer(
                batch, return_tensors="pt",
                max_length=512, truncation=True, padding=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
            for p in probs:
                results.append(self._probs_to_result(p))
        return results
