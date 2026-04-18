"""Word frequency, extractive summary, and LLM-based summarization for Zhihu answers."""

import os
import re

import jieba
from sklearn.feature_extraction.text import TfidfVectorizer

MLX_MODEL_NAME = "mlx-community/Qwen3.5-9B-4bit"
QWEN_API_MODEL = "qwen3.6-plus"
QWEN_API_BASE = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"

# Common Chinese stopwords + punctuation / filler words
STOPWORDS = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个",
    "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好",
    "自己", "这", "他", "她", "它", "吗", "什么", "没", "那", "还", "可以", "对",
    "能", "但", "这个", "那个", "这些", "那些", "如果", "因为", "所以", "但是",
    "而且", "或者", "虽然", "不过", "已经", "可能", "应该", "需要", "知道",
    "觉得", "其实", "然后", "比较", "现在", "时候", "问题", "东西", "事情",
    "这样", "那样", "怎么", "为什么", "还是", "一些", "一下", "之后", "以后",
    "之前", "以前", "一直", "这种", "那种", "大家", "他们", "我们", "你们",
    "起来", "出来", "下来", "过来", "进去", "出去", "回来", "过去", "下去",
    "其他", "其中", "以及", "关于", "通过", "进行", "使用", "开始", "做",
    "让", "把", "被", "给", "从", "用", "跟", "比", "等", "而", "又", "更",
    "最", "非常", "真的", "确实", "当然", "只是", "只", "才", "多", "少",
    "来", "里", "里面", "上面", "下面", "后面", "前面", "中", "个", "些",
    "地", "得", "过", "啊", "呢", "吧", "嘛", "呀", "哦", "哈", "嗯",
    "就是", "不是", "而是", "还有", "或", "及", "与", "为", "于", "至",
    "每", "各", "该", "本", "此", "另", "某", "何", "以", "及其",
}

# Sentence-ending punctuation for splitting
_SENTENCE_RE = re.compile(r"(?<=[。！？…；\n])")

# Filter: only keep words with Chinese characters
_HAS_CHINESE = re.compile(r"[\u4e00-\u9fff]")


def _jieba_tokenize(text: str) -> list[str]:
    """Segment text with jieba, filtering stopwords and short/non-Chinese words."""
    words = jieba.cut(text, cut_all=False)
    return [
        w for w in words
        if len(w) >= 2
        and w not in STOPWORDS
        and _HAS_CHINESE.search(w)
    ]


def compute_word_frequencies(answers: list[dict], top_n: int = 100) -> list[dict]:
    """Compute word frequencies across all answer content.

    Returns list of {name, value} dicts sorted by frequency, for echarts-wordcloud.
    """
    freq: dict[str, int] = {}
    for ans in answers:
        text = ans.get("content_cleaned", "")
        if not text:
            continue
        for word in _jieba_tokenize(text):
            freq[word] = freq.get(word, 0) + 1

    # Sort by frequency descending, take top_n
    sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [{"name": w, "value": c} for w, c in sorted_words]


def _split_sentences(text: str, min_len: int = 8) -> list[str]:
    """Split text into sentences at Chinese sentence boundaries."""
    parts = _SENTENCE_RE.split(text)
    return [s.strip() for s in parts if len(s.strip()) >= min_len]


def summarize_single_answer(text: str, top_n: int = 3) -> list[str]:
    """Extract the most informative sentences from a single answer using TF-IDF."""
    sentences = _split_sentences(text, min_len=10)
    if len(sentences) <= top_n:
        return sentences

    vectorizer = TfidfVectorizer(
        tokenizer=_jieba_tokenize,
        max_features=300,
        token_pattern=None,
    )
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
        scores = tfidf_matrix.mean(axis=1).A1
        top_indices = scores.argsort()[-top_n:]
        # Return in original order (not by score) for readability
        return [sentences[i] for i in sorted(top_indices)]
    except ValueError:
        return sentences[:top_n]


def compute_extractive_summary(
    answers: list[dict], sentences_per_group: int = 3,
) -> dict[str, list[str]]:
    """Extract representative sentences per sentiment group using TF-IDF.

    Groups answers by sentiment label, collects all sentences from each group,
    scores them by TF-IDF, and returns the top sentences per group.
    """
    groups: dict[str, list[str]] = {
        "positive": [], "neutral": [], "negative": [],
    }

    for ans in answers:
        s = ans.get("sentiment")
        text = ans.get("content_cleaned", "")
        if not s or not text:
            continue
        label = s.get("label", "neutral")
        sentences = _split_sentences(text)
        if label in groups:
            groups[label].extend(sentences)

    result = {}
    for label, sentences in groups.items():
        if not sentences:
            result[label] = []
            continue

        # Use TF-IDF to score sentences within this group
        vectorizer = TfidfVectorizer(
            tokenizer=_jieba_tokenize,
            max_features=500,
            token_pattern=None,
        )
        try:
            tfidf_matrix = vectorizer.fit_transform(sentences)
            # Score each sentence by its mean TF-IDF value
            scores = tfidf_matrix.mean(axis=1).A1
            # Get top sentence indices, return in document order for readability
            top_indices = scores.argsort()[-sentences_per_group:]
            result[label] = [sentences[i] for i in sorted(top_indices)]
        except ValueError:
            # Not enough data to fit TF-IDF
            result[label] = sentences[:sentences_per_group]

    return result


class LLMSummarizer:
    """Summarize text using a local MLX LLM (Qwen3.5-9B-4bit)."""

    def __init__(self, model_name: str = MLX_MODEL_NAME):
        from mlx_lm import load

        print(f"loading LLM {model_name}...")
        self.model, self.tokenizer = load(model_name)
        print("LLM loaded.")

    def _generate(self, prompt: str, max_tokens: int = 300) -> str:
        from mlx_lm import generate

        messages = [{"role": "user", "content": prompt}]
        chat_prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False,
            enable_thinking=False,
        )
        response = generate(
            self.model, self.tokenizer,
            prompt=chat_prompt, max_tokens=max_tokens, verbose=False,
        )
        # Strip any remaining thinking tags if present
        if "</think>" in response:
            response = response.split("</think>")[-1]
        return response.strip()

    def summarize_answer(self, text: str) -> str:
        """Summarize a single answer into 2-3 key sentences."""
        if not text or len(text) < 20:
            return text
        # Truncate very long answers to ~2000 chars to fit context
        truncated = text[:2000]
        prompt = (
            "请用2-3句中文总结以下知乎回答的核心观点，直接给出总结，不要加前缀：\n\n"
            f"{truncated}"
        )
        return self._generate(prompt, max_tokens=200).strip()

    def summarize_group(self, texts: list[str], label: str) -> str:
        """Summarize a group of answers (e.g. all positive) into a paragraph."""
        if not texts:
            return ""
        # Use per-answer extractive excerpts to cut token cost and boost signal
        combined = ""
        for t in texts:
            excerpt = "。".join(summarize_single_answer(t, top_n=2))
            if len(combined) + len(excerpt) > 3000:
                break
            combined += excerpt + "\n\n"

        label_cn = {"positive": "积极/正面", "negative": "消极/负面", "neutral": "中立"}.get(label, label)
        prompt = (
            f"以下是多条知乎回答中{label_cn}观点的摘录。"
            f"请用3-4句中文总结这些观点的共同主题和核心内容，直接给出总结：\n\n"
            f"{combined}"
        )
        return self._generate(prompt, max_tokens=500).strip()


class QwenAPISummarizer:
    """Summarize text using Qwen API (DashScope / Alibaba Cloud)."""

    def __init__(self, model: str = QWEN_API_MODEL,
                 api_key: str | None = None):
        from openai import OpenAI

        self.model = model
        api_key = api_key or os.getenv("QWEN_TOKEN")
        if not api_key:
            raise RuntimeError("QWEN_TOKEN env var not set")
        self.client = OpenAI(
            api_key=api_key,
            base_url=QWEN_API_BASE,
        )
        print(f"Qwen API summarizer ready (model={model})")

    def _generate(self, prompt: str, max_tokens: int = 300) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            extra_body={"enable_thinking": True},
        )
        text = resp.choices[0].message.content or ""
        # Defense-in-depth: strip thinking tags if present
        if "</think>" in text:
            text = text.split("</think>")[-1]
        return text.strip()

    def summarize_answer(self, text: str) -> str:
        """Summarize a single answer into 2-3 key sentences."""
        if not text or len(text) < 20:
            return text
        truncated = text[:3000]
        prompt = (
            "请用2-3句中文总结以下知乎回答的核心观点，直接给出总结，不要加前缀：\n\n"
            f"{truncated}"
        )
        return self._generate(prompt, max_tokens=200)

    def summarize_group(self, texts: list[str], label: str) -> str:
        """Summarize a group of answers (e.g. all positive) into a paragraph."""
        if not texts:
            return ""
        # Use per-answer extractive excerpts to cut token cost and boost signal
        combined = ""
        for t in texts:
            excerpt = "。".join(summarize_single_answer(t, top_n=2))
            if len(combined) + len(excerpt) > 4000:
                break
            combined += excerpt + "\n\n"

        label_cn = {"positive": "积极/正面", "negative": "消极/负面", "neutral": "中立"}.get(label, label)
        prompt = (
            f"以下是多条知乎回答中{label_cn}观点的摘录。"
            f"请用3-4句中文总结这些观点的共同主题和核心内容，直接给出总结：\n\n"
            f"{combined}"
        )
        return self._generate(prompt, max_tokens=500)
