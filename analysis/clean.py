"""Clean Zhihu HTML content for sentiment analysis."""

import re
from html.parser import HTMLParser


# Tags whose content should be removed entirely (not just the tag)
SKIP_TAGS = {"figure", "noscript", "code", "pre", "style", "script"}

# Zhihu emoji codes → sentiment-relevant replacement (empty = drop)
EMOJI_MAP = {
    # Positive
    "赞": "好", "赞同": "好", "爱": "喜欢", "感谢": "感谢",
    "大笑": "开心", "惊喜": "惊喜", "握手": "好", "哇": "惊喜",
    # Negative
    "大哭": "难过", "撇嘴": "不满", "尴尬": "尴尬", "为难": "为难",
    # Neutral / ambiguous → drop
    "doge": "", "飙泪笑": "", "吃瓜": "", "思考": "",
    "发呆": "", "捂脸": "", "酷": "", "打招呼": "", "害羞": "",
    "好奇": "", "图片": "",
}

# Pattern for Zhihu square-bracket emoji codes like [飙泪笑]
_EMOJI_RE = re.compile(r"\[([^\[\]]{1,6})\]")


class _HTMLTextExtractor(HTMLParser):
    """Extract plain text from HTML, skipping figure/code/pre blocks."""

    def __init__(self):
        super().__init__()
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        tag_lower = tag.lower()
        if tag_lower in SKIP_TAGS:
            self._skip_depth += 1
        # Insert newline after block-level tags for paragraph splitting
        if tag_lower in ("p", "br", "div", "h1", "h2", "h3", "h4", "li", "blockquote"):
            self._parts.append("\n")

    def handle_endtag(self, tag):
        tag_lower = tag.lower()
        if tag_lower in SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        if tag_lower in ("p", "div", "h1", "h2", "h3", "h4", "li", "blockquote"):
            self._parts.append("\n")

    def handle_data(self, data):
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        return "".join(self._parts)


def clean_answer_html(html: str) -> str:
    """Strip HTML from a Zhihu answer, removing figure/code blocks.

    Returns plain text with paragraph boundaries as double newlines.
    """
    if not html:
        return ""
    parser = _HTMLTextExtractor()
    parser.feed(html)
    text = parser.get_text()
    # Collapse multiple newlines into double newlines (paragraph boundary)
    text = re.sub(r"\n{2,}", "\n\n", text)
    # Collapse multiple spaces/tabs within lines
    text = re.sub(r"[^\S\n]+", " ", text)
    return text.strip()


def _replace_emoji(match: re.Match) -> str:
    """Replace a Zhihu emoji code with its mapped text."""
    code = match.group(1)
    return EMOJI_MAP.get(code, match.group(0))


def clean_comment_text(text: str) -> str:
    """Clean a comment's content (may have <p> tags and emoji codes)."""
    if not text:
        return ""
    # Strip any HTML tags
    text = re.sub(r"<[^>]+>", "", text)
    # Replace Zhihu emoji codes
    text = _EMOJI_RE.sub(_replace_emoji, text)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_into_paragraphs(text: str, min_length: int = 20,
                          max_length: int = 400) -> list[str]:
    """Split cleaned text into chunks suitable for model input.

    Splits at paragraph boundaries (double newlines), then at Chinese
    sentence endings for chunks exceeding max_length. Merges short
    fragments with their neighbors.
    """
    if not text:
        return []

    # Split at paragraph boundaries
    raw_parts = [p.strip() for p in text.split("\n\n") if p.strip()]

    # Further split long paragraphs at sentence boundaries
    sentence_end = re.compile(r"(?<=[。！？；])")
    parts = []
    for part in raw_parts:
        if len(part) <= max_length:
            parts.append(part)
        else:
            sentences = sentence_end.split(part)
            chunk = ""
            for sent in sentences:
                if len(chunk) + len(sent) > max_length and chunk:
                    parts.append(chunk.strip())
                    chunk = ""
                if len(sent) > max_length:
                    # Hard-split oversize sentences into fixed-size slices
                    # so the tokenizer doesn't silently truncate at 512 tokens
                    for start in range(0, len(sent), max_length):
                        piece = sent[start:start + max_length]
                        if len(piece) == max_length:
                            parts.append(piece.strip())
                        else:
                            chunk = piece
                else:
                    chunk += sent
            if chunk.strip():
                parts.append(chunk.strip())

    # Merge short fragments with the next chunk
    merged = []
    carry = ""
    for part in parts:
        combined = (carry + " " + part).strip() if carry else part
        if len(combined) < min_length:
            carry = combined
        else:
            merged.append(combined)
            carry = ""
    if carry:
        if merged:
            merged[-1] = merged[-1] + " " + carry
        else:
            merged.append(carry)

    return merged
