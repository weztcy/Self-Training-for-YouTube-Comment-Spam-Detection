"""Shared text preprocessing, URL tokenization, masking, and TF-IDF builder."""

import html
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

# Matches full URLs, www. links, youtu.be / watch?v= patterns, and common bare domains
URL_PATTERN = re.compile(
    r"(?i)"
    r"(?:https?://\S+|"
    r"www\.\S+|"
    r"youtu\.be/\S+|"
    r"(?:youtube\.com)?/?watch\?v=[A-Za-z0-9_-]+\S*|"
    r"\b[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\s*\.\s*(?:com|net|org|co|tk|ly|info|biz|me|tv|us|io|gg|be)\b(?:/\S*)?)"
)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
MENTION_PATTERN = re.compile(r"(?<!\w)@[A-Za-z0-9_.-]{2,}")
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CONTROL_CHARS_PATTERN = re.compile(r"[\ufeff\u200b\u200c\u200d\xa0]")


def clean_raw_text(text: str) -> str:
    """Decode HTML entities and strip BOM/zero-width artifacts while preserving punctuation."""
    if text is None:
        return ""
    s = str(text)
    s = html.unescape(s)
    s = CONTROL_CHARS_PATTERN.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def contains_url(text: str) -> bool:
    """Return True if the comment contains a URL or bare web domain."""
    cleaned = clean_raw_text(text)
    return bool(URL_PATTERN.search(cleaned))


def preprocess_for_model(text: str) -> str:
    """Normalize text for TF-IDF modeling: replace URLs with __URL__ token and keep punctuation clues."""
    s = clean_raw_text(text)
    s = HTML_TAG_PATTERN.sub(" ", s)
    s = URL_PATTERN.sub(" __URL__ ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def mask_for_display(text: str) -> str:
    """Anonymize URLs, emails, and @handles for safe UI and report display."""
    s = clean_raw_text(text)
    s = HTML_TAG_PATTERN.sub(" ", s)
    s = EMAIL_PATTERN.sub("[EMAIL]", s)
    s = URL_PATTERN.sub("[URL]", s)
    s = MENTION_PATTERN.sub("@[USER]", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_for_dedup(text: str) -> str:
    """Normalize text for exact/near-duplicate leakage auditing."""
    s = clean_raw_text(text).lower()
    s_alnum = re.sub(r"[^\w\s]", "", s)
    s_alnum = re.sub(r"\s+", " ", s_alnum).strip()
    base = s_alnum if s_alnum else s
    # Collapse 3+ repeated characters (e.g., soooooong -> soong) for near-dup detection
    return re.sub(r"(.)\1{2,}", r"\1\1", base)


def normalize_exact(text: str) -> str:
    """Normalize text keeping punctuation for exact-normalized duplicate counting."""
    return clean_raw_text(text).lower()


def build_tfidf_union() -> FeatureUnion:
    """Create a joint Word (1-2) + Char-WB (3-5) TF-IDF feature extractor."""
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=12000,
        sublinear_tf=True,
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b|__URL__|[!?]{1,3}",
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=20000,
        sublinear_tf=True,
        lowercase=True,
    )
    return FeatureUnion(
        transformer_list=[
            ("word_tfidf", word_vec),
            ("char_tfidf", char_vec),
        ]
    )
