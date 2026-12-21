from __future__ import annotations

import html
import re
from functools import lru_cache

import contractions
import emoji
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

NLTK_RESOURCES: tuple[tuple[str, str], ...] = (
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
)

SLANG: dict[str, str] = {
    "idk": "i do not know",
    "tbh": "to be honest",
    "imo": "in my opinion",
    "omg": "oh my god",
    "btw": "by the way",
    "u": "you",
    "ur": "your",
    "pls": "please",
    "thx": "thanks",
}

KEEP_STOP_WORDS = {"not", "no", "nor", "against"}


def _resource_exists(path: str) -> bool:
    for candidate in (path, f"{path}.zip"):
        try:
            nltk.data.find(candidate)
            return True
        except LookupError:
            continue
    return False


def missing_nltk_resources() -> list[str]:
    missing = []
    for path, package in NLTK_RESOURCES:
        if not _resource_exists(path):
            missing.append(package)
    return missing


def ensure_nltk_data() -> None:
    missing = missing_nltk_resources()
    for package in missing:
        nltk.download(package, quiet=True)


@lru_cache(maxsize=1)
def _resources() -> tuple[set[str], WordNetLemmatizer]:
    stop_words = set(stopwords.words("english")) - KEEP_STOP_WORDS
    return stop_words, WordNetLemmatizer()


def clean_reddit(text: str) -> str:
    text = html.unescape(str(text))
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"/?\b[ru]/\w+", "", text)
    return text


def replace_placeholders(text: str) -> str:
    return text.replace("[NAME]", "name").replace("[RELIGION]", "religion")


def emojis_to_words(text: str) -> str:
    text = emoji.demojize(text, delimiters=(" ", " "))
    return text.replace("_", " ")


def fix_repeats(text: str) -> str:
    return re.sub(r"(.)\1{2,}", r"\1\1", text)


def expand(text: str) -> str:
    text = contractions.fix(text)
    return " ".join(SLANG.get(word, word) for word in text.split())


def remove_punct(text: str) -> str:
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def preprocess(text: str, for_bert: bool = False) -> str:
    text = clean_reddit(text)
    text = replace_placeholders(text)
    text = emojis_to_words(text)
    if for_bert:
        return re.sub(r"\s+", " ", text).strip()

    text = text.lower()
    text = fix_repeats(text)
    text = expand(text)
    text = remove_punct(text)
    stop_words, lemmatizer = _resources()
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [lemmatizer.lemmatize(word, pos="v") for word in tokens]
    return " ".join(tokens)


def clean_text(text: str) -> str:
    return preprocess(text, for_bert=False)


def bert_text(text: str) -> str:
    return preprocess(text, for_bert=True)
