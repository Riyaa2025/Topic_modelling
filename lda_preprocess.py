"""Shared preprocessing for LDA training AND inference.
Keep this file next to the saved model so both use identical rules."""
import re
import nltk
import spacy
from nltk.corpus import stopwords

nltk.download("stopwords", quiet=True)

try:
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
except OSError:
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
nlp.max_length = 3_000_000

# Generic words that appear in almost every paper and say nothing about the topic
EXTRA_STOP_WORDS = {
    "classi", "cation", "ing", "tion", "ment","cid", "datum", "figure", "fig", "table", "section", "appendix", "result",
    "method", "approach", "paper", "et", "al", "number", "case", "example",
    "new", "different", "general", "large", "small", "high", "low", "simple",
    "possible", "similar", "following", "good", "much", "many", "several",
}
STOP_WORDS = set(stopwords.words("english")) | EXTRA_STOP_WORDS
ALLOWED_POS = {"NOUN", "ADJ"}   # nouns/adjectives give the cleanest topics


def clean_text(text):
    text = str(text).lower()
    # Drop the reference list (it is mostly author names and venues)
    cut = text.rfind("references")
    if cut > len(text) * 0.5:
        text = text[:cut]
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)          # URLs
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.\w+\b", " ", text)       # emails
    text = re.sub(r"[^a-z\s]", " ", text)                        # numbers/punctuation
    return re.sub(r"\s+", " ", text).strip()


def lemmatize_texts(texts, batch_size=20):
    """raw text list -> list of lemma lists (no bigrams yet)."""
    output = []
    for doc in nlp.pipe((clean_text(t) for t in texts), batch_size=batch_size):
        output.append([
            tok.lemma_ for tok in doc
            if tok.pos_ in ALLOWED_POS
            and tok.is_alpha
            and 2 < len(tok.lemma_) <= 20
            and tok.lemma_ not in STOP_WORDS
        ])
    return output
