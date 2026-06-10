"""
preprocess_module.py
Text preprocessing utilities for the Eco-Friendly Product Classifier.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure required NLTK data is available
for pkg in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def preprocess_text(text: str) -> str:
    """
    Clean and normalize a product description.

    Steps:
        1. Lowercase
        2. Remove punctuation / numbers / special chars
        3. Remove stopwords
        4. Lemmatize tokens

    Args:
        text: Raw product description string.

    Returns:
        Cleaned string ready for TF-IDF vectorization.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)
