import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Keep negation words because they can reverse the sentiment of a review.
NEGATION_WORDS = {"no", "nor", "not", "never"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS

def clean_text(text):
    """Clean one English review using the same steps described in the notebook."""
    if text is None:
        return ""

    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)                 # Remove HTML tags
    text = text.lower()
    text = re.sub(r"n't\b", " not", text)                # Expand common negation
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bshan't\b", "shall not", text)
    text = re.sub(r"[^a-z\s]", " ", text)                # Remove punctuation/numbers
    words = [word for word in text.split()
             if word not in STOP_WORDS and len(word) > 1]
    return " ".join(words)
