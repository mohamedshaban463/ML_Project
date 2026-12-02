import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

NEGATION_WORDS = {"no", "nor", "not", "never"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS

def clean_text(text):
    if text is None:
        return ""

    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)                
    text = text.lower()
    text = re.sub(r"n't\b", " not", text)                
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bshan't\b", "shall not", text)
    text = re.sub(r"[^a-z\s]", " ", text)                
    words = [word for word in text.split()
             if word not in STOP_WORDS and len(word) > 1]
    return " ".join(words)
