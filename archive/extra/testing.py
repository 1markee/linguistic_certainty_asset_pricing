import pandas as pd
import re
import random

# === Load certainty dictionary ===
df_words = pd.read_csv("certainty_shift/short_certainty_list1.csv")
CERTAIN_WORDS = df_words[df_words["label"] == "certain"]["word"].str.lower().tolist()
UNCERTAIN_WORDS = df_words[df_words["label"] == "uncertain"]["word"].str.lower().tolist()

# --- Helper functions ---
def has_words(text: str, words: list) -> list:
    """
    Return the list of words/phrases from 'words' that appear in 'text'.
    Handles multi-word phrases efficiently.
    """
    t = text.lower()
    found = []
    for w in words:
        w_lower = w.lower()
        if " " in w_lower:  # multi-word phrase
            if w_lower in t:
                found.append(w)
        else:  # single word
            if re.search(rf"\b{re.escape(w_lower)}\b", t):
                found.append(w)
    return found


def is_certainty_shift_like(src, out):
    """Return True if a certainty word is swapped to uncertain, or vice versa."""
    src_certain, src_uncertain = has_words(src, CERTAIN_WORDS), has_words(src, UNCERTAIN_WORDS)
    out_certain, out_uncertain = has_words(out, CERTAIN_WORDS), has_words(out, UNCERTAIN_WORDS)
    return (src_certain and out_uncertain) or (src_uncertain and out_certain)

def flip_certainty(text):
    """Flip the first certainty/uncertainty word found in text."""
    certain_in_text = has_words(text, CERTAIN_WORDS)
    if certain_in_text:
        word_to_flip = certain_in_text[0]
        new_word = random.choice(UNCERTAIN_WORDS)
        return re.sub(rf"\b{re.escape(word_to_flip)}\b", new_word, text, count=1)

    uncertain_in_text = has_words(text, UNCERTAIN_WORDS)
    if uncertain_in_text:
        word_to_flip = uncertain_in_text[0]
        new_word = random.choice(CERTAIN_WORDS)
        return re.sub(rf"\b{re.escape(word_to_flip)}\b", new_word, text, count=1)

    return text  # no change if no certainty/uncertainty word found

# --- Example: process headlines from CSV ---
df_headlines = pd.read_csv("certainty_shift/2012.csv")  # adjust your filename
headlines = df_headlines["Headline"].dropna().tolist()

rows = []
for h in headlines:
    new_h = flip_certainty(h)
    if new_h != h and is_certainty_shift_like(h, new_h):
        rows.append({"src": h, "new_headline": new_h})

df_flipped = pd.DataFrame(rows)

print("--- Flipped Headlines ---")
print(df_flipped)
