from pathlib import Path

import pandas as pd

from flip_pipeline import HFGenerator, generate_certainty_variants_simple

DATA_CSV = Path(__file__).resolve().parent.parent / "data" / "news_csv" / "2012.csv"

df = pd.read_csv(DATA_CSV)
headlines = df["Headline"].dropna().tolist()[5:18]

# Init model
gen = HFGenerator("google/flan-t5-base")

print("\n--- Streaming Certainty Rewrites ---\n")

# Process one headline at a time
for gid, headline in enumerate(headlines):
    print("\n==========================")
    print(f"[HEADLINE {gid}] Original: {headline}")

    for v_text, v_verb, v_rank, v_dir in generate_certainty_variants_simple(
        gen,
        headline,
        less_verbs=["PREDICTS", "ANTICIPATES", "EXPECTS"],
        more_verbs=["REPORTS", "UNVEILS", "ANNOUNCES", "CONFIRMS"]
    ):
        # Mark when a rewrite is different
        if v_text.strip() != headline.strip():
            changed = "✅ changed"
        else:
            changed = "⚠️ same"

        print(f"  [{v_dir}] {v_text}   ({changed})")
