from pathlib import Path

import pandas as pd

from flip_pipeline import HFGenerator, generate_certainty_variants_simple as generate_certainty_variants

HERE = Path(__file__).resolve().parent
DATA_CSV = HERE.parent / "data" / "news_csv" / "2012.csv"
OUT_CSV = HERE / "results" / "output.csv"

df = pd.read_csv(DATA_CSV)
headlines = df["Headline"].dropna().tolist()[650:660]   # smaller slice for testing

# Init model
gen = HFGenerator("google/flan-t5-large")

print("\n--- Streaming Certainty Rewrites ---\n")

rows = []  # collect as we go
for headline in headlines:
    print(f"\n[HEADLINE] {headline}")
    for v_text, v_verb, v_rank, v_dir in generate_certainty_variants(gen, headline):
        row = {
            "original": headline,
            "variant": v_text,
            "verb": v_verb,
            "rank": v_rank,
            "direction": v_dir,
        }
        rows.append(row)
        print(f" -> {v_dir} {v_rank}: {v_text}")  # immediate print like old script

# turn into dataframe at end
df_out = pd.DataFrame(rows)
df_out.to_csv(OUT_CSV, index=False)

print(f"\n--- Done! Results also saved to {OUT_CSV} ---")