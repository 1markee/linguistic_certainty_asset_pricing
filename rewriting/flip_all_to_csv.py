from pathlib import Path

import pandas as pd

from flip_pipeline import HFGenerator, generate_certainty_variants_simple

HERE = Path(__file__).resolve().parent
DATA_CSV = HERE.parent / "data" / "news_csv" / "2012.csv"
OUT_CSV = HERE / "results" / "output_variants.csv"

df = pd.read_csv(DATA_CSV)
headlines = df["Headline"].dropna().tolist()

# Init model
gen = HFGenerator("google/flan-t5-base")

rows = []

# Process headlines
for gid, headline in enumerate(headlines):
    # original row
    rows.append({
        "group_id": gid,
        "role": "original",
        "text": headline
    })

    # certainty-shifted row (if any)
    for v_text, v_verb, v_rank, v_dir in generate_certainty_variants_simple(
        gen,
        headline,
        less_verbs=["PREDICTS", "ANTICIPATES", "EXPECTS"],
        more_verbs=["REPORTS", "UNVEILS", "ANNOUNCES", "CONFIRMS"]
    ):
        rows.append({
            "group_id": gid,
            "role": v_dir,
            "text": v_text,
            "target_verb": v_verb,
            "certainty_rank": v_rank
        })

# Save to CSV
out_df = pd.DataFrame(rows)
out_df.to_csv(OUT_CSV, index=False)

print(f"Saved {len(out_df)} rows to {OUT_CSV}")