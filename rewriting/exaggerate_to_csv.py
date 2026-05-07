#!/usr/bin/env python3
# ============================================================
# Runner for certainty exaggeration pipeline
# ============================================================

from pathlib import Path
import pandas as pd

from exaggerate_pipeline import (
    LESS_CERTAIN_VERBS,
    MORE_CERTAIN_VERBS,
    generate_certainty_variants_exaggerate,
)

# ============================================================
# CONFIG
# ============================================================

HERE = Path(__file__).resolve().parent
HEADLINES_FILE = HERE / "headlines.txt"
DATA_CSV = HERE.parent / "data" / "news_csv" / "2012.csv"
OUT_CSV = HERE / "results" / "certainty_exaggerated.csv"

# NOTE: the exaggerate pipeline is pure regex (replace_verb), so no LLM is used.
dd = pd.read_csv(DATA_CSV)
DEFAULT_HEADLINES = dd["Headline"].dropna().tolist()[0:500]
#DEFAULT_HEADLINES = [
#    "Apple EXPECTS higher iPhone revenue in Q4",
#   "Microsoft REPORTS record profits",
#   "Tesla CONFIRMS delivery targets for 2025",
#   "Amazon ANTICIPATES strong holiday sales",
#    "NVIDIA UNVEILS new AI GPU architecture",
#]

# ============================================================
# MAIN RUNNER
# ============================================================

def build_certainty_exaggerate_dataframe(
    headlines,
    less_verbs=LESS_CERTAIN_VERBS,
    more_verbs=MORE_CERTAIN_VERBS,
    start_group_id=0,
):
    rows = []
    gid = start_group_id
    for h in headlines:
        rows.append({
            "group_id": gid,
            "role": "original",
            "text": h,
            "sentiment": "neutral",
            "certainty_rank": 0,
            "target_verb": None,
            "certainty_direction": "original",
        })
        for v_text, v_verb, v_rank, v_dir in generate_certainty_variants_exaggerate(
            None, h, less_verbs, more_verbs
        ):
            rows.append({
                "group_id": gid,
                "role": "certainty",
                "text": v_text,
                "sentiment": "neutral",
                "certainty_rank": v_rank,
                "target_verb": v_verb,
                "certainty_direction": v_dir,
            })
        gid += 1
    return pd.DataFrame(rows)


def main():
    # Load headlines
    if HEADLINES_FILE.exists():
        with open(HEADLINES_FILE) as f:
            headlines = [x.strip() for x in f if x.strip()]
        print(f"Loaded {len(headlines)} headlines from {HEADLINES_FILE}")
    else:
        headlines = DEFAULT_HEADLINES
        print(f"No {HEADLINES_FILE} found, using {len(headlines)} defaults.")

    df = build_certainty_exaggerate_dataframe(headlines)
    print("\n=== Generated Variants ===")
    print(df)

    # Save
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved results to {OUT_CSV}")

if __name__ == "__main__":
    main()
