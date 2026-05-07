import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_CSV = HERE.parent / "data" / "news_csv" / "2012.csv"

# -------------------------------
# 1. Define word lists (ALL CAPS for readability)
# -------------------------------
certain_words = [
    "SUCCESS", "SUCCESSFULLY", "STRONG", "STRONGER", "SOLID", "CONFIDENT", "RECORD",
    "SURGES", "SOARS", "ROCKETS", "JUMPS", "GAINS", "BEATS", "TOPS", "CRUSHES",
    "DOMINATES", "OUTPERFORM", "OVERWEIGHT", "UPGRADE", "RAISES", "TOP PICK", "BEST",
    "BULLISH", "SECURED", "DEFINITE", "PROVEN", "GUARANTEED", "ASSURED", "CONFIRMS",
    "ANNOUNCES", "POSTS", "DELIVERS", "EXPANDS", "ACCELERATES"
]

uncertain_words = [
    "WARNS", "MAY", "MIGHT", "COULD", "EXPECTS", "UNCERTAIN", "UNCERTAINTY",
    "VOLATILE", "RISK", "RISKS", "CONCERNS", "STRUGGLES", "WEAK", "WEAKER",
    "SOFTER", "SLIPS", "STUMBLES", "FALLS", "PLUNGES", "TUMBLES", "MISSES",
    "FAILS", "LOSS", "CUT", "DOWNGRADE", "UNDERPERFORM", "NEUTRAL", "TRAILS",
    "HESITANT", "CLOUDED", "QUESTIONABLE", "SLUGGISH", "SLOW", "DELAY", "SLASH", "HURT"
]

# Build regex patterns (partial matches, case-insensitive)
certain_pattern = "|".join(certain_words)
uncertain_pattern = "|".join(uncertain_words)

# -------------------------------
# 2. Load ONE file
# -------------------------------
df = pd.read_csv(DATA_CSV)

# Ensure column names match your file
print("Columns in file:", df.columns)

# -------------------------------
# 3. Normalize headlines (lowercase, remove punctuation)
# -------------------------------
df["Headline"] = df["Headline"].astype(str)

# -------------------------------
# 4. Flag certain vs uncertain matches
# -------------------------------
df["certain_match"] = df["Headline"].str.contains(certain_pattern, case=False, regex=True)
df["uncertain_match"] = df["Headline"].str.contains(uncertain_pattern, case=False, regex=True)

# -------------------------------
# 5. Compute averages
# -------------------------------
avg_certain = df.loc[df["certain_match"], "Ret3Day"].mean()
avg_uncertain = df.loc[df["uncertain_match"], "Ret3Day"].mean()

print("\n--- RESULTS ---")
print(f"Average Ret3Day (Certain):   {avg_certain:.5f}")
print(f"Average Ret3Day (Uncertain): {avg_uncertain:.5f}")

# -------------------------------
# 6. Show sample matching headlines
# -------------------------------
print("\nSample Certain Headlines:")
print(df.loc[df["certain_match"], "Headline"].head(10))

print("\nSample Uncertain Headlines:")
print(df.loc[df["uncertain_match"], "Headline"].head(10))
