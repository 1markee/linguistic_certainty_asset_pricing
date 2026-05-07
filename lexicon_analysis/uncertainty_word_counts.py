import pandas as pd
import glob
from collections import Counter
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data" / "news_csv"
OUT_CSV = HERE / "results" / "word_usage_counts.csv"
OUT_CSV.parent.mkdir(exist_ok=True)

# -------------------------------
# 1. Define your word list
# -------------------------------
word_list = [
    "may","might","could","would","should",
    "expect","expects","expected","expecting",
    "anticipate","anticipates","anticipated","anticipating",
    "forecast","forecasts","forecasted","forecasting",
    "project","projects","projected","projecting",
    "predict","predicts","predicted","predicting",
    "likely","unlikely","possible","possibly","probable","probably",
    "prospect","prospects","potential","potentially",
    "risk","risks","risky","uncertain","uncertainty","unclear",
    "doubt","doubts","doubtful","under review",
    "speculate","speculates","speculated","speculating","speculation",
    "rumor","rumors","rumored","rumouring",
    "reportedly","allegedly",
    "plan","plans","planned","planning",
    "consider","considers","considered","considering",
    "explore","explores","explored","exploring",
    "seek","seeks","sought","seeking",
    "aim","aims","aimed","aiming",
    "hope","hopes","hoped","hoping",
    "look to","looks to","looked to","looking to",
    "weigh","weighs","weighed","weighing",
    "prepare to","prepares to","prepared to","preparing to",
    "discuss","discusses","discussed","discussing",
    "debate","debates","debated","debating",
    "uncertain path","up in the air","subject to","possible outcome",
    "open question","tentative","contingent","pending",
    "deliberate","deliberates","deliberated","deliberating",
    "at risk","in question","being considered","to be decided",
    "under consideration","under discussion","future possibility",
    "still to come","may happen","yet to decide","still unclear",
    "no final decision","not yet confirmed","not finalized",
    "expected move","possible deal","in talks","talks ongoing",
    "talks continue","evaluating","evaluation","assessment","assessing",
    "reviewing","monitoring","watching",
    "awaiting decision","awaits approval","awaiting approval",
    "awaiting outcome","awaiting review","still in flux","early stage",
    "preliminary","potential deal","subject of talks","exploratory talks",
    "initial stages","eyeing","eye","eyes",
    "set to consider","poised to","could signal","signs of",
    "indicates possibility","suggests","suggested","suggesting",
    "hint","hints","hinted","hinting","raising possibility",
    "leaving open","floated","floating idea",
    "mulling","mulls","mull","mull over",
    "yet to announce","no timeline","timeline unclear",
    "decision expected","decision pending"
]

# Compile regex patterns for each word (case-insensitive, whole word match)
patterns = {word: re.compile(rf"\b{word}\b", re.IGNORECASE) for word in word_list}

# -------------------------------
# 2. Load all CSV files in folder
# -------------------------------
files = glob.glob(str(DATA_DIR / "*.csv"))

word_counter = Counter()

for file in files:
    df = pd.read_csv(file, low_memory=False)  # safer import
    
    # Ensure headlines are strings
    df["Headline"] = df["Headline"].astype(str)
    
    for headline in df["Headline"]:
        for word, pattern in patterns.items():
            if pattern.search(headline):
                word_counter[word] += 1

# -------------------------------
# 3. Save results
# -------------------------------
results_df = pd.DataFrame(word_counter.items(), columns=["Word", "Count"]).sort_values(by="Count", ascending=False)

print(results_df)

results_df.to_csv(OUT_CSV, index=False)

print("done!")
