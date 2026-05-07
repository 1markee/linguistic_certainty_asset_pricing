"""
Variance of model predictions and residuals, grouped by headline certainty.

For 2012 only (the year with joined predictions in data/predictions/merged_2012.csv).
- pred:           model prediction of future 1-day open-to-open return
- residual:       future_1d_O2O_RET - pred  (idiosyncratic 1-day return left over)

Reports mean and variance of both, separately for headlines containing certain vs
uncertain words. Matches the lexicon used by ret3day_variance.py.
"""

import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_CSV = HERE.parent / "data" / "predictions" / "merged_2012.csv"
OUT_CSV = HERE / "results" / "pred_and_residual_variance_2012.csv"
OUT_CSV.parent.mkdir(exist_ok=True)

# -------------------------------
# Word lists (same as ret3day_variance.py)
# -------------------------------
certain_words = [
    "announce","announces","announced","announcing",
    "confirm","confirms","confirmed","confirming",
    "declare","declares","declared","declaring",
    "report","reports","reported","reporting",
    "unveil","unveils","unveiled","unveiling",
    "launch","launches","launched","launching",
    "open","opens","opened","opening",
    "sign","signs","signed","signing",
    "complete","completes","completed","completing",
    "close","closes","closed","closing",
    "approve","approves","approved","approving",
    "finalize","finalizes","finalized","finalizing",
    "secure","secures","secured","securing",
    "appoint","appoints","appointed","appointing",
    "award","awards","awarded","awarding",
    "rule","rules","ruled","ruling",
    "order","orders","ordered","ordering",
    "pass","passes","passed","passing",
    "agree","agrees","agreed","agreeing",
    "endorse","endorses","endorsed","endorsing",
    "implement","implements","implemented","implementing",
    "execute","executes","executed","executing",
    "settle","settles","settled","settling",
    "resolve","resolves","resolved","resolving",
    "guarantee","guarantees","guaranteed","guaranteeing",
    "ensure","ensures","ensured","ensuring",
    "cement","cements","cemented","cementing",
    "definitely","certainly","assured","assuredly",
    "guaranteed","inevitable","will","must","does","has","have","is","are",
    "bound to","no doubt","without question","beyond doubt","set to",
    "on track to","locked in","confirmed plan","clear decision",
    "formalized","ratified","greenlit","final decision","decisive move",
    "unquestionable","clear-cut","undeniable","officially","signed off",
    "authorized","mandated","determined","secured deal","reached agreement",
    "completed deal","fully approved","formally announced",
]

uncertain_words = [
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
    "decision expected","decision pending",
]

certain_pattern = "|".join(rf"\b{w}\b" for w in certain_words)
uncertain_pattern = "|".join(rf"\b{w}\b" for w in uncertain_words)

# -------------------------------
# Load and filter
# -------------------------------
df = pd.read_csv(DATA_CSV, low_memory=False)
print(f"Loaded {len(df):,} rows from {DATA_CSV.name}")

df = df.dropna(subset=["Headline", "pred", "future_1d_O2O_RET"]).copy()
print(f"After dropping NaNs in Headline/pred/future_1d_O2O_RET: {len(df):,} rows")

df["Headline"] = df["Headline"].astype(str).str.upper()
df["residual"] = df["future_1d_O2O_RET"] - df["pred"]

df["certain_match"] = df["Headline"].str.contains(certain_pattern, case=False, regex=True)
df["uncertain_match"] = df["Headline"].str.contains(uncertain_pattern, case=False, regex=True)

# -------------------------------
# Summarize per group
# -------------------------------
def summarize(group_df, label):
    return {
        "group": label,
        "n": len(group_df),
        "mean_pred": group_df["pred"].mean(),
        "var_pred": group_df["pred"].var(),
        "mean_residual": group_df["residual"].mean(),
        "var_residual": group_df["residual"].var(),
        "mean_realized": group_df["future_1d_O2O_RET"].mean(),
        "var_realized": group_df["future_1d_O2O_RET"].var(),
    }

rows = [
    summarize(df[df["certain_match"]], "certain"),
    summarize(df[df["uncertain_match"]], "uncertain"),
    summarize(df, "all"),
]

out = pd.DataFrame(rows)
out.to_csv(OUT_CSV, index=False)
print(out.to_string(index=False))
print(f"\nResults saved to {OUT_CSV}")
