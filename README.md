# linguistic_certainty_on_asset_ret

*** Data folder is not included in repository because its
contents are too large.

Studies whether the certainty/uncertainty of language in financial news headlines
relates to subsequent asset returns. News data: 1996–2019, per year.

```
linguistic_certainty_on_asset_ret/
├── parquet_to_csv.ipynb       converts data/news_pq/*.pq → data/news_csv/*.csv (2011–2019)
│
├── data/                       raw inputs
│   ├── news_csv/               per-year news headlines + Ret3Day, 1996–2019 (24 files)
│   ├── news_pq/                same data, parquet form
│   ├── news_results/           outputs from earlier runs
│   ├── predictions/            model predictions joined with headlines for 2012
│   │   ├── pred_2012_data.csv  (timestamp, PERMNO, pred, labels, future_1d_O2O_RET, ...)
│   │   ├── merged_2012.csv     (headlines ⨝ predictions)
│   │   └── combined_2012.csv
│   └── lexicons/
│       └── short_certainty_list1.csv
│
├── lexicon_analysis/           word-list studies on Ret3Day
│   ├── ret3day_mean.py             per-year mean Ret3Day for certain vs uncertain headlines
│   ├── ret3day_variance.py         per-year mean + variance Ret3Day for both groups
│   ├── pred_variance.py            2012 only: variance of model `pred` AND of residual
│   │                               (future_1d_O2O_RET − pred) by certain/uncertain group
│   ├── uncertainty_word_counts.py  frequency of each uncertainty word across the corpus
│   ├── single_year_demo.py         2012-only demo with sample headlines printed
│   └── results/                    CSV outputs from the scripts above
│
├── rewriting/                  headline rewriting pipelines
│   ├── flip_pipeline.py            library: flip certainty (more <-> less)
│   ├── exaggerate_pipeline.py      library: push existing direction further
│   ├── flip_demo.py                runner: stream a few flips to stdout
│   ├── flip_all_to_csv.py          runner: flip every headline → results/output_variants.csv
│   ├── flip_streaming.py           runner: small streaming demo (uses flan-t5-large)
│   ├── exaggerate_to_csv.py        runner: exaggerate first 500 headlines (pure regex)
│   ├── llm_flip_simulator.py       library: LLM-based flip with retry + regex fallback
│   └── results/                    certainty_exaggerated.csv etc
│
├── archive/                    stale or unrelated scripts kept for reference
│   ├── d.py                    1-line parquet smoke test
│   ├── r1.py                   random-forest regression sim, unrelated to news
│   └── extra/                  older drafts of the rewriting pipeline
│
└── README.md
```

## Notes

- **Scripts in `lexicon_analysis/` and `rewriting/` resolve their data paths via
  `Path(__file__).parent.parent / "data" / ...`**, so they run from any cwd.
- **`ret3day_variance.py` reports realized 3-day return variance** (`Ret3Day` column,
  already in the data). It is *not* a forecasted variance. For predicted returns,
  use the `pred` column in `data/predictions/`.
- **`exaggerate_pipeline.py` is pure regex** — no LLM is loaded. The `gen` argument
  is unused.
- **`flip_pipeline.py` defines `HFGenerator`** but `generate_certainty_variants_simple`
  also uses pure regex. Only `flip_demo.py` and `flip_streaming.py` actually load
  a model (`google/flan-t5-base` / `flan-t5-large`) — and even there the model
  output isn't used for the verb swap. The `HFGenerator()` calls in those runners
  can be deleted if you only need the regex flip.
- **`ret3day_mean.py` is a strict subset of `ret3day_variance.py`** (the latter
  computes both mean and variance). Consider deleting `ret3day_mean.py`.
