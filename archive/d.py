import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

PQ = Path(__file__).resolve().parent.parent / "data" / "news_pq" / "filtered_single_ric_alerts_with_ret_1996.pq"

table = pq.read_table(PQ)
df = table.to_pandas()
print(df.head(9))
