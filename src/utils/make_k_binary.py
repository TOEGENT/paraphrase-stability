
from pathlib import Path
from sys import path
import pandas as pd
def make_k_binary(parquet_path,threshold):
    parquet_path = Path(parquet_path)
    df = pd.read_parquet(parquet_path)

    df["k_over_N"] = (df["k_over_N"] >= threshold).astype(int)
    parquet_path_binary = parquet_path.with_name(f"{parquet_path.stem}_binary{parquet_path.suffix}")

    df.to_parquet(parquet_path_binary, index=False)
    return parquet_path_binary
