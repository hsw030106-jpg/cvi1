import pandas as pd
from pathlib import Path
from typing import List

def _drop_all_na_cols(df: pd.DataFrame) -> pd.DataFrame:
    all_na = [c for c in df.columns if df[c].isna().all()]
    return df.drop(columns=all_na) if all_na else df

def write_rows(rows: List[dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    _drop_all_na_cols(df).to_csv(path, index=False)

def append_rows(rows: List[dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df = _drop_all_na_cols(pd.DataFrame(rows))
    if Path(path).exists():
        df0 = pd.read_csv(path)
        # 对齐公共列，避免 dtype/空列问题
        common = sorted(set(df0.columns) | set(df.columns))
        df0 = df0.reindex(columns=common)
        df  = df.reindex(columns=common)
        pd.concat([df0, df], ignore_index=True).to_csv(path, index=False)
    else:
        df.to_csv(path, index=False)