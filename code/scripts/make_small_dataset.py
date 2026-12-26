from pathlib import Path

import numpy as np
import pandas as pd
from utils import make_train_split

Path("data/prepped/small").mkdir(parents=True, exist_ok=True)

# It's important that I only pull from the training data so we don't bleed the test.
df = pd.read_parquet("data/prepped/data.parquet")
train, _ = make_train_split(df=df, split=0.2)

# makes our small
rng = np.random.default_rng(42)
all_users = np.asarray(train["u"].unique())
users = rng.choice(a=all_users, size=int(0.2 * len(all_users)), replace=False)
small = train[train["u"].isin(users)].copy()
small["u"] = small["u"].astype("category").cat.codes  # relabels from 0,1...

val = small.groupby("u").sample(frac=0.2, random_state=42)
small.drop(val.index).to_parquet("data/prepped/small/train_small.parquet", index=False)
val.to_parquet("data/prepped/small/val_small.parquet")
