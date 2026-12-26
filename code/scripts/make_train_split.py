import pandas as pd
from utils import make_train_split

if __name__ == "__main__":
    df = pd.read_parquet("data/prepped/data.parquet")
    train, test = make_train_split(df, split=0.2)
    test.to_parquet("data/prepped/test.parquet", index=False)
    train.to_parquet("data/prepped/train.parquet", index=False)
