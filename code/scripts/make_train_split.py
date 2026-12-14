import pandas as pd


def make_train_split(df: pd.DataFrame, split=0.2):
    df["u"] = df["user"].astype("category").cat.codes
    df["i"] = df["artist"].astype("category").cat.codes
    artists = pd.Series(
        df["artist"].astype("category").cat.categories, name="artist"
    ).to_frame()
    df = df.drop(columns=["user"])
    test = df.groupby("u").sample(frac=split, random_state=42)
    train = df.drop(test.index)
    return train, test


if __name__ == "__main__":
    df = pd.read_parquet("data/prepped/data.parquet")
    train, test = make_train_split(df, split=0.2)
    test.to_parquet("data/prepped/test.parquet", index=False)
    train.to_parquet("data/prepped/train.parquet", index=False)
