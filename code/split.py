import pandas as pd

if __name__ == "__main__":
    df = pd.read_parquet("data/filtered.parquet")
    df["u"] = df["user"].astype("category").cat.codes
    df["i"] = df["artist"].astype("category").cat.codes
    artists = pd.Series(
        df["artist"].astype("category").cat.categories, name="artist"
    ).to_frame()
    df = df.drop(columns=["user"])
    test = df.groupby("u").sample(frac=0.2, random_state=42)
    train = df.drop(test.index)
    test.to_parquet("data/test.parquet", index=False)
    train.to_parquet("data/train.parquet", index=False)
    artists.to_parquet("data/artists.parquet", index=False)
