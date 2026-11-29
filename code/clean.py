import pandas as pd


def load_data():
    df = pd.read_csv(
        "data/usersha1-artmbid-artname-plays.tsv",
        sep="\t",
        header=None,
        names=["user", "mbid", "artist", "plays"],
        quoting=3,
        on_bad_lines="skip",
    )
    df = df.dropna(subset=["artist"])
    df["artist"] = df["artist"].str.strip().str.lower()
    df = df[(df["artist"] != "") & (df["plays"] > 0)]
    df = df.groupby(["user", "artist"], as_index=False)["plays"].sum()

    # Filter the df by artist listener count, keeping only artists with at least 20 listeners
    listeners = df["artist"].value_counts()
    keep = listeners[listeners >= 20].index
    df = df[df["artist"].isin(keep)]

    # Filter by users with at least 10 artists listened to
    users = df["user"].value_counts()
    keep = users[users >= 10].index
    df = df[df["user"].isin(keep)]
    df.to_parquet("data/filtered.parquet", index=False)
    return df


if __name__ == "__main__":
    df = load_data()
