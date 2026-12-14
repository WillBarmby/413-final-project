from pathlib import Path

from utils import load_data

if __name__ == "__main__":
    input_path = Path("data/raw/usersha1-artmbid-artname-plays.tsv")
    output_dir = Path("data/prepped")
    output_dir.mkdir(parents=True, exist_ok=True)
    dest_path = output_dir / "data.parquet"

    load_data(input=input_path, listener_min=20, user_min=10, parquet_path=dest_path)
