"""Download Rossmann Store Sales dataset (train.csv & store.csv)."""
from pathlib import Path
import urllib.request

BASE = "https://raw.githubusercontent.com/RPI-DATA/tutorials-intro/master/rossmann-store-sales/rossmann-store-sales/"
OUT = Path(__file__).resolve().parent / "raw"
OUT.mkdir(parents=True, exist_ok=True)
if __name__ == "__main__":
    for fn in ["store.csv", "train.csv"]:
        dest = OUT / fn
        if not dest.exists():
            print(f"Downloading {fn}...")
            urllib.request.urlretrieve(BASE + fn, dest)
    print("Rossmann CSVs ready in", OUT)
