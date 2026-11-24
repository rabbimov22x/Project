from pathlib import Path

import kagglehub
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"


def download_usa_real_estate():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_path = Path(kagglehub.dataset_download(
        "ahmedshahriarsakib/usa-real-estate-dataset"
    ))

    source_files = list(downloaded_path.glob("*.csv"))
    if len(source_files) != 1:
        raise RuntimeError(
            f"Expected one CSV in the Kaggle download, found: {source_files}"
        )

    destination = DATA_DIR / "USARealEstate.csv"
    frame = pd.read_csv(source_files[0])
    frame.to_csv(destination, index=False)
    print(f"Saved {len(frame):,} rows to {destination}")


if __name__ == "__main__":
    download_usa_real_estate()
