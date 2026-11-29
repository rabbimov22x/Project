from pathlib import Path

import kagglehub
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"


def download_dataset(dataset_slug, expected_filename):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_path = Path(kagglehub.dataset_download(
        dataset_slug
    ))

    source_files = list(downloaded_path.glob("*.csv"))
    if len(source_files) != 1:
        raise RuntimeError(
            f"Expected one CSV in the Kaggle download, found: {source_files}"
        )

    destination = DATA_DIR / expected_filename
    frame = pd.read_csv(source_files[0])
    frame.to_csv(destination, index=False)
    print(f"Saved {len(frame):,} rows to {destination}")


def download_housing_prices():
    download_dataset("yasserh/housing-prices-dataset", "HousingPrices.csv")


def download_usa_real_estate():
    download_dataset("ahmedshahriarsakib/usa-real-estate-dataset", "USARealEstate.csv")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("housing", "usarealestate"), default="housing", nargs="?")
    choice = parser.parse_args().dataset
    if choice == "housing":
        download_housing_prices()
    else:
        download_usa_real_estate()
