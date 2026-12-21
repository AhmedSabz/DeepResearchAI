
from pathlib import Path
from urllib.request import urlretrieve
import zipfile
import hashlib
import ssl
import certifi
from urllib.request import urlopen
import shutil

DATA_DIR = Path("data")

DATASET_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/"
    "thakur/BEIR/datasets/scifact.zip"
)

EXPECTED_MD5 = "5f7d1de60b170fc8027bb7898e2efca1"


def download_dataset():

    DATA_DIR.mkdir(exist_ok=True)

    zip_path = DATA_DIR / "scifact.zip"

    if not zip_path.exists():

        print("Downloading SciFact dataset...")

        context = ssl.create_default_context(cafile=certifi.where())
        with urlopen(DATASET_URL,context=context) as response:
            with open(zip_path, "wb") as file:
                shutil.copyfileobj(response,file)


    checksum = hashlib.md5(
        zip_path.read_bytes()
    ).hexdigest()

    if checksum != EXPECTED_MD5:
        raise ValueError("Dataset checksum mismatch.")

    print("Extracting dataset...")

    with zipfile.ZipFile(zip_path, "r") as archive:

        archive.extractall(DATA_DIR)

    print("Dataset downloaded successfully.")

    print("Location:", DATA_DIR / "scifact")


if __name__ == "__main__":
    download_dataset()
