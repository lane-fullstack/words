from __future__ import annotations

from pathlib import Path

import nltk


ROOT = Path(__file__).resolve().parent
NLTK_DATA_DIR = ROOT / ".nltk_data"


def main() -> None:
    NLTK_DATA_DIR.mkdir(exist_ok=True)
    nltk.download("wordnet", download_dir=str(NLTK_DATA_DIR))
    nltk.download("omw-1.4", download_dir=str(NLTK_DATA_DIR))


if __name__ == "__main__":
    main()
