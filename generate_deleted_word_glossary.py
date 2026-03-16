from __future__ import annotations

from pathlib import Path

import generate_word_glossary as glossary


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
WORDS_FILE = DATA_DIR / "deleted_words.txt"
OUTPUT_FILE = DATA_DIR / "deleted_words_glossary.md"


def read_words() -> list[str]:
    return [line.strip() for line in WORDS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_markdown(words: list[str], translations: dict[str, str]) -> str:
    markdown = glossary.build_markdown(words, translations)
    markdown = markdown.replace("# Word 分类词表", "# Deleted Words 分类词表", 1)
    markdown = markdown.replace("`data/active_words.txt`", f"`{WORDS_FILE.relative_to(ROOT).as_posix()}`", 1)
    return markdown


def main() -> None:
    words = read_words()
    translations = glossary.load_cache()
    markdown = build_markdown(words, translations)
    OUTPUT_FILE.write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
