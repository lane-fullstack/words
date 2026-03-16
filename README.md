# words-tools

Utilities for maintaining the word list, cache, and generated glossary files under `data/`.

## Use with uv

1. Install dependencies:

```bash
uv sync
```

2. Download NLTK data into the project-local `.nltk_data` directory:

```bash
uv run python bootstrap_nltk.py
```

3. Generate output files:

```bash
uv run python generate_word_glossary.py
uv run python generate_deleted_word_glossary.py
```

## Notes

- The scripts use the active Python environment managed by `uv`.
- `.nltk_data` contains the WordNet corpus used for word classification.
- `data/active_words.txt` is the current working word list.
- `data/deleted_words.txt` is the removed-word list.
- `data/original_words_backup.txt` is the original backup.
- `data/translation_cache.json` stores translation cache entries.
- `data/active_words_glossary.md` is the generated glossary for the active list.
- `data/deleted_words_glossary.md` is the generated glossary for the deleted list.
