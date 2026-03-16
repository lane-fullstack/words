from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NLTK_DATA_DIR = ROOT / ".nltk_data"
DATA_DIR = ROOT / "data"

import eng_to_ipa as ipa  # type: ignore
from deep_translator import GoogleTranslator  # type: ignore
import nltk  # type: ignore
from nltk.corpus import wordnet as wn  # type: ignore

WORDS_FILE = DATA_DIR / "active_words.txt"
OUTPUT_FILE = DATA_DIR / "active_words_glossary.md"
TRANSLATION_CACHE_FILE = DATA_DIR / "translation_cache.json"

nltk.data.path.insert(0, str(NLTK_DATA_DIR))


FUNCTION_WORDS = {
    "preposition": {
        "per",
        "toward",
        "upon",
        "beyond",
        "throughout",
        "unless",
        "otherwise",
        "apart",
        "alongside",
    },
    "conjunction": {
        "therefore",
        "thus",
        "despite",
        "except",
    },
    "adverb": {
        "indeed",
        "particularly",
        "generally",
        "obviously",
        "anyway",
        "completely",
        "easily",
        "immediately",
        "directly",
        "highly",
        "absolutely",
        "slightly",
        "overall",
        "regular",
        "eventually",
        "faithfully",
        "gently",
        "alright",
    },
}


CATEGORY_TITLES = {
    "基础连接与功能词": "常见连接词、介词、功能副词等基础表达。",
    "名词": "主要作为名词使用的词。",
    "动词": "主要表示动作、变化或过程的词。",
    "形容词": "主要表示性质、状态、评价或特征的词。",
    "副词": "主要表示方式、程度、频率或语气的词。",
    "其他": "多词性或无法稳定判定词性的词。",
}


def read_words() -> list[str]:
    return [line.strip() for line in WORDS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_cache() -> dict[str, str]:
    if not TRANSLATION_CACHE_FILE.exists():
        return {}
    return json.loads(TRANSLATION_CACHE_FILE.read_text(encoding="utf-8"))


def save_cache(cache: dict[str, str]) -> None:
    TRANSLATION_CACHE_FILE.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def clean_translation(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    text = text.replace("；", " / ").replace(";", " / ")
    text = text.replace("，", " / ").replace(",", " / ")
    return text


def translate_words(words: list[str]) -> dict[str, str]:
    cache = load_cache()
    missing = [word for word in words if word not in cache]
    if missing:
        translator = GoogleTranslator(source="en", target="zh-CN")
        batch_size = 40
        for start in range(0, len(missing), batch_size):
            batch = missing[start:start + batch_size]
            try:
                translated = translator.translate_batch(batch)
                for word, meaning in zip(batch, translated):
                    cache[word] = clean_translation(meaning)
            except Exception:
                for word in batch:
                    try:
                        cache[word] = clean_translation(translator.translate(word))
                    except Exception:
                        cache[word] = ""
            save_cache(cache)
            time.sleep(0.6)
        save_cache(cache)
    return cache


def format_ipa(word: str) -> str:
    result = ipa.convert(word)
    result = result.replace("*", "")
    result = re.sub(r"\s+", " ", result).strip()
    if not result:
        return "-"
    return f"/{result}/"


def ensure_nltk_data() -> None:
    try:
        wn.ensure_loaded()
    except LookupError as exc:
        raise RuntimeError(
            "Missing NLTK WordNet data. Run `uv run python bootstrap_nltk.py` to install it into .nltk_data."
        ) from exc


def classify_word(word: str) -> str:
    for label, bucket in FUNCTION_WORDS.items():
        if word in bucket:
            return "基础连接与功能词"
    pos_overrides = {
        "academic": "形容词",
        "appropriate": "形容词",
        "aware": "形容词",
        "beyond": "基础连接与功能词",
        "central": "形容词",
        "complex": "形容词",
        "directly": "副词",
        "economic": "形容词",
        "effective": "形容词",
        "federal": "形容词",
        "female": "形容词",
        "financial": "形容词",
        "foreign": "形容词",
        "functional": "形容词",
        "gentle": "形容词",
        "huge": "形容词",
        "independent": "形容词",
        "legal": "形容词",
        "majority": "名词",
        "medical": "形容词",
        "modern": "形容词",
        "negative": "形容词",
        "normal": "形容词",
        "official": "形容词",
        "organic": "形容词",
        "overall": "副词",
        "particular": "形容词",
        "political": "形容词",
        "positive": "形容词",
        "primary": "形容词",
        "professional": "形容词",
        "ready": "形容词",
        "regular": "形容词",
        "responsible": "形容词",
        "royal": "形容词",
        "serious": "形容词",
        "specific": "形容词",
        "traditional": "形容词",
        "ugly": "形容词",
        "wonderful": "形容词",
    }
    if word in pos_overrides:
        return pos_overrides[word]

    if word.endswith("ly"):
        return "副词"

    adjective_suffixes = (
        "able", "ible", "al", "ful", "ic", "ive", "less", "ous", "ish", "ary", "ory", "ent", "ant"
    )
    noun_suffixes = (
        "tion", "sion", "ment", "ness", "ity", "ship", "ance", "ence", "ism", "age", "ery", "hood", "dom"
    )
    verb_suffixes = ("ize", "ise", "fy", "en")

    if word.endswith(adjective_suffixes):
        return "形容词"
    if word.endswith(noun_suffixes):
        return "名词"
    if word.endswith(verb_suffixes):
        return "动词"

    synsets = wn.synsets(word)
    if not synsets:
        return "其他"

    counts = {"n": 0, "v": 0, "a": 0, "r": 0}
    for synset in synsets:
        pos = synset.pos()
        if pos == "s":
            pos = "a"
        if pos in counts:
            counts[pos] += 1

    best_pos, best_count = max(counts.items(), key=lambda item: item[1])
    if best_count == 0:
        return "其他"

    pos_to_category = {
        "n": "名词",
        "v": "动词",
        "a": "形容词",
        "r": "副词",
    }
    return pos_to_category.get(best_pos, "其他")


def table_lines(entries: list[dict[str, str]]) -> list[str]:
    lines = [
        "| 单词 | 美式音标 | 简单中文含义 | 单词 | 美式音标 | 简单中文含义 |",
        "|---|---|---|---|---|---|",
    ]
    for index in range(0, len(entries), 2):
        left = entries[index]
        right = entries[index + 1] if index + 1 < len(entries) else {"word": "", "ipa": "", "meaning": ""}
        lines.append(
            f"| {left['word']} | {left['ipa']} | {left['meaning']} | "
            f"{right['word']} | {right['ipa']} | {right['meaning']} |"
        )
    return lines


def build_markdown(words: list[str], translations: dict[str, str]) -> str:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for word in words:
        category = classify_word(word)
        grouped[category].append(
            {
                "word": word,
                "ipa": format_ipa(word),
                "meaning": translations.get(word, "") or "-",
            }
        )

    order = [
        "基础连接与功能词",
        "名词",
        "动词",
        "形容词",
        "副词",
        "其他",
    ]

    lines = [
        "# Word 分类词表",
        "",
        f"- 词表来源: `{WORDS_FILE.relative_to(ROOT).as_posix()}`",
        "- 标注内容: 分类、近似美式音标、简单中文含义",
        "- 表格格式: 每行 2 个单词",
        "",
    ]

    total = 0
    for category in order:
        entries = sorted(grouped.get(category, []), key=lambda item: item["word"])
        if not entries:
            continue
        total += len(entries)
        lines.append(f"## {category}")
        lines.append("")
        lines.append(CATEGORY_TITLES[category])
        lines.append("")
        lines.extend(table_lines(entries))
        lines.append("")

    lines.append(f"> 共收录 {total} 个单词。")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ensure_nltk_data()
    words = read_words()
    translations = translate_words(words)
    markdown = build_markdown(words, translations)
    OUTPUT_FILE.write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
