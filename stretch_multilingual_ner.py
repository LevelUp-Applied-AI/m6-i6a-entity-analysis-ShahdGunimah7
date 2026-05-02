"""
Module 6 Week A Stretch: Multilingual NER Comparison
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
import spacy
from transformers import pipeline


DATA_PATH = Path("data/climate_articles.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

SPACY_MODEL = "xx_ent_wiki_sm"
HF_MODEL = "Davlan/xlm-roberta-base-wikiann-ner"

MIN_TEXTS_PER_LANGUAGE = 20


@dataclass
class Entity:
    text: str
    label: str


def detect_text_column(df: pd.DataFrame) -> str:
    preferred_names = ["text", "article", "content", "body", "description"]

    for col in preferred_names:
        if col in df.columns:
            return col

    object_cols = df.select_dtypes(include="object").columns.tolist()
    if not object_cols:
        raise ValueError("No text-like column found in the dataset.")

    return max(object_cols, key=lambda c: df[c].astype(str).str.len().mean())


def contains_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", str(text)))


def word_count(text: str) -> int:
    return len(str(text).split())


def clean_entity_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def normalize_hf_label(label: str) -> str:
    label = label.replace("B-", "").replace("I-", "").strip()
    mapping = {
        "PER": "PER",
        "PERSON": "PER",
        "LOC": "LOC",
        "GPE": "LOC",
        "ORG": "ORG",
        "MISC": "MISC",
    }
    return mapping.get(label, label)


def normalize_spacy_label(label: str) -> str:
    mapping = {
        "PER": "PER",
        "PERSON": "PER",
        "LOC": "LOC",
        "GPE": "LOC",
        "ORG": "ORG",
        "MISC": "MISC",
        "NORP": "MISC",
        "FAC": "LOC",
    }
    return mapping.get(label, label)


def load_dataset(path: Path) -> tuple[pd.DataFrame, str]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    text_col = detect_text_column(df)

    df = df.dropna(subset=[text_col]).copy()
    df[text_col] = df[text_col].astype(str)
    df = df[df[text_col].str.strip().ne("")]

    return df, text_col


def sample_language_texts(df: pd.DataFrame, text_col: str) -> dict[str, list[str]]:
    df = df.copy()
    df["language"] = df[text_col].apply(lambda x: "Arabic" if contains_arabic(x) else "English")
    df["word_count"] = df[text_col].apply(word_count)

    # Prefer meaningful texts, not tiny snippets.
    df = df[df["word_count"] >= 5]

    samples = {}
    for language in ["English", "Arabic"]:
        lang_df = df[df["language"] == language].copy()

        if len(lang_df) < MIN_TEXTS_PER_LANGUAGE:
            raise ValueError(
                f"Need at least {MIN_TEXTS_PER_LANGUAGE} {language} texts, "
                f"but found only {len(lang_df)}."
            )

        samples[language] = lang_df.head(MIN_TEXTS_PER_LANGUAGE)[text_col].tolist()

    return samples


def run_spacy_ner(nlp, text: str) -> list[Entity]:
    doc = nlp(text)
    return [
        Entity(clean_entity_text(ent.text), normalize_spacy_label(ent.label_))
        for ent in doc.ents
        if clean_entity_text(ent.text)
    ]


def run_hf_ner(ner_pipeline, text: str) -> list[Entity]:
    results = ner_pipeline(text)

    entities = []
    for item in results:
        entity_text = clean_entity_text(item.get("word", ""))
        label = normalize_hf_label(item.get("entity_group", item.get("entity", "")))

        if entity_text:
            entities.append(Entity(entity_text, label))

    return entities


def analyze_texts(
    texts: list[str],
    extractor: Callable[[str], list[Entity]],
) -> dict:
    all_entities: list[Entity] = []
    per_text_counts = []
    examples_by_label = defaultdict(list)

    total_words = sum(word_count(text) for text in texts)

    for text in texts:
        entities = extractor(text)
        per_text_counts.append(len(entities))
        all_entities.extend(entities)

        for ent in entities:
            if len(examples_by_label[ent.label]) < 5:
                examples_by_label[ent.label].append(ent.text)

    label_counts = Counter(ent.label for ent in all_entities)

    examples = []
    seen = set()
    for ent in all_entities:
        key = (ent.text.lower(), ent.label)
        if key not in seen:
            examples.append(f"{ent.text} ({ent.label})")
            seen.add(key)
        if len(examples) == 3:
            break

    return {
        "texts_processed": len(texts),
        "total_words": total_words,
        "total_entities": len(all_entities),
        "entity_density_per_100_words": round((len(all_entities) / total_words) * 100, 2)
        if total_words
        else 0,
        "no_entity_texts": sum(1 for count in per_text_counts if count == 0),
        "no_entity_rate": round(
            sum(1 for count in per_text_counts if count == 0) / len(texts), 2
        ),
        "label_counts": dict(label_counts),
        "examples": examples,
        "examples_by_label": dict(examples_by_label),
    }


def build_comparison_table(results: dict) -> pd.DataFrame:
    all_labels = sorted(
        {
            label
            for language_results in results.values()
            for model_results in language_results.values()
            for label in model_results["label_counts"].keys()
        }
    )

    rows = []

    for language, language_results in results.items():
        for model_name, metrics in language_results.items():
            row = {
                "Language": language,
                "Model": model_name,
                "Texts Processed": metrics["texts_processed"],
                "Total Words": metrics["total_words"],
                "Total Entities": metrics["total_entities"],
                "Entity Density / 100 Words": metrics["entity_density_per_100_words"],
                "No-Entity Texts": metrics["no_entity_texts"],
                "No-Entity Rate": metrics["no_entity_rate"],
                "Example Entities": "; ".join(metrics["examples"]),
            }

            for label in all_labels:
                row[label] = metrics["label_counts"].get(label, 0)

            rows.append(row)

    return pd.DataFrame(rows)


def write_markdown_report(table: pd.DataFrame, results: dict) -> None:
    report_path = OUTPUT_DIR / "stretch_analysis.md"

    english_spacy = results["English"]["spaCy xx_ent_wiki_sm"]["examples"]
    arabic_spacy = results["Arabic"]["spaCy xx_ent_wiki_sm"]["examples"]
    english_hf = results["English"]["HF xlm-roberta WikiANN"]["examples"]
    arabic_hf = results["Arabic"]["HF xlm-roberta WikiANN"]["examples"]

    content = f"""# Multilingual NER Comparison

## Label Strategy

I used a mapped multilingual label schema for easier comparison:

| Original Labels | Mapped Label |
|---|---|
| PER / PERSON | PER |
| LOC / GPE / FAC | LOC |
| ORG | ORG |
| MISC / NORP | MISC |

This is useful because the multilingual spaCy model and Hugging Face WikiANN model do not use exactly the same label schema as English-only NER models.

## Comparison Table

{table.to_markdown(index=False)}

## Specific Examples from the Dataset

- English spaCy examples: {", ".join(english_spacy) if english_spacy else "No entities found"}
- Arabic spaCy examples: {", ".join(arabic_spacy) if arabic_spacy else "No entities found"}
- English Hugging Face examples: {", ".join(english_hf) if english_hf else "No entities found"}
- Arabic Hugging Face examples: {", ".join(arabic_hf) if arabic_hf else "No entities found"}

## Analysis Paragraph 1

Arabic entity recognition was more challenging than English in this dataset. In English, entities are often easier to detect because names of people, organizations, and places usually appear with capitalization. Arabic does not have capitalization, so the model has fewer visual clues for deciding whether a word is a named entity or just a normal noun. Arabic also has richer morphology, where prefixes and attached particles can make entity boundaries harder to detect. In the sample outputs above, the differences between English and Arabic examples show that Arabic entities may be missed, split incorrectly, or assigned broader labels such as LOC or MISC.

## Analysis Paragraph 2

For bilingual NLP applications in the MENA region, this means a single English-focused pipeline is not enough. Systems that process climate reports, government documents, news articles, or NGO reports in Jordan and the wider region need multilingual models, Arabic-aware preprocessing, and sometimes custom entity rules for recurring domain entities. The no-entity rate and entity density differences in the table show whether the model is equally useful across English and Arabic. If Arabic outputs are weaker, production systems should include human review, domain-specific fine-tuning, or rule-based support for important geographic, organizational, and environmental names.
"""

    report_path.write_text(content, encoding="utf-8")


def write_json_debug(results: dict) -> None:
    debug_path = OUTPUT_DIR / "ner_results_debug.json"
    debug_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    print("Loading dataset...")
    df, text_col = load_dataset(DATA_PATH)
    print(f"Detected text column: {text_col}")

    print("Sampling English and Arabic texts...")
    samples = sample_language_texts(df, text_col)

    print(f"English texts: {len(samples['English'])}")
    print(f"Arabic texts: {len(samples['Arabic'])}")

    print("Loading spaCy multilingual model...")
    nlp_spacy = spacy.load(SPACY_MODEL)

    print("Loading Hugging Face multilingual NER model...")
    hf_ner = pipeline(
        "ner",
        model=HF_MODEL,
        aggregation_strategy="simple",
    )

    extractors = {
        "spaCy xx_ent_wiki_sm": lambda text: run_spacy_ner(nlp_spacy, text),
        "HF xlm-roberta WikiANN": lambda text: run_hf_ner(hf_ner, text),
    }

    results = {}

    for language, texts in samples.items():
        results[language] = {}

        for model_name, extractor in extractors.items():
            print(f"Running {model_name} on {language} texts...")
            results[language][model_name] = analyze_texts(texts, extractor)

    comparison_table = build_comparison_table(results)

    csv_path = OUTPUT_DIR / "multilingual_ner_comparison.csv"
    md_table_path = OUTPUT_DIR / "multilingual_ner_comparison.md"

    comparison_table.to_csv(csv_path, index=False)
    md_table_path.write_text(comparison_table.to_markdown(index=False), encoding="utf-8")

    write_markdown_report(comparison_table, results)
    write_json_debug(results)

    print("\nDone.")
    print(f"Saved comparison CSV: {csv_path}")
    print(f"Saved markdown table: {md_table_path}")
    print(f"Saved analysis draft: {OUTPUT_DIR / 'stretch_analysis.md'}")
    print(f"Saved debug JSON: {OUTPUT_DIR / 'ner_results_debug.json'}")


if __name__ == "__main__":
    main()