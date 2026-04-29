"""
Module 6 Week A — Integration: Entity Analysis Pipeline
Run: python entity_analysis.py
"""

import unicodedata
from collections import Counter
from itertools import combinations

import pandas as pd
import matplotlib.pyplot as plt
import spacy


def load_corpus(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset."""
    return pd.read_csv(filepath)


def preprocess_corpus(df):
    """Add a language-aware processed_text column."""
    corpus = df.copy()

    def normalize_text(text):
        if pd.isna(text):
            return ""
        return unicodedata.normalize("NFC", str(text))

    processed = []

    for _, row in corpus.iterrows():
        normalized = normalize_text(row["text"])

        if row["language"] == "en":
            processed.append(normalized)
        elif row["language"] == "ar":
            processed.append(normalized)
        else:
            processed.append(normalized)

    corpus["processed_text"] = processed
    return corpus


def run_ner_pipeline(df, nlp):
    """Run spaCy NER on English rows."""
    english_df = df[df["language"] == "en"].copy()

    rows = []

    for doc, row in zip(
        nlp.pipe(english_df["text"].astype(str), batch_size=32),
        english_df.itertuples(index=False)
    ):
        for ent in doc.ents:
            rows.append({
                "text_id": row.id,
                "entity_text": ent.text.strip(),
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char
            })

    return pd.DataFrame(
        rows,
        columns=["text_id", "entity_text", "entity_label", "start_char", "end_char"]
    )


def aggregate_entity_stats(entity_df, articles_df):
    """Compute frequency, co-occurrence, and per-category statistics."""

    if entity_df.empty:
        return {
            "top_entities": pd.DataFrame(columns=["entity_text", "entity_label", "count"]),
            "label_counts": {},
            "co_occurrence": pd.DataFrame(columns=["entity_a", "entity_b", "co_count"]),
            "per_category": pd.DataFrame(columns=["category", "entity_label", "count"])
        }

    top_entities = (
        entity_df
        .groupby(["entity_text", "entity_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(20)
    )

    label_counts = entity_df["entity_label"].value_counts().to_dict()

    co_counter = Counter()

    for _, group in entity_df.groupby("text_id"):
        unique_entities = sorted(set(group["entity_text"].dropna()))

        for entity_a, entity_b in combinations(unique_entities, 2):
            co_counter[(entity_a, entity_b)] += 1

    co_occurrence = pd.DataFrame(
        [
            {
                "entity_a": pair[0],
                "entity_b": pair[1],
                "co_count": count
            }
            for pair, count in co_counter.items()
        ]
    )

    if not co_occurrence.empty:
        co_occurrence = (
            co_occurrence
            .sort_values("co_count", ascending=False)
            .head(50)
        )
    else:
        co_occurrence = pd.DataFrame(columns=["entity_a", "entity_b", "co_count"])

    merged = entity_df.merge(
        articles_df[["id", "category"]],
        left_on="text_id",
        right_on="id",
        how="left"
    )

    per_category = (
        merged
        .groupby(["category", "entity_label"])
        .size()
        .reset_index(name="count")
        .sort_values(["category", "count"], ascending=[True, False])
    )

    print("\nSummary Statistics")
    print("------------------")
    print(f"Total entities extracted: {len(entity_df)}")
    print(f"Unique entities: {entity_df['entity_text'].nunique()}")
    print(f"Entity labels: {label_counts}")
    print(f"Co-occurring pairs: {len(co_occurrence)}")

    return {
        "top_entities": top_entities,
        "label_counts": label_counts,
        "co_occurrence": co_occurrence,
        "per_category": per_category
    }


def visualize_entity_distribution(stats, output_path="entity_distribution.png"):
    """Create a horizontal bar chart of the top 20 entities."""
    top_entities = stats["top_entities"].copy()

    if top_entities.empty:
        print("No entities available for visualization.")
        return

    top_entities = top_entities.sort_values("count", ascending=True)

    plt.figure(figsize=(12, 8))

    labels = top_entities["entity_text"] + " (" + top_entities["entity_label"] + ")"

    plt.barh(labels, top_entities["count"])

    plt.xlabel("Frequency")
    plt.ylabel("Entity")
    plt.title("Top 20 Most Frequent Entities")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def generate_report(stats, co_occurrence):
    """Generate a structured text summary from computed statistics only."""
    report = []

    report.append("ENTITY ANALYSIS REPORT")
    report.append("=" * 50)

    report.append("\n1. Entity Counts by Type")
    report.append("-" * 30)

    for label, count in stats["label_counts"].items():
        report.append(f"{label}: {count}")

    report.append("\n2. Top 5 Most Frequent Entities")
    report.append("-" * 30)

    for _, row in stats["top_entities"].head(5).iterrows():
        report.append(
            f"{row['entity_text']} ({row['entity_label']}): {row['count']}"
        )

    report.append("\n3. Top 3 Co-occurring Entity Pairs")
    report.append("-" * 30)

    if co_occurrence is not None and not co_occurrence.empty:
        for _, row in co_occurrence.head(3).iterrows():
            report.append(
                f"{row['entity_a']} + {row['entity_b']}: {row['co_count']}"
            )
    else:
        report.append("No co-occurring entity pairs found.")

    return "\n".join(report)


if __name__ == "__main__":
    nlp = spacy.load("en_core_web_sm")

    raw = load_corpus()

    if raw is not None:
        corpus = preprocess_corpus(raw)

        if corpus is not None:
            print(f"Corpus: {len(corpus)} articles")
            print(f"Languages: {corpus['language'].value_counts().to_dict()}")
            print(f"Categories: {corpus['category'].value_counts().to_dict()}")

            entities = run_ner_pipeline(corpus, nlp)

            if entities is not None:
                print(f"\nExtracted {len(entities)} entities")

                stats = aggregate_entity_stats(entities, corpus)

                if stats is not None:
                    print(f"\nLabel counts: {stats['label_counts']}")
                    print("\nTop 5 entities:")
                    print(stats["top_entities"].head())

                    print("\nPer-category counts (head):")
                    print(stats["per_category"].head())

                    visualize_entity_distribution(stats)
                    print("\nVisualization saved to entity_distribution.png")

                    report = generate_report(stats, stats.get("co_occurrence"))

                    if report is not None:
                        print(f"\n{'=' * 50}")
                        print(report)