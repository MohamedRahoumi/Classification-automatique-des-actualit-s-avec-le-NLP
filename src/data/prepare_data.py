import argparse
import os
import sys

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

from src.data.bpe import BPE
from src.data.load_dataset import load_data
from src.data.prepare import prepare_data
from src.data.preprocessing import (
    compare_transformations,
    lemmatization,
    normalize_text,
    remove_stopwords,
    stemming,
    word_tokenize,
)


LABELS = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}


def explore_dataset(dataset):
    df = dataset["train"].to_pandas()
    df["category"] = df["label"].map(LABELS)

    print("Distribution des categories :")
    print(df["category"].value_counts())
    print("\nValeurs manquantes :")
    print(df.isnull().sum())
    print("\nTextes vides :", df["text"].str.strip().eq("").sum())
    print("Doublons :", df.duplicated().sum())

    return df


def preprocess_texts(texts):
    normalized = [normalize_text(text) for text in texts]
    without_stopwords = [remove_stopwords(text) for text in normalized]
    stemmed = [stemming(text) for text in without_stopwords]
    lemmatized = [lemmatization(text) for text in without_stopwords]
    tokens = [word_tokenize(text) for text in normalized]

    return normalized, without_stopwords, stemmed, lemmatized, tokens


def apply_bpe(texts, num_merges=10):
    corpus = " ".join(texts)
    bpe = BPE(num_merges=num_merges)
    bpe.train(corpus)

    return bpe


def main(sample_size=1000):
    dataset = load_data()
    df = explore_dataset(dataset)

    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data(dataset)

    print("\nTailles des ensembles :")
    print("Train      :", len(X_train))
    print("Validation :", len(X_val))
    print("Test       :", len(X_test))

    sample_texts = list(X_train[:sample_size])
    normalized, _, stemmed, lemmatized, tokens = preprocess_texts(sample_texts)

    print("\nComparaison des transformations (premier article) :")
    compare_transformations(sample_texts[0])
    print("Stemming (lot)      :", stemmed[0])
    print("Lemmatization (lot) :", lemmatized[0])

    print("\nTokens (mots) :", tokens[0])
    bpe = apply_bpe(normalized)
    print("Tokens (sous-mots) :", bpe.tokenize(tokens[0][0]) if tokens[0] else [])

    print("\nCategories numeriques :", LABELS)
    print("Labels d'entrainement :", sorted(set(y_train)))

    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Etape 1 - preparation du dataset AG News")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=1000,
        help="Nombre d'articles utilises pour comparer les transformations"
    )
    args = parser.parse_args()

    main(sample_size=args.sample_size)
