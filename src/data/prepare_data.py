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



