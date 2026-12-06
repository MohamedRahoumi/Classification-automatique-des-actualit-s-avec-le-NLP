import os
import sys

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

from sklearn.feature_extraction.text import CountVectorizer

from src.data.load_dataset import load_data
from src.data.prepare import prepare_data
from src.data.preprocessing import normalize_text, word_tokenize


def build_bow(X_train, X_val, X_test):
    vectorizer = CountVectorizer(
        preprocessor=normalize_text,
        tokenizer=word_tokenize,
        token_pattern=None,
        min_df=2,
    )

    X_train_bow = vectorizer.fit_transform(X_train)
    X_val_bow = vectorizer.transform(X_val)
    X_test_bow = vectorizer.transform(X_test)

    return vectorizer, X_train_bow, X_val_bow, X_test_bow


def main():
    dataset = load_data()
    X_train, X_val, X_test, _, _, _ = prepare_data(dataset)

    vectorizer, X_train_bow, X_val_bow, X_test_bow = build_bow(
        X_train, X_val, X_test
    )

    print("Taille du vocabulaire :", len(vectorizer.vocabulary_))
    print("Train :", X_train_bow.shape)
    print("Validation :", X_val_bow.shape)
    print("Test :", X_test_bow.shape)

    return vectorizer, X_train_bow, X_val_bow, X_test_bow


if __name__ == "__main__":
    main()
