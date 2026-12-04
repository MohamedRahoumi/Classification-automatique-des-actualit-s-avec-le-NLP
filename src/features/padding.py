import os
import sys

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

from src.data.load_dataset import load_data
from src.data.prepare import prepare_data

# Reexportes depuis sequences.py pour conserver les imports existants.
from src.features.sequences import (
    PAD_ID,
    build_sequences,
    build_vocabulary,
    pad_sequence,
    text_to_sequence,
)


def pad_truncate(sequence, max_length):
    return pad_sequence(sequence, max_length)


def build_padded_sequences(X_train, X_val, X_test, min_freq=2):
    return build_sequences(X_train, X_val, X_test, min_freq)


def main():
    dataset = load_data()
    X_train, X_val, X_test, _, _, _ = prepare_data(dataset)

    vocabulary, X_train_padded, X_val_padded, X_test_padded, max_length = (
        build_padded_sequences(X_train, X_val, X_test)
    )

    print("Taille du vocabulaire :", len(vocabulary))
    print("Longueur maximale :", max_length)
    print("Train :", X_train_padded.shape)
    print("Validation :", X_val_padded.shape)
    print("Test :", X_test_padded.shape)

    return vocabulary, X_train_padded, X_val_padded, X_test_padded


if __name__ == "__main__":
    main()
