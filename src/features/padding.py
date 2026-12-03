import os
import sys

import numpy as np

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

from src.data.load_dataset import load_data
from src.data.prepare import prepare_data
from src.features.sequences import PAD_ID, build_vocabulary, text_to_sequence


def pad_truncate(sequence, max_length):
    sequence = sequence[:max_length]

    return sequence + [PAD_ID] * (max_length - len(sequence))


def build_padded_sequences(X_train, X_val, X_test, min_freq=2):
    vocabulary = build_vocabulary(X_train, min_freq)

    train_sequences = [text_to_sequence(text, vocabulary) for text in X_train]
    max_length = max(len(sequence) for sequence in train_sequences)

    X_train_padded = np.array(
        [pad_truncate(sequence, max_length) for sequence in train_sequences],
        dtype=np.int32,
    )
    X_val_padded = np.array(
        [
            pad_truncate(text_to_sequence(text, vocabulary), max_length)
            for text in X_val
        ],
        dtype=np.int32,
    )
    X_test_padded = np.array(
        [
            pad_truncate(text_to_sequence(text, vocabulary), max_length)
            for text in X_test
        ],
        dtype=np.int32,
    )

    return vocabulary, X_train_padded, X_val_padded, X_test_padded, max_length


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
