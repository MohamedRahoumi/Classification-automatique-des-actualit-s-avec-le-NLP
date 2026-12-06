import os
import sys
from collections import Counter

import numpy as np

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

from src.data.load_dataset import load_data
from src.data.prepare import prepare_data
from src.data.preprocessing import normalize_text, word_tokenize


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_ID = 0
UNK_ID = 1


def build_vocabulary(texts, min_freq=2):
    counts = Counter()

    for text in texts:
        counts.update(word_tokenize(normalize_text(text)))

    words = [word for word, count in counts.most_common() if count >= min_freq]

    vocabulary = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}

    for index, word in enumerate(words, start=2):
        vocabulary[word] = index

    return vocabulary


def text_to_sequence(text, vocabulary):
    tokens = word_tokenize(normalize_text(text))

    return [vocabulary.get(token, UNK_ID) for token in tokens]


def pad_sequence(sequence, max_length):
    sequence = sequence[:max_length]

    return sequence + [PAD_ID] * (max_length - len(sequence))


def build_sequences(X_train, X_val, X_test, min_freq=2):
    vocabulary = build_vocabulary(X_train, min_freq)

    train_sequences = [text_to_sequence(text, vocabulary) for text in X_train]
    max_length = max(len(sequence) for sequence in train_sequences)

    X_train_seq = np.array(
        [pad_sequence(sequence, max_length) for sequence in train_sequences],
        dtype=np.int32,
    )
    X_val_seq = np.array(
        [
            pad_sequence(text_to_sequence(text, vocabulary), max_length)
            for text in X_val
        ],
        dtype=np.int32,
    )
    X_test_seq = np.array(
        [
            pad_sequence(text_to_sequence(text, vocabulary), max_length)
            for text in X_test
        ],
        dtype=np.int32,
    )

    return vocabulary, X_train_seq, X_val_seq, X_test_seq, max_length


def main():
    dataset = load_data()
    X_train, X_val, X_test, _, _, _ = prepare_data(dataset)

    vocabulary, X_train_seq, X_val_seq, X_test_seq, max_length = build_sequences(
        X_train, X_val, X_test
    )

    print("Taille du vocabulaire :", len(vocabulary))
    print("Longueur maximale :", max_length)
    print("Train :", X_train_seq.shape)
    print("Validation :", X_val_seq.shape)
    print("Test :", X_test_seq.shape)

    return vocabulary, X_train_seq, X_val_seq, X_test_seq


if __name__ == "__main__":
    main()
