import os
import sys
from collections import Counter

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


def build_word_index(texts, min_freq=2):
    counts = Counter()

    for text in texts:
        counts.update(word_tokenize(normalize_text(text)))

    words = [word for word, count in counts.most_common() if count >= min_freq]

    word_index = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}

    for index, word in enumerate(words, start=2):
        word_index[word] = index

    return word_index


def text_to_ids(text, word_index):
    tokens = word_tokenize(normalize_text(text))

    return [word_index.get(token, UNK_ID) for token in tokens]


def main():
    dataset = load_data()
    X_train, X_val, X_test, _, _, _ = prepare_data(dataset)

    word_index = build_word_index(X_train)

    X_train_ids = [text_to_ids(text, word_index) for text in X_train]
    X_val_ids = [text_to_ids(text, word_index) for text in X_val]
    X_test_ids = [text_to_ids(text, word_index) for text in X_test]

    print("Taille du vocabulaire :", len(word_index))
    print("Train :", len(X_train_ids))
    print("Validation :", len(X_val_ids))
    print("Test :", len(X_test_ids))

    return word_index, X_train_ids, X_val_ids, X_test_ids


if __name__ == "__main__":
    main()
