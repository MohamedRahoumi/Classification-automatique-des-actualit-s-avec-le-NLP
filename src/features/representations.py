import os
import sys
from collections import Counter

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

from src.data.load_dataset import load_data
from src.data.prepare import prepare_data
from src.data.preprocessing import normalize_text, word_tokenize


UNK_TOKEN = "<unk>"


def build_vocabulary(texts, min_freq=2):
    counts = Counter()

    for text in texts:
        counts.update(word_tokenize(normalize_text(text)))

    words = sorted(word for word, count in counts.items() if count >= min_freq)

    vocabulary = {UNK_TOKEN: 0}

    for index, word in enumerate(words, start=1):
        vocabulary[word] = index

    return vocabulary


def token_to_one_hot(token, vocabulary):
    vector = [0] * len(vocabulary)
    index = vocabulary.get(token, vocabulary[UNK_TOKEN])
    vector[index] = 1

    return vector


def text_to_one_hot(text, vocabulary):
    tokens = word_tokenize(normalize_text(text))

    return [token_to_one_hot(token, vocabulary) for token in tokens]


def main():
    dataset = load_data()
    X_train, X_val, X_test, _, _, _ = prepare_data(dataset)

    vocabulary = build_vocabulary(X_train)
    X_train_encoded = [text_to_one_hot(text, vocabulary) for text in X_train]
    X_val_encoded = [text_to_one_hot(text, vocabulary) for text in X_val]
    X_test_encoded = [text_to_one_hot(text, vocabulary) for text in X_test]

    print("Taille du vocabulaire :", len(vocabulary))
    print("Train :", len(X_train_encoded))
    print("Validation :", len(X_val_encoded))
    print("Test :", len(X_test_encoded))

    return vocabulary, X_train_encoded, X_val_encoded, X_test_encoded


if __name__ == "__main__":
    main()
