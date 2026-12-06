import logging
import os
import sys
from collections import Counter

import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
logging.getLogger("tensorflow").setLevel(logging.ERROR)

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

from mittens.np_mittens import GloVe

from src.data.load_dataset import load_data
from src.data.prepare import prepare_data
from src.data.preprocessing import normalize_text, word_tokenize


def build_cooccurrence(sentences, vocabulary, window=5):
    word_to_index = {word: index for index, word in enumerate(vocabulary)}
    matrix = np.zeros((len(vocabulary), len(vocabulary)), dtype=np.float32)

    for sentence in sentences:
        indices = [word_to_index[word] for word in sentence if word in word_to_index]

        for position, center in enumerate(indices):
            start = max(0, position - window)
            end = min(len(indices), position + window + 1)

            for context_position in range(start, end):
                if context_position != position:
                    matrix[center, indices[context_position]] += 1

    return matrix


def train_glove(texts, vector_size=100, window=5, vocab_size=3000, epochs=30):
    sentences = [word_tokenize(normalize_text(text)) for text in texts]
    counts = Counter(word for sentence in sentences for word in sentence)
    vocabulary = [word for word, _ in counts.most_common(vocab_size)]

    matrix = build_cooccurrence(sentences, vocabulary, window)

    model = GloVe(n=vector_size, max_iter=epochs, display_progress=0)
    vectors = model.fit(matrix)

    return {word: vectors[index] for index, word in enumerate(vocabulary)}


def get_vector(word, embeddings):
    if word in embeddings:
        return embeddings[word]

    return np.zeros(len(next(iter(embeddings.values()))))


def main():
    dataset = load_data()
    X_train, _, _, _, _, _ = prepare_data(dataset)

    embeddings = train_glove(X_train)

    print("Taille du vocabulaire :", len(embeddings))
    print("Dimension :", len(next(iter(embeddings.values()))))

    return embeddings


if __name__ == "__main__":
    main()
