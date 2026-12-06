import os
import sys

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

from gensim.models import Word2Vec

from src.data.load_dataset import load_data
from src.data.prepare import prepare_data
from src.data.preprocessing import normalize_text, word_tokenize


def train_skipgram(texts, vector_size=100, window=5, min_count=2, workers=4):
    sentences = [word_tokenize(normalize_text(text)) for text in texts]

    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        sg=1,
    )

    return model


def main():
    dataset = load_data()
    X_train, _, _, _, _, _ = prepare_data(dataset)

    model_skipgram = train_skipgram(X_train)
    output_dir = os.path.join(
            os.path.dirname(__file__), "..", "..", "models", "word2vec"
        )
    
    os.makedirs(output_dir, exist_ok=True)
    
    model_path = os.path.join(output_dir, "word2vec_skipgram.model")

    model_skipgram.save(model_path)
    print("Taille du vocabulaire :", len(model_skipgram.wv))
    print("Dimension :", model_skipgram.vector_size)

    return model_skipgram


if __name__ == "__main__":
    main()
