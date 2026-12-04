import os
import sys

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

from src.features.word_index import main
import numpy as np
from gensim.models import Word2Vec
from src.models.rnn import train_simpleRNN
from src.models.lstm import train_LSTM
from src.models.gru import train_GRU
from src.evaluation.metrics import metrics
(
    word_index,
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test
) = main()


from pathlib import Path

BASE_DIR = Path.cwd()

CBOW_PATH = BASE_DIR / "models" / "word2vec" / "word2vec_cbow.model"
SKIPGRAM_PATH = BASE_DIR / "models" / "word2vec" / "word2vec_skipgram.model"

model_cbow = Word2Vec.load(str(CBOW_PATH))
model_skipgram = Word2Vec.load(str(SKIPGRAM_PATH))

def create_embedding_matrix(w2v_model, word_index):

    vocab_size = len(word_index) + 1
    embedding_dim = w2v_model.wv.vector_size

    embedding_matrix = np.zeros(
        (vocab_size, embedding_dim)
    )

    for word, index in word_index.items():

        if word in w2v_model.wv:
            embedding_matrix[index] = w2v_model.wv[word]

    return embedding_matrix

embedding_cbow = create_embedding_matrix(
    model_cbow,
    word_index
)

embedding_skipgram = create_embedding_matrix(
    model_skipgram,
    word_index
)




if __name__ == "__main__":

    # Entraînement du modèle SimpleRNN
    model_simpleRNN, history_simpleRNN = train_simpleRNN(
        X_train,
        y_train,
        word_index,
        embedding_cbow
    )

    # Entraînement du modèle LSTM
    model_LSTM, history_LSTM = train_LSTM(
        X_train,
        y_train,
        word_index,
        embedding_cbow
    )

    # Entraînement du modèle GRU
    model_GRU, history_GRU = train_GRU(
        X_train,
        y_train,
        word_index,
        embedding_cbow
    )
    labels = [
        "World",
        "Sports",
        "Business",
        "Sci_Tech"
    ]

    
    for model, name in zip(
        [model_simpleRNN, model_LSTM, model_GRU],
        ["SimpleRNN", "LSTM", "GRU"]
    ):
        y_pred = np.argmax(model.predict(X_test), axis=1)
        metrics(y_test, y_pred, labels, name)