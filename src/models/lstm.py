from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dense,
    Dropout
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from src.models.rnn import create_embedding_matrix

VOCAB_SIZE = 10000
EMBEDDING_DIM = 64
HIDDEN_UNITS = 64

embedding_cbow = create_embedding_matrix(
    model_cbow,
    word_index
)

embedding_skipgram = create_embedding_matrix(
    model_skipgram,
    word_index
)
def train_LSTM(X_train, y_train):
    model = Sequential([
        # Transformation des tokens en vecteurs
        Embedding(
            input_dim=len(word_index) + 1,
            output_dim=100,
            weights=[embedding_cbow],
            mask_zero=True,
            trainable=False
        ),

        # Traitement séquentiel
        LSTM(
            units=64,
            activation="tanh"
        ),

        # Régularisation
        Dropout(0.3),

        # Classification
        Dense(
            units=4,
            activation="softmax"
        )
    ])

    model.summary()

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )
    
    model_checkpoint = ModelCheckpoint(
        filepath="models/best_models/best_model_lstm.keras",
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=20,
        batch_size=64,
        validation_split=0.2,
        callbacks=[early_stop, model_checkpoint],
        verbose=1
    )

    return model, history