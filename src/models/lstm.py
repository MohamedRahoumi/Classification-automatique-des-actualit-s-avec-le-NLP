import os

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dense,
    Dropout
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau


VOCAB_SIZE = 10000
EMBEDDING_DIM = 64
HIDDEN_UNITS = 64

def train_LSTM(X_train, y_train, word_index, embedding_mat):
    model = Sequential([
        # Transformation des tokens en vecteurs
        Embedding(
            input_dim=len(word_index) + 1,
            output_dim=100,
            weights=[embedding_mat],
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
        patience=5,
        restore_best_weights=True
    )

    os.makedirs("models/best_models", exist_ok=True) 
    model_checkpoint = ModelCheckpoint(
        filepath="models/best_models/best_model_lstm.keras",
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=5,
        min_lr=0.001
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=20,
        batch_size=64,
        validation_split=0.2,
        callbacks=[early_stop, model_checkpoint, reduce_lr],
        verbose=1
    )

    return model, history