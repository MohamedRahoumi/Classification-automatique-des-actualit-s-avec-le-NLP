from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN = 100
PAD_ID = 0


def pad_id_splits(X_train_ids, X_val_ids, X_test_ids):

    X_train_pad = pad_sequences(
        X_train_ids,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post",
        value=PAD_ID,
        dtype="int32",
    )
    X_val_pad = pad_sequences(
        X_val_ids,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post",
        value=PAD_ID,
        dtype="int32",
    )
    X_test_pad = pad_sequences(
        X_test_ids,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post",
        value=PAD_ID,
        dtype="int32",
    )
    return X_train_pad, X_val_pad, X_test_pad
