from sklearn.model_selection import train_test_split

try:
    from .load_dataset import load_data
except ImportError:
    try:
        from load_dataset import load_data
    except ImportError:
        load_data = None


def prepare_data(dataset):
    train_dataset = dataset["train"]
    test_dataset = dataset["test"]

    texts = train_dataset["text"]
    labels = train_dataset["label"]

    X_train, X_val, y_train, y_val = train_test_split(
        texts,
        labels,
        test_size=0.06333,
        random_state=42,
        stratify=labels
    )

    X_test = test_dataset["text"]
    y_test = test_dataset["label"]

    return X_train, X_val, X_test, y_train, y_val, y_test

