import argparse
import os
import sys

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

from src.data.bpe import BPE
from src.data.load_dataset import load_data
from src.data.prepare import prepare_data
from src.data.preprocessing import (
    compare_transformations,
    lemmatization,
    normalize_text,
    remove_stopwords,
    stemming,
    word_tokenize,
)


LABELS = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}



