import re
import string

from nltk.stem import PorterStemmer, WordNetLemmatizer

try:
    from .load_dataset import load_data
except ImportError:
    try:
        from load_dataset import load_data
    except ImportError:
        load_data = None


CUSTOM_STOPWORDS = {
    "a", "an", "the",
    "and", "or", "but",
    "if", "then", "than",
    "is", "am", "are", "was", "were",
    "be", "been", "being",
    "have", "has", "had",
    "do", "does", "did",
    "will", "would", "shall", "should",
    "can", "could", "may", "might", "must",
    "of", "to", "in", "on", "at", "for",
    "from", "with", "by", "about",
    "as", "into", "through", "during",
    "before", "after", "between",
    "this", "that", "these", "those",
    "i", "you", "he", "she", "it",
    "we", "they", "me", "him", "her",
    "us", "them",
    "my", "your", "his", "its",
    "our", "their"
}

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()


def normalize_text(text):
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"&\w+;|#\d+;", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
def remove_stopwords(text):
    words = text.split()
    words = [word for word in words if word not in CUSTOM_STOPWORDS]

    return " ".join(words)
def stemming(text):
    words = text.split()
    words = [stemmer.stem(word) for word in words]

    return " ".join(words)


def lemmatization(text):
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words]

    return " ".join(words)

def compare_transformations(text):
    normalized = normalize_text(text)
    without_stopwords = remove_stopwords(normalized)
    stemmed = stemming(without_stopwords)
    lemmatized = lemmatization(without_stopwords)

    print("Original       :", text)
    print("Normalized     :", normalized)
    print("Stop words     :", without_stopwords)
    print("Stemming       :", stemmed)
    print("Lemmatization  :", lemmatized)


def word_tokenize(text):
    
    tokens = text.split()

    return tokens
    

# dataset = load_data()
# text = dataset["train"][0]["text"]
# words = word_tokenize(text)
# print(text)


