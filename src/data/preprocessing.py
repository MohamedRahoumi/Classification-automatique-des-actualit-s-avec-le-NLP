import sys, os
sys.path.append(os.path.abspath(".."))  

from load_dataset import load_data


def word_tokenize(text):
    
    tokens = text.split()

    return tokens
    

# dataset = load_data()
# text = dataset["train"][0]["text"]
# words = word_tokenize(text)
# print(text)


