from collections import Counter

class BPE:
    def __init__(self, num_merges=10):
        self.num_merges = num_merges
        self.merges = []

    # 1. Initialiser les mots sous forme de caractères
    def initialize_vocab(self, corpus):
        vocab = Counter()

        for word in corpus.split():
            vocab[" ".join(list(word)) + " </w>"] += 1

        return vocab

    # 2. Calculer la fréquence des paires
    def get_pair_frequencies(self, vocab):
        pairs = Counter()

        for word, frequency in vocab.items():
            symbols = word.split()

            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += frequency

        return pairs

    # 3. Fusionner la paire la plus fréquente
    def merge_pair(self, pair, vocab):
        new_vocab = {}

        for word, frequency in vocab.items():
            symbols = word.split()
            new_symbols = []

            i = 0

            while i < len(symbols):
                if (
                    i < len(symbols) - 1
                    and (symbols[i], symbols[i + 1]) == pair
                ):
                    new_symbols.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1

            new_vocab[" ".join(new_symbols)] = frequency

        return new_vocab

    # 4. Entraîner BPE
    def train(self, corpus):
        vocab = self.initialize_vocab(corpus)

        for _ in range(self.num_merges):
            pairs = self.get_pair_frequencies(vocab)

            if not pairs:
                break

            best_pair = pairs.most_common(1)[0][0]

            self.merges.append(best_pair)

            vocab = self.merge_pair(best_pair, vocab)

            print(f"Merge: {best_pair}")

        return vocab

    # 5. Tokeniser un mot avec les fusions apprises
    def tokenize(self, word):
        tokens = list(word) + ["</w>"]

        for pair in self.merges:
            i = 0

            while i < len(tokens) - 1:
                if (tokens[i], tokens[i + 1]) == pair:
                    tokens[i:i + 2] = ["".join(pair)]
                else:
                    i += 1

        if tokens[-1] == "</w>":
            tokens.pop()

        elif tokens[-1].endswith("</w>"):
            tokens[-1] = tokens[-1].replace("</w>", "")

        return tokens
