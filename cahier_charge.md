Classification automatique des actualités avec le NLP
Exposition d’une fonctionnalité IA sous forme de service backend exploitable.

Contexte du projet
Une entreprise spécialisée dans la veille médiatique reçoit quotidiennement un grand volume d'articles dans différents domaines : actualités internationales, sport, économie et technologie.

Afin d'automatiser leur classement, l'entreprise souhaite développer une solution basée sur le NLP, capable de classifier automatiquement les articles selon leur contenu.

Vous êtes chargés de développer cette solution en utilisant différentes techniques de prétraitement et de représentation textuelle, ainsi que des architectures de Deep Learning (RNN, LSTM et GRU). La solution sera accessible via une application web développée avec Streamlit.

Source des données
Dataset : AG News

Lien : https://huggingface.co/datasets/fancyzhx/ag_news

Le dataset contient des articles d'actualité répartis en quatre catégories :

World : actualités internationales.
Sports : actualités sportives.
Business : actualités économiques et commerciales.
Sci/Tech : actualités scientifiques et technologiques.
Les données contiennent principalement un titre et une description pour chaque article.

Vous devez explorer le dataset, comprendre sa structure et préparer les données avant de commencer les expérimentations.

Objectifs du projet
Développer une application intelligente capable de classifier automatiquement un article d'actualité dans l'une des quatre catégories à partir de son titre et de sa description.

Le projet doit permettre de :

Explorer et préparer un dataset textuel.
Appliquer les principales techniques de preprocessing en NLP.
Étudier et comparer différentes méthodes de représentation des textes.
Comprendre et développer des architectures RNN, LSTM et GRU.
Évaluer et comparer les performances des modèles.
Développer une application interactive avec Streamlit.
Conteneuriser la solution avec Docker.
Travail à réaliser
Étape 1 — Exploration des données et preprocessing NLP
Charger et explorer le dataset AG News avec Hugging Face Datasets.
Analyser la distribution des catégories et identifier les éventuelles données manquantes.
Combiner le titre et la description de chaque article.
Étudier et appliquer les techniques de tokenisation (par mots et par sous-mots).
Appliquer la normalisation des textes.
Comprendre et expérimenter les stop words, le stemming et la lemmatisation.
Comparer les transformations obtenues et leurs limites.
Préparer les ensembles d'entraînement, de validation et de test.
Encoder les catégories sous forme numérique.


Étape 2 — Représentation numérique des textes
Étudier et expérimenter One-Hot Encoding, Bag of Words (BoW).
Comprendre le principe des Word Embeddings.
Étudier Word2Vec (CBOW et Skip-gram) et GloVe.
Comparer les différentes méthodes de représentation textuelle.
Comprendre les différences entre les représentations statistiques et sémantiques.
Transformer les textes en séquences d'indices numériques.
Comprendre le rôle du padding et de la troncature.
Préparer les séquences pour les architectures RNN, LSTM et GRU.


Étape 3 — Classification avec les réseaux neuronaux récurrents (RNN)
Comprendre le fonctionnement des RNN et des cellules récurrentes.
Étudier la notion de Hidden State et le partage des poids.
Comprendre les dépendances entre les éléments d'une séquence.
Découvrir le problème du Vanishing Gradient.
Développer un modèle de classification comprenant Embedding, SimpleRNN et Dense.
Configurer et entraîner le modèle.
Évaluer les performances à l'aide de Loss, Accuracy, Precision, Recall, F1-score et d'une matrice de confusion.
Sauvegarder le modèle entraîné.


Étape 4 — Classification avec LSTM et GRU
Comprendre le fonctionnement du LSTM, notamment Cell State, Hidden State, Forget Gate, Input Gate et Output Gate.
Comprendre le fonctionnement du GRU et ses mécanismes Update Gate et Reset Gate.
Comparer les architectures RNN, LSTM et GRU.
Développer et entraîner des modèles de classification basés sur LSTM et GRU.
Expérimenter Dropout et EarlyStopping pour limiter l'overfitting.
Évaluer et comparer les trois architectures selon leurs performances et leurs temps d'entraînement.
Justifier le choix du modèle final.


Étape 5 — Développement de l'application et Dockerisation
1. Développement avec Streamlit

Développer une application interactive permettant de :

Charger le modèle final et les composants nécessaires au preprocessing, notamment le tokenizer.
Saisir le titre et la description d'un article.
Appliquer les mêmes étapes de preprocessing utilisées pendant l'entraînement.
Transformer le texte en séquence numérique et appliquer le padding.
Effectuer la prédiction avec le modèle sélectionné.
Afficher la catégorie prédite et les probabilités associées aux quatre catégories.
2. Dockerisation

Préparer un fichier requirements.txt.
Créer un Dockerfile pour l'application Streamlit.
Construire l'image Docker et exécuter l'application dans un conteneur.
Vérifier le bon fonctionnement de la solution.