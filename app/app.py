
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
REPORTS_DIR = ROOT_DIR / "results" / "reports"
MODELS_DIR = ROOT_DIR / "models" / "best_models"
METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1_score"]
CLASS_LABELS = ["World", "Sports", "Business", "Sci_Tech"]
PREDICTION_LABELS = ["World", "Sports", "Business", "Sci/Tech"]


def load_reports():
    reports = {}

    for report_path in sorted(REPORTS_DIR.glob("*_metrics.json")):
        with report_path.open(encoding="utf-8") as report_file:
            report = json.load(report_file)

        model_name = str(report.get("model", "")).strip().upper()
        if not model_name:
            raise ValueError(f"Le champ 'model' est absent de {report_path.name}.")

        reports[model_name] = report

    return reports


def load_comparison(reports):
    comparison_path = REPORTS_DIR / "models_comparison.csv"
    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)
        required_columns = {"model", *METRIC_COLUMNS}
        missing_columns = required_columns.difference(comparison.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(
                f"Colonnes manquantes dans {comparison_path.name} : {missing}."
            )
        return comparison

    rows = [
        {
            "model": model_name,
            **{metric: report[metric] for metric in METRIC_COLUMNS},
        }
        for model_name, report in reports.items()
    ]
    return pd.DataFrame(rows)


def render_confusion_matrix(matrix):
    if not matrix:
        st.info("Aucune matrice de confusion n'est disponible pour ce modèle.")
        return

    if any(len(row) != len(matrix) for row in matrix):
        raise ValueError("La matrice de confusion doit être carrée.")

    labels = (
        CLASS_LABELS
        if len(matrix) == len(CLASS_LABELS)
        else [f"Classe {index + 1}" for index in range(len(matrix))]
    )
    max_value = max(max(row) for row in matrix) or 1

    figure, axis = plt.subplots(figsize=(7, 5))
    image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max_value)
    figure.colorbar(image, ax=axis, label="Nombre d'articles")
    axis.set(
        xticks=range(len(labels)),
        xticklabels=labels,
        yticks=range(len(labels)),
        yticklabels=labels,
        xlabel="Classe prédite",
        ylabel="Classe réelle",
        title="Matrice de confusion",
    )
    plt.setp(axis.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")

    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            color = "white" if value > max_value / 2 else "black"
            axis.text(
                column_index,
                row_index,
                f"{value:,}",
                ha="center",
                va="center",
                color=color,
            )

    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)


@st.cache_resource
def load_training_word_index():

    from src.data.load_dataset import load_data
    from src.data.prepare import prepare_data
    from src.features.word_index import build_word_index

    dataset = load_data()
    train_texts, *_ = prepare_data(dataset)
    return build_word_index(train_texts)


@st.cache_resource
def load_prediction_resources(model_name):
    from tensorflow.keras.models import load_model

    model_path = MODELS_DIR / f"best_model_{model_name.lower()}.keras"
    if not model_path.is_file():
        raise FileNotFoundError(f"Fichier de modèle introuvable : {model_path}")

    model = load_model(str(model_path), compile=False)
    word_index = load_training_word_index()

    expected_vocab_size = model.layers[0].get_config().get("input_dim")
    if expected_vocab_size != len(word_index) + 1:
        raise ValueError(
            "Le vocabulaire reconstruit ne correspond pas à celui du modèle "
            f"{model_name} (attendu : {expected_vocab_size}, obtenu : "
            f"{len(word_index) + 1})."
        )

    return model, word_index


st.set_page_config(
    page_title="Dashboard — Classification des actualités",
    page_icon="📰",
    layout="wide",
)

st.title("Dashboard — Classification des actualités")
st.caption("Performances des modèles RNN, LSTM et GRU sur AG News.")

reports = load_reports()
if not reports:
    st.error(f"Aucun rapport de métriques trouvé dans {REPORTS_DIR}.")
    st.stop()

comparison = load_comparison(reports)

with st.sidebar:
    st.header("Sélection du modèle")
    model_names = list(reports)
    selected_model = st.selectbox("Modèle", model_names)

    model_path = MODELS_DIR / f"best_model_{selected_model.lower()}.keras"
    if model_path.is_file():
        st.success(f"Poids disponibles : `{model_path.relative_to(ROOT_DIR)}`")
    else:
        st.warning(f"Fichier de poids introuvable : `{model_path.relative_to(ROOT_DIR)}`")

selected_report = reports[selected_model]

st.subheader(f"Résultats — {selected_model}")
metric_titles = {
    "accuracy": "Accuracy",
    "precision": "Précision",
    "recall": "Rappel",
    "f1_score": "F1-score",
}
metric_columns = st.columns(len(METRIC_COLUMNS))
for column, metric_name in zip(metric_columns, METRIC_COLUMNS):
    column.metric(
        metric_titles[metric_name],
        f"{float(selected_report[metric_name]):.2%}",
    )

comparison_tab, details_tab, prediction_tab = st.tabs(
    ["Comparaison", "Détails du modèle", "Prédiction"]
)

with comparison_tab:
    st.subheader("Comparaison des modèles")
    chart_data = comparison.set_index("model")[METRIC_COLUMNS].mul(100)
    chart_data.columns = [metric_titles[column] for column in chart_data.columns]
    st.bar_chart(chart_data)

    table_data = comparison.copy()
    table_data[METRIC_COLUMNS] = table_data[METRIC_COLUMNS].mul(100)
    st.dataframe(
        table_data.style.format({column: "{:.2f}%" for column in METRIC_COLUMNS}),
        hide_index=True,
        use_container_width=True,
    )

with details_tab:
    matrix = selected_report.get("cm", [])
    render_confusion_matrix(matrix)

    classification_report = selected_report.get("classification_report")
    if classification_report:
        st.subheader("Rapport de classification")
        st.code(classification_report)

with prediction_tab:
    st.subheader("Classifier un article")
    st.caption(
        "Le vocabulaire étant absent des artefacts, il sera reconstruit à partir "
        "du jeu d'entraînement AG News lors de la première prédiction."
    )

    with st.form("article_prediction_form"):
        article_text = st.text_area(
            "Texte de l'article",
            height=220,
            placeholder="Collez le titre et la description de l'article ici.",
        )
        predict_clicked = st.form_submit_button("Prédire la catégorie")

    if predict_clicked:
        article_text = article_text.strip()

        if not article_text:
            st.warning("Saisissez le texte de l'article avant de continuer.")
        elif not model_path.is_file():
            st.error(f"Le fichier de poids est introuvable : {model_path}.")
        else:

            from tensorflow.keras.preprocessing.sequence import pad_sequences

            from src.features.padding import MAX_LEN, PAD_ID
            from src.features.word_index import text_to_ids

            with st.spinner(
                "Chargement du modèle et préparation du vocabulaire..."
            ):
                prediction_model, word_index = load_prediction_resources(
                    selected_model
                )

            token_ids = text_to_ids(article_text, word_index)
            padded_ids = pad_sequences(
                [token_ids],
                maxlen=MAX_LEN,
                padding="post",
                truncating="post",
                value=PAD_ID,
                dtype="int32",
            )
            probabilities = prediction_model.predict(padded_ids, verbose=0)[0]

            if len(probabilities) != len(PREDICTION_LABELS):
                raise ValueError(
                    "Le modèle doit retourner une probabilité pour chacune "
                    "des quatre catégories AG News."
                )

            predicted_index = int(probabilities.argmax())
            st.success(
                f"Catégorie prédite : **{PREDICTION_LABELS[predicted_index]}** "
                f"({float(probabilities[predicted_index]):.2%})"
            )

            probability_table = pd.DataFrame(
                {
                    "Catégorie": PREDICTION_LABELS,
                    "Probabilité": [float(value) for value in probabilities],
                }
            ).sort_values("Probabilité", ascending=False)
            st.bar_chart(probability_table.set_index("Catégorie"))
            st.dataframe(
                probability_table.style.format(
                    {"Probabilité": "{:.2%}"}
                ),
                hide_index=True,
                use_container_width=True,
            )