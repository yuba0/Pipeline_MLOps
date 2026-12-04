"""app.py - Bonus 2 : application Streamlit qui sert le modèle champion de bankruptcy-model.

Le modèle n'est pas copié dans l'application : il est chargé depuis le Model Registry de MLflow
par son nom et son alias (models:/bankruptcy-model@champion). Quand le pipeline Airflow promeut
une nouvelle version, l'application la sert au prochain rechargement, sans changer le code.
"""
import os

import mlflow
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from mlflow import MlflowClient

MODEL_NAME = "bankruptcy-model"
ALIAS = "champion"
TARGET = "Bankrupt?"
DATA_DIR = os.environ.get("DATA_DIR", "data")

load_dotenv()                     # en local ; dans Docker, les variables viennent du docker-compose


@st.cache_resource(ttl=60)        # on relit le Registry au plus toutes les minutes
def load_champion():
    """Renvoie le modèle champion et les informations de sa version."""
    client = MlflowClient()
    version = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    run = client.get_run(version.run_id)
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    return model, version, run


def read_companies(source):
    """Lit un fichier brut (format UCI) ou préparé, et renvoie les variables et la cible (si présente)."""
    df = pd.read_csv(source)
    df.columns = df.columns.str.strip()           # même nettoyage que prepare_data.py
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    y = df[TARGET] if TARGET in df.columns else None
    X = df.drop(columns=[TARGET], errors="ignore").astype("float64")
    return X, y


st.set_page_config(page_title="Prédiction de faillite", page_icon="🏦", layout="wide")
st.title("🏦 Prédiction de faillite d'entreprises")
st.caption("Taiwanese Bankruptcy Prediction (UCI) · modèle servi depuis le Model Registry MLflow")

# 1. Le modèle champion et sa version
try:
    model, version, run = load_champion()
except Exception as err:                      # pas encore de champion, ou MLflow injoignable
    st.error(f"Impossible de charger {MODEL_NAME}@{ALIAS} : {err}")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Modèle", MODEL_NAME)
c2.metric("Version (alias champion)", version.version)
c3.metric("Recall au test", f"{run.data.metrics.get('recall', float('nan')):.3f}")
c4.metric("Algorithme", run.data.params.get("model", "?") + " · " + run.data.params.get("class_weight", "?"))
st.caption(f"Run d'origine : {run.info.run_name} ({version.run_id}) · serveur MLflow : {mlflow.get_tracking_uri()}")

# 2. Les entreprises à analyser
st.subheader("Entreprises à analyser")
fichiers = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".csv")) if os.path.isdir(DATA_DIR) else []
choix = st.radio("Source", ["Fichier du dossier data/", "Déposer un fichier CSV"], horizontal=True)
if choix == "Déposer un fichier CSV":
    source = st.file_uploader("CSV au format du fichier UCI (mêmes colonnes)", type="csv")
else:
    defaut = fichiers.index("taiwan_bankruptcy.csv") if "taiwan_bankruptcy.csv" in fichiers else 0
    nom = st.selectbox("Fichier", fichiers, index=defaut) if fichiers else None
    source = os.path.join(DATA_DIR, nom) if nom else None
if source is None:
    st.info("Choisissez un fichier.")
    st.stop()

X, y = read_companies(source)
col_a, col_b = st.columns(2)
n = col_a.slider("Nombre d'entreprises", 5, min(200, len(X)), 10)
seed = col_b.number_input("Tirage (graine)", 0, 10_000, 42)
if y is not None and st.checkbox("Inclure des entreprises en faillite dans l'échantillon", value=True):
    faillites = X[y == 1].sample(min(n // 2, int(y.sum())), random_state=seed)
    autres = X[y == 0].sample(n - len(faillites), random_state=seed)
    echantillon = pd.concat([faillites, autres]).sample(frac=1, random_state=seed)
else:
    echantillon = X.sample(n, random_state=seed)

# 3. Prédiction
if st.button("Prédire", type="primary"):
    resultat = pd.DataFrame(index=echantillon.index)
    resultat["prédiction"] = model.predict(echantillon)
    resultat["prédiction"] = resultat["prédiction"].map({1: "⚠️ faillite", 0: "✅ saine"})
    if y is not None:
        resultat["réalité"] = y.loc[echantillon.index].map({1: "faillite", 0: "saine"})
    for col in ["ROA(A) before interest and % after tax", "Debt ratio %", "Net worth/Assets"]:
        if col in echantillon.columns:
            resultat[col] = echantillon[col].round(4)
    st.dataframe(resultat, width="stretch")

    alertes = (resultat["prédiction"] == "⚠️ faillite").sum()
    st.write(f"**{alertes} alerte(s) de faillite sur {len(resultat)} entreprises.**")
    if y is not None:
        vraies = y.loc[echantillon.index]
        detectees = ((resultat["prédiction"] == "⚠️ faillite") & (vraies == 1)).sum()
        st.write(f"Faillites réelles détectées : {detectees} sur {int(vraies.sum())}. "
                 "Le modèle privilégie le recall : il accepte des fausses alertes "
                 "pour rater le moins de faillites possible.")
