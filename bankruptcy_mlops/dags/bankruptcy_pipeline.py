"""bankruptcy_pipeline.py - Projet final (jeu C) : entraînement continu du modèle de faillite.

préparer -> entraîner -> enregistrer si meilleur (champion / challenger)

Airflow orchestre (quand, dans quel ordre, relances, logs) ;
MLflow garde la mémoire (runs, métriques, modèles).
Le DAG ne contient aucun code de ML : il appelle les scripts de scripts/.
"""
import sys
from datetime import datetime

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import Param, dag, task

BASE = "/opt/airflow"                 # dossier du projet dans le conteneur
sys.path.insert(0, f"{BASE}/scripts")  # pour importer les fonctions des scripts

CLEAN = "data/bankruptcy_clean.csv"   # données préparées du lot en cours
REFERENCE = "data/reference.csv"      # données du dernier entraînement


@dag(
    schedule="@monthly",              # chaque mois, de nouveaux bilans d'entreprises arrivent
    start_date=datetime(2026, 11, 1),
    catchup=False,
    tags=["mlops", "projet-final", "bankruptcy"],
    # Paramètres modifiables au lancement (bouton « Déclencher » / « Trigger »)
    params={
        "raw_file": Param("data/taiwan_bankruptcy.csv", type="string",
                          description="Fichier brut du lot à traiter"),
        # Bonus 3 : liste déroulante pour choisir l'algorithme sans toucher au code
        "model": Param("logreg", type="string", enum=["logreg", "rf"],
                       description="Algorithme : logreg (réglage retenu) ou rf"),
    },
)
def bankruptcy_pipeline():

    # 1. Préparer : lit le fichier brut, vérifie la cible, écrit les données propres
    prepare = BashOperator(
        task_id="prepare_data",
        bash_command=f"python scripts/prepare_data.py --raw {{{{ params.raw_file }}}} --out {CLEAN}",
        cwd=BASE,
    )

    # 2. Entraîner avec le réglage retenu (class_weight=balanced : 3 % de faillites seulement).
    #    L'algorithme vient du formulaire ; les réglages de la forêt ne sont passés que pour rf.
    train = BashOperator(
        task_id="train",
        bash_command=(f"python scripts/train.py --data {CLEAN} "
                      "--model {{ params.model }} --class_weight balanced"
                      "{% if params.model == 'rf' %} --n_estimators 200 --max_depth 8{% endif %}"),
        cwd=BASE,
    )

    # 3. Champion / challenger : on ne déplace l'alias que si le nouveau modèle fait mieux
    @task
    def register_if_better():
        from register_if_better import register_if_better as decide
        decide(f"{BASE}/{CLEAN}", f"{BASE}/{REFERENCE}")

    prepare >> train >> register_if_better()


bankruptcy_pipeline()
