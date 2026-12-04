"""bankruptcy_monitoring.py - Bonus 1 : le pipeline contrôle la dérive avant d'entraîner.

préparer -> contrôler la dérive -> entraîner -> enregistrer si meilleur

Comme au TP 3 : sans dérive, train et register_if_better sont ignorées (skipped).
Chaque contrôle est un run de l'expérience MLflow « bankruptcy-monitoring ».
Lancement manuel uniquement (schedule=None) pour ne pas tourner en même temps que
bankruptcy_pipeline, qui est le DAG planifié du niveau 1.
"""
import sys
from datetime import datetime

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import Param, dag, task

BASE = "/opt/airflow"
sys.path.insert(0, f"{BASE}/scripts")

CLEAN = "data/bankruptcy_clean.csv"
REFERENCE = "data/reference.csv"


@dag(
    schedule=None,
    start_date=datetime(2026, 11, 1),
    catchup=False,
    tags=["mlops", "projet-final", "bankruptcy", "bonus"],
    params={
        "raw_file": Param("data/taiwan_bankruptcy.csv", type="string",
                          description="Fichier brut du lot à traiter"),
        "drift_threshold": Param(0.2, type="number",
                                 description="Seuil de dérive au-delà duquel on réentraîne"),
        "model": Param("logreg", type="string", enum=["logreg", "rf"],
                       description="Algorithme : logreg (réglage retenu) ou rf"),
    },
)
def bankruptcy_monitoring():

    prepare = BashOperator(
        task_id="prepare_data",
        bash_command=f"python scripts/prepare_data.py --raw {{{{ params.raw_file }}}} --out {CLEAN}",
        cwd=BASE,
    )

    # Monitoring : s'il n'y a pas de dérive, les tâches suivantes passent en skipped
    @task.short_circuit
    def check_drift(params=None):
        from check_drift import check_drift as compute
        return compute(f"{BASE}/{CLEAN}", f"{BASE}/{REFERENCE}", params["drift_threshold"])

    train = BashOperator(
        task_id="train",
        bash_command=(f"python scripts/train.py --data {CLEAN} "
                      "--model {{ params.model }} --class_weight balanced"
                      "{% if params.model == 'rf' %} --n_estimators 200 --max_depth 8{% endif %}"),
        cwd=BASE,
    )

    @task
    def register_if_better():
        from register_if_better import register_if_better as decide
        decide(f"{BASE}/{CLEAN}", f"{BASE}/{REFERENCE}")

    prepare >> check_drift() >> train >> register_if_better()


bankruptcy_monitoring()
