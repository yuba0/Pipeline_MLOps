"""test_pipeline.py - Le pipeline ML tourne de bout en bout et donne les résultats attendus.

Les scripts sont lancés comme dans le DAG (python scripts/...), avec un serveur MLflow temporaire
(base SQLite dans un dossier jetable) : aucun accès à DagsHub n'est nécessaire.
Le fichier UCI n'est pas dans Git : la CI le télécharge dans data/taiwan_bankruptcy.csv.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "taiwan_bankruptcy.csv"

pytestmark = pytest.mark.skipif(not RAW.exists(), reason="data/taiwan_bankruptcy.csv absent")


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    """Dossier de travail jetable + MLflow local : chaque script y lit et écrit ses fichiers."""
    tmp = tmp_path_factory.mktemp("pipeline")
    (tmp / "data").mkdir()
    env = {**os.environ,
           "MLFLOW_TRACKING_URI": f"sqlite:///{tmp / 'mlflow.db'}",
           "MLFLOW_TRACKING_USERNAME": "", "MLFLOW_TRACKING_PASSWORD": "",
           "GIT_PYTHON_REFRESH": "quiet"}
    os.environ["MLFLOW_TRACKING_URI"] = env["MLFLOW_TRACKING_URI"]   # pour MlflowClient dans les tests

    def run(script, *args):
        res = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args],
                             cwd=tmp, env=env, capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr
        return res.stdout

    return tmp, run


def recall_du_dernier_run():
    import mlflow
    runs = mlflow.search_runs(experiment_names=["bankruptcy"],
                              order_by=["attributes.start_time DESC"], max_results=1)
    return runs.iloc[0]["metrics.recall"]


def champion():
    from mlflow import MlflowClient
    return str(MlflowClient().get_model_version_by_alias("bankruptcy-model", "champion").version)


def test_1_prepare_data(work):
    tmp, run = work
    out = run("prepare_data.py", "--raw", str(RAW))
    assert "6819 lignes, 96 colonnes, taux de faillite = 3.2%" in out
    df = pd.read_csv(tmp / "data" / "bankruptcy_clean.csv", index_col=0)
    assert not df.columns.str.startswith(" ").any()          # noms nettoyés par str.strip()
    assert set(df["Bankrupt?"].unique()) == {0, 1}


def test_2_balanced_ameliore_le_recall(work):
    _, run = work
    run("train.py", "--model", "logreg", "--class_weight", "none")
    recall_none = recall_du_dernier_run()
    run("train.py", "--model", "logreg", "--class_weight", "balanced")
    recall_balanced = recall_du_dernier_run()
    assert recall_none == pytest.approx(0.182, abs=0.02)
    assert recall_balanced == pytest.approx(0.712, abs=0.02)
    assert recall_balanced > recall_none


def test_3_premier_champion(work):
    _, run = work
    out = run("register_if_better.py")
    assert "Nouveau champion : bankruptcy-model version 1" in out
    assert champion() == "1"


def test_4_relance_identique_garde_le_champion(work):
    _, run = work
    run("train.py", "--model", "logreg", "--class_weight", "balanced")
    out = run("register_if_better.py")
    assert "Le champion reste en service." in out
    assert champion() == "1"                                  # pas de nouvelle version


def test_5_rf_moins_bon_en_recall_refuse(work):
    _, run = work
    run("train.py", "--model", "rf", "--class_weight", "balanced", "--n_estimators", "200", "--max_depth", "8")
    assert recall_du_dernier_run() < 0.712
    assert "Le champion reste en service." in run("register_if_better.py")


def test_6_monitoring_lot_normal_sans_derive(work):
    tmp, run = work
    run("simulate_batch.py", "--raw", str(RAW), "--mode", "normal")
    run("prepare_data.py", "--raw", "data/lot_normal.csv", "--out", "data/lot_normal_clean.csv")
    out = run("check_drift.py", "--new", "data/lot_normal_clean.csv")
    assert "pas de dérive" in out


def test_7_monitoring_lot_de_crise_reentraine(work):
    tmp, run = work
    run("simulate_batch.py", "--raw", str(RAW), "--mode", "crise")
    run("prepare_data.py", "--raw", "data/lot_crise.csv", "--out", "data/bankruptcy_clean.csv")
    assert "DÉRIVE" in run("check_drift.py")
    run("train.py", "--model", "logreg", "--class_weight", "balanced")
    assert "Nouveau champion : bankruptcy-model version 2" in run("register_if_better.py")
    assert champion() == "2"
