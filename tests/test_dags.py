"""test_dags.py - Les DAGs s'importent sans erreur et ont la bonne structure (comme au TP CI/CD)."""
from airflow.dag_processing.dagbag import DagBag
import pytest


@pytest.fixture(scope="module")
def dag_bag():
    return DagBag(dag_folder="dags")


def test_aucune_erreur_import(dag_bag):
    assert dag_bag.import_errors == {}, f"Erreurs d'import : {dag_bag.import_errors}"


def test_pipeline_trois_taches_dans_l_ordre(dag_bag):
    dag = dag_bag.dags["bankruptcy_pipeline"]
    assert {t.task_id for t in dag.tasks} == {"prepare_data", "train", "register_if_better"}
    assert dag.get_task("prepare_data").downstream_task_ids == {"train"}
    assert dag.get_task("train").downstream_task_ids == {"register_if_better"}


def test_pipeline_parametres(dag_bag):
    params = dag_bag.dags["bankruptcy_pipeline"].params
    assert params["raw_file"] == "data/taiwan_bankruptcy.csv"
    assert params.get_param("model").schema["enum"] == ["logreg", "rf"]   # bonus 3 : liste déroulante


def test_monitoring_controle_la_derive_avant_d_entrainer(dag_bag):
    dag = dag_bag.dags["bankruptcy_monitoring"]
    assert {t.task_id for t in dag.tasks} == {"prepare_data", "check_drift", "train", "register_if_better"}
    assert dag.get_task("prepare_data").downstream_task_ids == {"check_drift"}
    assert dag.get_task("check_drift").downstream_task_ids == {"train"}
    assert dag.schedule is None                                  # lancement manuel uniquement
