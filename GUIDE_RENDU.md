# Guide pas à pas : projet final, jeu C (Taiwanese Bankruptcy)

Le code est à la racine du dépôt `Pipeline_MLOps/`. Il a été testé de bout en bout (MLflow 3.18, scikit-learn 1.9.1).
**Consigne mise à jour : tout sur GitHub, sans DagsHub.** MLflow tourne dans le `docker-compose` (service `mlflow`),
le code est sur GitHub et GitHub Actions vérifie tout à chaque push. Il reste : compléter les noms, pousser, faire la vidéo.

## 0. Ce qui a été modifié par rapport au TP 3
| Fichier | Changement |
|---|---|
| `scripts/prepare_data.py` | `TARGET = "Bankrupt?"`, `pd.read_csv(args.raw)`, `df.columns.str.strip()`, sortie `data/bankruptcy_clean.csv` |
| `scripts/train.py` | `TARGET`, expérience `bankruptcy` |
| `scripts/register_if_better.py` | `TARGET`, expérience `bankruptcy`, modèle `bankruptcy-model` (métrique : recall) |
| `scripts/check_drift.py` | expérience `bankruptcy-monitoring`, noms de métriques nettoyés, variable constante ignorée, `bankrupt_rate` |
| `scripts/simulate_batch.py` | lots `normal` / `crise` fabriqués à partir du fichier de faillites |
| `dags/bankruptcy_pipeline.py` | DAG niveau 1 : 3 tâches + liste déroulante `model` (bonus 3) |
| `dags/bankruptcy_monitoring.py` | DAG bonus 1 : avec `check_drift` (lancement manuel) |
| `.env.example`, `docker-compose.yaml` | plus aucun identifiant ; services `mlflow` (http://localhost:5001) et `streamlit` |
| `app/` (`app.py`, `Dockerfile`, `requirements.txt`) | bonus 2 : application Streamlit qui sert `bankruptcy-model@champion` (port 8501) |
| `rendu/` | slide de contribution (HTML à compléter → PNG/PDF) et script de la vidéo |
| `.github/workflows/ci.yml`, `tests/` | GitHub Actions : lint, tests des DAGs, pipeline complet rejoué, construction des images |

**Déjà exécuté de bout en bout le 04/12** : tous les résultats ci-dessous ont été obtenus, captures 01 à 11 dans `captures/`.
Les mêmes étapes sont rejouées automatiquement par GitHub Actions (`tests/test_pipeline.py`, 7 tests).
Rappel de l'énoncé : 2 bonus maximum comptés (+4 points max) ; monitoring (2,5) + liste `model` (2) suffisent, Streamlit est en plus.

## 1. Mise en place (machine pilote)
1. Rien à créer en ligne pour MLflow : il tourne dans le `docker-compose`.
2. À la racine du dépôt : `cp .env.example .env` (aucun identifiant à remplir).
3. Vérifier que `data/taiwan_bankruptcy.csv` est présent (il l'est déjà).
4. **Libérer le port 8080** : l'ancien Airflow `tp-airflow` tourne encore → `docker stop $(docker ps -q)`.
   Si Docker Desktop affiche des erreurs « 500 Internal Server Error » : quitter Docker Desktop, le relancer.
5. ```
   docker compose build
   docker compose up airflow-init
   docker compose up -d
   docker compose exec airflow-worker python -c "import mlflow; print(mlflow.__version__, mlflow.get_tracking_uri())"
   ```
   → `3.18.0 http://mlflow:5000` · interface MLflow sur http://localhost:5001

## 2. Les 2 runs à la main (étape 2)
```
docker compose exec airflow-worker python scripts/prepare_data.py
docker compose exec airflow-worker python scripts/train.py --model logreg --class_weight none
docker compose exec airflow-worker python scripts/train.py --model logreg --class_weight balanced
```
Résultats attendus : `6819 lignes, 96 colonnes, taux de faillite = 3.2%`, puis recall **0,182** (none) et **0,712** (balanced).
Dans MLflow : expérience `bankruptcy`, cocher les 2 runs puis **Compare**.

## 3. Le DAG (étapes 3 et 4) : ordre des lancements, à respecter
| # | DAG | Paramètres | Résultat attendu dans le log de `register_if_better` |
|---|---|---|---|
| 1 | `bankruptcy_pipeline` | activer l'interrupteur (le run `@monthly` part tout seul, **ne pas** cliquer Déclencher) | `Aucun champion …` puis `Nouveau champion : bankruptcy-model version 1` |
| 2 | `bankruptcy_pipeline` | Déclencher, mêmes paramètres | `Champion : version 1 (recall = 0.712 …)` puis `Le champion reste en service.` |
| 3 | `bankruptcy_pipeline` | Déclencher, `model = rf` (bonus 3) | challenger rf recall 0.621 < 0.712, donc `Le champion reste en service.` |
| 4 | | `docker compose exec airflow-worker python scripts/simulate_batch.py --mode normal` puis `--mode crise` | 2 fichiers dans `data/` |
| 5 | `bankruptcy_monitoring` (activer, puis Déclencher) | `raw_file = data/lot_normal.csv` | check_drift `drift_score = 0.022` : train et register **ignorées** |
| 6 | `bankruptcy_monitoring` | `raw_file = data/lot_crise.csv` | `drift_score = 5.798` : DÉRIVE, champion à 0.014, challenger 0.797, **version 2** |

Pourquoi le 2ᵉ lancement ne crée pas de version : mêmes données, même découpage (`random_state=42`) et même
algorithme, donc le challenger a exactement le même recall que le champion. La règle est « strictement meilleur » (`>`).

## 4. Captures (dossier `captures/`)
01_airflow_graph.png · 02_airflow_log_1.png (register, lancement 1) · 03_airflow_log_2.png (lancement 2) ·
04_airflow_declencher.png (formulaire avec raw_file + liste model) · 05_mlflow_experience.png · 06_mlflow_compare.png ·
07_mlflow_champion.png (Models → bankruptcy-model, alias champion) · 08_bonus_monitoring.png (expérience bankruptcy-monitoring, Compare sur drift_score) ·
09_bonus_monitoring_graph.png (graph avec tâches ignorées) · 09b (log du lot de crise) · 10_bonus_liste_model.png · 10b (log rf) ·
11_bonus_streamlit.png. Astuce : dans Journaux, filtre **INFO** pour masquer les ~1 100 avertissements de dépréciation.

## 5. Vidéo (5 à 8 min) : plan
1. **Jeu de données** (1 min) : 6 819 entreprises, cible `Bankrupt?`, 3,2 % de faillites ; montrer `prepare_data.py` (cible, `str.strip()`).
2. **MLflow** (1 min 30) : Compare des 2 runs. Métrique = recall : l'accuracy de 96 % du run `none` cache 82 % de faillites ratées.
3. **Airflow en direct** (1 min 30) : Déclencher `bankruptcy_pipeline`, Graph, log de `register_if_better`.
4. **Registry** (30 s) : `bankruptcy-model`, alias `champion`. Expliquer pourquoi le 2ᵉ lancement ne crée pas de version.
5. **Bonus** (2 min) : lot normal (ignoré) / lot de crise (version 2) ; liste déroulante `rf` refusé.
6. **Difficulté** (30 s) : MLflow refusait les noms de métriques `drift_Debt ratio %` → nettoyage des noms ; colonne constante.

## 6. Slide de contribution (obligatoire, sinon −2)
| Membre | Rôle | Ce qu'il a fait concrètement | Part |
|---|---|---|---|
| … | Données | téléchargement UCI, `prepare_data.py`, vérification 3,2 % | …% |
| … | Modèle et MLflow | `train.py`, `register_if_better.py`, 2 runs, choix du recall | …% |
| … | Orchestration | Docker, `.env`, `bankruptcy_pipeline.py`, lancements | …% |
| … | Qualité et rendu | captures, README, vidéo | …% |
| … | Bonus | `check_drift.py`, `simulate_batch.py`, `bankruptcy_monitoring.py`, paramètre `model` | …% |

## 7. Rendu
Zip `groupeX_bankruptcy.zip` avec `dags/`, `scripts/`, `captures/`, `README.md` (ni `.env` ni CSV),
ou `git push` vers GitHub `yuba0/Pipeline_MLOps` (le `.gitignore` exclut déjà `.env`, `data/*.csv` et `config/airflow.cfg`).
Après le push : onglet **Actions** du dépôt → le workflow « CI pipeline MLOps » doit être vert (4 jobs).
Une capture de cette page verte est une bonne preuve en plus (`12_github_actions.png`).
Compléter dans le README : noms et lien de la vidéo.
