# Taiwanese Bankruptcy Prediction (jeu C)

**Membres et rôles :** 
**Yuba RAHALI** Données
**Rym HADDAM** Modele et MLflow
**Karima MAHI** Orchestration
**Bouchera MAROUF** Qualité et rendu
**Younes ABDALLAOUI** Bonus
- Données : jeu C (Taiwanese Bankruptcy)· Modèle et MLflow : MLflow · Orchestration : Airflow · Qualité et rendu : fait · Bonus : fait

**Lien de la vidéo :** https://drive.google.com/file/d/1DvfFWMcYoAoGjmUxwwGITX4rzt4WMp0F/view?usp=share_link
**Lien du code (GitHub) :** https://github.com/yuba0/Pipeline_MLOps
**Intégration continue (GitHub Actions) :** https://github.com/yuba0/Pipeline_MLOps/actions
**Interface MLflow :** serveur MLflow du projet, service `mlflow` du `docker-compose` → http://localhost:5001
(consigne mise à jour : tout sur GitHub, sans DagsHub ; les captures 05 à 08 montrent l'interface MLflow).

Pipeline Airflow `bankruptcy_pipeline` : `prepare_data → train → register_if_better`.
Expérience MLflow `bankruptcy`, modèle `bankruptcy-model` (alias `champion`).

## Données
- Source : UCI, *Taiwanese Bankruptcy Prediction* (CC BY 4.0), fichier `data.csv` renommé `data/taiwan_bankruptcy.csv`.
- **6 819 entreprises**, 95 ratios financiers, cible **`Bankrupt?`** (1 = faillite).
- **220 faillites, soit 3,2 % de cas positifs** : la cible est très déséquilibrée.
- Modifications de `prepare_data.py` : `TARGET = "Bankrupt?"`, lecture `pd.read_csv(args.raw)`, et
  `df.columns.str.strip()`, parce que tous les noms de variables du fichier UCI commencent par un espace.
  Les contrôles (cible présente, aucune valeur manquante, cible binaire 0/1) passent.

## Métrique
**Le recall de la classe « faillite »**. Avec 3 % de faillites, un modèle qui répond toujours
« pas de faillite » a 97 % d'accuracy et ne détecte aucune faillite : l'accuracy ne veut rien dire ici.
Pour une banque ou un investisseur, rater une faillite (faux négatif : prêt non remboursé) coûte bien
plus cher qu'une fausse alerte (faux positif : un dossier de plus à examiner).
C'est le recall que `register_if_better.py` compare entre champion et challenger.

## Résultats : les 2 runs comparés (expérience `bankruptcy`)
Même algorithme (`--model logreg`, qui contient le `StandardScaler`, indispensable ici : certaines
variables valent jusqu'à 10 milliards, d'autres sont entre 0 et 1). Seul `class_weight` change.

| Run | class_weight | recall | precision | f1 | auc | accuracy |
|---|---|---|---|---|---|---|
| logreg-none | none | **0,182** | 0,364 | 0,242 | 0,889 | 0,963 |
| logreg-balanced | balanced | **0,712** | 0,166 | 0,269 | 0,883 | 0,875 |

**Réglage retenu : `logreg` + `class_weight=balanced`**. Sans pondération, le modèle a la meilleure accuracy (96,3 %) mais ne détecte que 18 % des faillites (12 sur 66 dans le jeu de test). Avec `balanced`, il en détecte 71 % (47 sur 66). L'accuracy baisse et il y a plus de fausses alertes (precision 0,17), mais c'est le prix à payer pour repérer les faillites. L'AUC est quasi identique (0,88-0,89) : le modèle classe aussi bien les entreprises, seul le seuil de décision effectif change.

## Champion / challenger
- 1er lancement du DAG : aucun champion, donc le challenger devient `bankruptcy-model` version 1, alias `champion`.
- 2ᵉ lancement, mêmes données et même réglage : le challenger obtient **exactement le même recall** que le champion
  (même découpage `random_state=42`, même algorithme). Or `register_if_better` ne promeut le challenger que
  s'il fait **strictement mieux** (`challenger_score > champion_score`) : *« Le champion reste en service. »*
  Aucune nouvelle version n'est créée, le pipeline ne remplace pas un modèle par un modèle équivalent.

## Bonus réalisés
1. **Monitoring de la dérive (DAG `bankruptcy_monitoring`)** :
   `prepare_data → check_drift → train → register_if_better`, contrôles dans l'expérience `bankruptcy-monitoring`.
   Lots fabriqués par `scripts/simulate_batch.py` : `lot_normal.csv` (4 000 entreprises tirées au hasard)
   et `lot_crise.csv` (ROA −30 %, endettement +30 %, plus de faillites chez les plus endettées).
   Résultats : lot normal, `drift_score = 0.022` (< 0,2), donc `train` et `register_if_better` ignorées. Lot de crise : `drift_score = 5.798` (variable `Liability to Equity`, puis les trois ROA), taux de faillite du lot 5,7 %, donc réentraînement. L'ancien champion, évalué sur les données de crise, tombe à un recall de 0,014. Le challenger (recall 0,797) devient la version 2. Ordre des lancements : lot normal **avant** lot de crise, car la référence devient le lot de crise après l'entraînement.
2. **Application Streamlit avec le champion** (`app/app.py`, service `streamlit` du docker-compose, http://localhost:8501) :
   l'application charge `models:/bankruptcy-model@champion` depuis le Registry (aucun fichier de modèle copié),
   affiche la version servie (2), son recall au test (0,797) et son algorithme, puis prédit sur un échantillon
   d'entreprises tiré de `data/` (ou d'un CSV déposé au format UCI) en comparant prédiction et réalité.
   Quand le DAG promeut une nouvelle version, l'application la sert sans changer de code (cache d'une minute).
   L'image a ses propres versions épinglées (mêmes `scikit-learn`, `numpy`, `pandas` que l'image Airflow) :
   un modèle doit être relu avec les bibliothèques qui l'ont entraîné.
3. **Choisir le modèle au lancement** : paramètre `model` (liste déroulante `logreg` / `rf`) dans le formulaire
   Déclencher, transmis à `train.py` par `--model {{ params.model }}`. Lancement avec `rf` : le RandomForest (200 arbres, profondeur 8, balanced) obtient un recall de 0,621 (meilleur f1 0,414 et meilleure AUC 0,947), mais un recall inférieur à celui du champion logreg (0,712) : `register_if_better` répond *« Le champion reste en service »*. La décision ne porte que sur la métrique choisie, le recall.

## Difficultés rencontrées et solutions
- **Noms de colonnes avec un espace en tête** (`" ROA(C) before interest..."`) : `df.columns.str.strip()` dans `prepare_data.py`.
- **Noms de métriques refusés par MLflow** : `check_drift` loggait `drift_<colonne>`, or MLflow refuse `%`, `(`, `)`, `?`, `&`
  (ex. `Debt ratio %`). Les caractères interdits sont remplacés par `_` (`metric_name()` dans `check_drift.py`).
- **Variable constante** (`Net Income Flag` vaut toujours 1) : écart-type nul, donc division par zéro dans le score de dérive.
  Les variables d'écart-type nul sont ignorées.
- **Accuracy trompeuse** (97 % sans rien détecter) : choix du recall et de `class_weight=balanced`.
- **Logs de `register_if_better` noyés** sous ~1 100 avertissements de dépréciation d'Airflow au chargement du champion :
  filtre « INFO » dans l'onglet Journaux pour ne garder que les décisions. Les lignes « ERROR » de MLflow
  (« Successfully registered model ») sont des messages d'information écrits sur la sortie d'erreur.
- **Port 5000 occupé sur Mac** (récepteur AirPlay) : le serveur MLflow est publié sur le port 5001.
- **Consigne passée de DagsHub à GitHub seul** : serveur MLflow ajouté au `docker-compose` (SQLite + artefacts dans un volume) et pipeline rejoué par GitHub Actions avec un MLflow jetable.

## Captures (`captures/`)
01 Graph du DAG · 02 / 03 logs de `register_if_better` (lancements 1 et 2) · 04 formulaire Déclencher ·
05 expérience `bankruptcy` · 06 Compare des 2 runs · 07 `bankruptcy-model` alias `champion` ·
08 / 09 / 09b bonus monitoring (Compare `drift_score`, Graph avec tâches ignorées, log du lot de crise) ·
10 / 10b bonus liste déroulante `model` et log du lancement `rf` · 11 bonus application Streamlit · 12 GitHub Actions (4 jobs verts).

## Lancer le projet (machine pilote)
```bash
cp .env.example .env        # aucun identifiant à remplir : MLflow tourne dans le docker-compose
# placer data/taiwan_bankruptcy.csv (data.csv de l'UCI, renommé)
docker compose build
docker compose up airflow-init
docker compose up -d
# Tests à la main dans le conteneur :
docker compose exec airflow-worker python scripts/prepare_data.py
docker compose exec airflow-worker python scripts/train.py --model logreg --class_weight none
docker compose exec airflow-worker python scripts/train.py --model logreg --class_weight balanced
```
Airflow : http://localhost:8080 (airflow / airflow) · MLflow : http://localhost:5001 · application Streamlit : http://localhost:8501.

## Intégration continue (GitHub Actions)
`.github/workflows/ci.yml` se lance à chaque `git push` (et à la main avec « Run workflow ») :
1. **lint** : flake8 sur `dags/`, `scripts/`, `app/`, `tests/` ;
2. **test-dags** : Airflow 3.4.0 installé, les 2 DAGs s'importent sans erreur, tâches, ordre et paramètres (`tests/test_dags.py`) ;
3. **test-pipeline** : télécharge le fichier UCI et rejoue tout le pipeline avec un MLflow jetable (`tests/test_pipeline.py`) :
   3,2 % de faillites, recall 0,182 → 0,712, version 1 champion, relance sans nouvelle version, `rf` refusé,
   lot normal sans dérive, lot de crise → version 2 ;
4. **docker** : construit l'image Airflow + MLflow et l'image Streamlit.
