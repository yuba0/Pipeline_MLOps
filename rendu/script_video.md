# Script de la vidéo (5 à 8 min) – Taiwanese Bankruptcy

À ouvrir avant d'enregistrer : Airflow http://localhost:8080 (airflow / airflow), MLflow http://localhost:5001,
Streamlit http://localhost:8501, VS Code sur `scripts/prepare_data.py`. Enregistrement : QuickTime > Nouvel enregistrement de l'écran.

## 1. Jeu de données (≈ 1 min) – VS Code, `scripts/prepare_data.py`
> « Notre jeu est le C, Taiwanese Bankruptcy Prediction de l'UCI : 6 819 entreprises, 95 ratios financiers,
> et la cible `Bankrupt?`, avec le point d'interrogation dans le nom. Il n'y a que 220 faillites, soit 3,2 % :
> la cible est très déséquilibrée. Dans `prepare_data.py`, on a changé `TARGET`, et on a ajouté
> `df.columns.str.strip()`, parce que dans le fichier UCI tous les noms de colonnes commencent par un espace.
> Les contrôles passent : cible présente, aucune valeur manquante, cible binaire. »

## 2. MLflow : les 2 runs (≈ 1 min 30) – expérience `bankruptcy`, cocher `logreg-none` et `logreg-balanced`, Compare
> « On a lancé deux runs avec le même algorithme, une régression logistique avec StandardScaler. Seul `class_weight` change.
> Sans pondération, l'accuracy est de 96 %, mais le recall n'est que de 0,18 : on rate 82 % des faillites.
> Un modèle qui dirait toujours "pas de faillite" aurait 97 % d'accuracy, donc l'accuracy ne veut rien dire ici.
> Notre métrique est le **recall** : pour une banque, rater une faillite coûte bien plus cher qu'une fausse alerte.
> Avec `balanced`, le recall monte à 0,71. On retient `logreg` + `balanced`. »

## 3. Airflow en direct (≈ 1 min 30) – DAG `bankruptcy_pipeline`
> « Le DAG enchaîne trois tâches : préparer, entraîner, enregistrer si meilleur. Le fichier à traiter est un paramètre. »
- Cliquer **Déclencher** : montrer `raw_file` et la liste `model`, garder `logreg`, valider.
- Vue **Graph** : les 3 tâches passent au vert.
- Cliquer `register_if_better` > Journaux > filtre **INFO**.
> « Le challenger a un recall de 0,712, le champion aussi : "Le champion reste en service." »

## 4. Registry (≈ 30 s) – MLflow > Model registry > `bankruptcy-model`
> « Le premier lancement a créé la version 1 avec l'alias `champion`. Au deuxième lancement, mêmes données,
> même découpage (`random_state=42`) et même algorithme : le challenger fait exactement le même recall.
> `register_if_better` ne promeut que s'il fait **strictement mieux**, donc aucune nouvelle version :
> le pipeline ne remplace pas un modèle par un modèle équivalent. »
(La version 2 visible ici vient du bonus monitoring : l'annoncer.)

## 5. Bonus (≈ 2 min)
- **Monitoring** : DAG `bankruptcy_monitoring`, run `lot_normal` en Graph (train et register **ignorées**), puis run `lot_crise`.
  > « Le lot normal a un drift_score de 0,02, sous le seuil de 0,2 : on ne réentraîne pas. Le lot de crise, avec ROA −30 %
  > et endettement +30 %, donne 5,8 : dérive, réentraînement. L'ancien champion tombe à un recall de 0,014 sur ces données,
  > le nouveau fait 0,797 : il devient la version 2. » Montrer MLflow `bankruptcy-monitoring` > Compare sur `drift_score`.
- **Liste déroulante `model`** : log `register_if_better` du lancement `rf`.
  > « Le RandomForest a une meilleure AUC, mais un recall de 0,621, inférieur à 0,712 : le champion reste. La décision porte uniquement sur le recall. »
- **Streamlit** : http://localhost:8501, cliquer **Prédire**.
  > « L'application charge `bankruptcy-model@champion` depuis le Registry : elle affiche la version 2 et prédit sur des entreprises
  > du fichier. Quand le DAG promeut une nouvelle version, l'application la sert sans changer le code. »

## 5 bis. GitHub Actions (≈ 30 s) – onglet Actions du dépôt GitHub, dernier run vert
> « À chaque push, GitHub Actions vérifie le projet en 4 jobs : lint, import des deux DAGs, le pipeline complet rejoué
> avec un MLflow jetable (3,2 % de faillites, recall 0,712, version 1, pas de nouvelle version à la relance, lot de crise → version 2),
> et la construction des images Docker. Si quelqu'un casse le pipeline, la croix rouge apparaît avant même de lancer Airflow. »

## 6. Difficulté (≈ 30 s)
> « MLflow refusait les noms de métriques de dérive comme `drift_Debt ratio %` : les caractères `%`, `(`, `?` sont interdits.
> On les a remplacés par `_`. Et la variable `Net Income Flag` est constante : écart-type nul, donc division par zéro ;
> on ignore les variables constantes. »
