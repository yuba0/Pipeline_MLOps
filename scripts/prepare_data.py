"""prepare_data.py - Préparation du jeu Taiwanese Bankruptcy Prediction (UCI, jeu C).

Fichier brut : data/taiwan_bankruptcy.csv (data.csv de l'UCI, renommé).
6 819 entreprises, 95 ratios financiers, cible « Bankrupt? » (1 = faillite, environ 3 %).
"""
import argparse

import pandas as pd

TARGET = "Bankrupt?"          # le point d'interrogation fait partie du nom


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/taiwan_bankruptcy.csv")
    parser.add_argument("--out", default="data/bankruptcy_clean.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    df = pd.read_csv(args.raw)
    # Dans le fichier UCI, chaque nom de variable commence par un espace (" ROA(C) ...") :
    # on les retire pour avoir des noms propres dans MLflow et dans les logs.
    df.columns = df.columns.str.strip()

    assert TARGET in df.columns, f"Colonne cible '{TARGET}' introuvable"
    assert df.isna().sum().sum() == 0, "Valeurs manquantes détectées"
    assert set(df[TARGET].unique()) <= {0, 1}, "La cible doit valoir 0 ou 1"

    df.to_csv(args.out)       # l'index sert d'identifiant (relu avec index_col=0)
    print(f"{df.shape[0]} lignes, {df.shape[1]} colonnes, "
          f"taux de faillite = {df[TARGET].mean():.1%} -> {args.out}")


if __name__ == "__main__":
    main()
