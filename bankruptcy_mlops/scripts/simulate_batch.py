"""simulate_batch.py - Fabrique un « nouveau lot » d'entreprises pour la démonstration du monitoring.

  --mode normal : 4 000 entreprises tirées au hasard dans le fichier d'origine (pas de dérive)
  --mode crise  : même tirage, puis une crise économique simulée :
                  rentabilité des actifs (ROA) en baisse de 30 %, endettement en hausse de 30 %,
                  et les entreprises les plus endettées font beaucoup plus souvent faillite.
Le fichier produit a le même format brut que l'original (mêmes noms de colonnes, avec
l'espace en tête, pas d'index) : il passe par prepare_data.py comme un vrai fichier reçu.
"""
import argparse

import numpy as np
import pandas as pd

RAW_TARGET = "Bankrupt?"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/taiwan_bankruptcy.csv")
    parser.add_argument("--mode", default="normal", choices=["normal", "crise"])
    parser.add_argument("--out", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    out = args.out or f"data/lot_{args.mode}.csv"

    raw = pd.read_csv(args.raw)                   # noms d'origine conservés
    lot = raw.sample(n=4_000, random_state=7)

    if args.mode == "crise":
        rng = np.random.default_rng(7)
        roa = [c for c in lot.columns if c.strip().startswith("ROA(")]
        debt = [c for c in lot.columns if c.strip() in ("Debt ratio %", "Liability to Equity")]
        lot[roa] = lot[roa] * 0.7                 # les entreprises gagnent moins
        lot[debt] = (lot[debt] * 1.3).clip(upper=1.0)  # et sont plus endettées (ratios entre 0 et 1)
        fragiles = lot[debt[0]] > lot[debt[0]].quantile(0.9)
        lot.loc[fragiles & (rng.random(len(lot)) < 0.3), RAW_TARGET] = 1

    lot.to_csv(out, index=False)
    print(f"{len(lot)} entreprises, taux de faillite = {lot[RAW_TARGET].mean():.1%} -> {out}")


if __name__ == "__main__":
    main()
