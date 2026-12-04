"""
Analyse des resultats finaux (chapitre 5, section 5.5).

1) Statistiques a partir d'un CSV par instance de test, format large : une ligne par instance,
   une colonne par methode (valeur = recompense totale), plus eventuellement une colonne 'seed'.

       python analyse_resultats.py detailed_results_S.csv --ref CP-SAT --low Greedy --vs "Double DQN"

   Affiche pour chaque methode : moyenne, ecart-type, IC a 95 %, score normalise
       (moyenne - moyenne_low) / (moyenne_ref - moyenne_low)      0 = methode `low`, 1 = methode `ref`
   (rapport de moyennes : evite l'explosion des pourcentages quand la reference est proche de 0),
   puis le test de Wilcoxon apparie de `--vs` contre chaque autre methode (correction de Holm),
   et enregistre boxplot_scores.png.

2) decompose_plan(env, weights) : decomposition d'un episode joue en profit Z1, delai pondere Z2,
   desequilibre Z3, nombre de requetes acquises/livrees, delai moyen (tableau de la section 5.5.3).
   Pour gamma = 1, alpha1*Z1 - alpha2*Z2 - alpha3*Z3 doit egaler env.total_reward (episode termine,
   toute requete acquise livree).
"""
import argparse

import numpy as np


def decompose_plan(env, weights):
    a1, a2, a3 = weights
    acquired = [r for r in env.requests.values() if r.status >= 1]
    delivered = [r for r in acquired if r.t_downlink is not None]
    z1 = sum(r.priority for r in acquired)
    z2 = sum(r.priority * (r.t_downlink - r.t_end) for r in delivered)
    loads = [sum(r.volume for r in acquired if r.acquired_by == sid) for sid in env.satellites]
    mean_load = sum(loads) / len(loads)
    z3 = sum((l - mean_load) ** 2 for l in loads) / len(loads)
    return {
        "acquises": len(acquired),
        "livrees": len(delivered),
        "delai_moyen": (sum(r.t_downlink - r.t_end for r in delivered) / len(delivered)) if delivered else 0.0,
        "Z1": z1, "Z2": z2, "Z3": z3,
        "recompense_recalculee": a1 * z1 - a2 * z2 - a3 * z3,
    }


def holm(pvalues):
    order = np.argsort(pvalues)
    m, adj, running = len(pvalues), np.empty(len(pvalues)), 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues[idx])
        adj[idx] = min(1.0, running)
    return adj


def main():
    import pandas as pd
    from scipy import stats
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--ref", required=True, help="colonne de reference (ex. CP-SAT)")
    ap.add_argument("--low", required=True, help="colonne plancher (ex. Greedy)")
    ap.add_argument("--vs", required=True, help="methode comparee aux autres (ex. Double DQN)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    methods = [c for c in df.columns if c not in ("seed", "instance", "id") and pd.api.types.is_numeric_dtype(df[c])]
    n = len(df)
    tcrit = stats.t.ppf(0.975, n - 1) if n > 1 else float("nan")
    ref_m, low_m = df[args.ref].mean(), df[args.low].mean()

    print(f"{n} instances de test\n")
    print(f"{'methode':<28}{'moyenne':>10}{'ecart-type':>12}{'IC95 +-':>10}{'score norm.':>13}")
    for m in methods:
        x = df[m].to_numpy(dtype=float)
        ic = tcrit * x.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
        score = (x.mean() - low_m) / (ref_m - low_m) if ref_m != low_m else float("nan")
        print(f"{m:<28}{x.mean():>10.2f}{x.std(ddof=1) if n > 1 else 0.0:>12.2f}{ic:>10.2f}{score:>13.2f}")

    others = [m for m in methods if m != args.vs]
    pvals = []
    for m in others:
        d = df[args.vs].to_numpy(dtype=float) - df[m].to_numpy(dtype=float)
        try:
            pvals.append(stats.wilcoxon(d).pvalue)
        except ValueError:                       # toutes les differences sont nulles
            pvals.append(1.0)
    print(f"\nWilcoxon apparie : '{args.vs}' contre chaque methode (p corrigees de Holm)")
    for m, p, ph in zip(others, pvals, holm(np.array(pvals))):
        better = (df[args.vs] > df[m]).sum()
        print(f"  contre {m:<24} p_brute={p:.4g}  p_Holm={ph:.4g}   {args.vs} meilleur sur {better}/{n} instances")

    plt.figure(figsize=(9, 5))
    plt.boxplot([df[m] for m in methods], showmeans=True)
    plt.xticks(range(1, len(methods) + 1), methods, rotation=20)   # compatible toutes versions de matplotlib
    plt.ylabel("Recompense totale (jeu de test)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("boxplot_scores.png", dpi=150)
    print("\nFigure enregistree : boxplot_scores.png")


if __name__ == "__main__":
    main()