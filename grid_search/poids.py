"""
Balayage des poids sur le simplexe (plan "simplex-lattice" {3, m}) pour choisir (alpha1, alpha2, alpha3).

Principe
  1. toutes les combinaisons (w1, w2, w3) de pas 1/m dont la somme vaut 1 (m = 5 -> 21 points) ;
  2. conversion de chaque combinaison en poids du simulateur APRES NORMALISATION des trois objectifs ;
  3. resolution de chaque instance, pour chaque combinaison, par un solveur (CP-SAT en pratique) ;
  4. mesure des trois composantes (Z1, Z2, Z3) de chaque plan par rejeu dans le simulateur : meme
     definition pour toutes les combinaisons, independante des poids ;
  5. front de Pareto, puis choix par deux criteres (point ideal ; contrainte de delai).

On ne choisit PAS la combinaison "qui a la meilleure valeur de l'objectif" : chaque combinaison optimise un
objectif different, donc leurs valeurs ne se comparent pas.

Correspondance des colonnes : w1 = profit Z1, w2 = delai pondere Z2, w3 = desequilibre Z3.

NORMALISATION (parametre `scales`) -- trois modes :
  "theoretical" : bornes theoriques (Z1max = somme des priorites ; Z2max = H * somme des priorites ;
                  Emax = V_total^2 (S-1)/S^2). Tout est dans [0, 1], mais ces bornes sont tres lachees : les
                  valeurs reellement atteintes de Z2 et surtout de E sont tres inferieures, donc leurs poids
                  n'ont presque aucun effet.
  "anchor"      : echelles EMPIRIQUES ideal/nadir (Marler & Arora, 2004). Chaque objectif est divise par la
                  valeur qu'il prend dans le plan "profit seul" (alpha = (1, 0, 0)). Un poids mesure alors une
                  importance relative reelle. MODE PAR DEFAUT.
  "d_ref"       : Z2max = d_ref * somme des priorites (delai de reference choisi par vous, en minutes).
Delai de rentabilite d'une acquisition : d* = (w1/z1) / (w2/z2), z = echelles utilisees.
"""
import csv

import numpy as np

from analyse import decompose_plan
from heuristics.ls import make_ctx, replay_plan


def simplex_lattice(m=5):
    return [(i / m, j / m, (m - i - j) / m) for i in range(m + 1) for j in range(m + 1 - i)]


# ---------------------------------------------------------------------------
# Echelles de normalisation
# ---------------------------------------------------------------------------
def theoretical_scales(instances):
    z1 = float(np.mean([sum(r.priority for r in reqs) for reqs, sats, gs, hor in instances]))
    z2 = float(np.mean([hor * sum(r.priority for r in reqs) for reqs, sats, gs, hor in instances]))
    e = float(np.mean([sum(r.volume for r in reqs) ** 2 * (len(sats) - 1) / len(sats) ** 2
                       for reqs, sats, gs, hor in instances]))
    return z1, z2, e


def d_ref_scales(instances, d_ref):
    z1, _, e = theoretical_scales(instances)
    return z1, z1 * d_ref, e


def anchor_scales(instances, solver):
    """Echelles empiriques : valeurs moyennes de (Z1, Z2, Z3) du plan 'profit seul' (alpha = (1, 0, 0)).
    Si une valeur est nulle (ex. plan parfaitement equilibre), on retombe sur la borne theorique."""
    fallback = theoretical_scales(instances)
    comps = []
    for idx, (reqs, sats, gs, hor) in enumerate(instances):
        alpha = (1.0, 0.0, 0.0)
        plan = solver(reqs, sats, gs, hor, alpha)
        env = replay_plan(make_ctx(reqs, sats, gs, hor, alpha, idx), plan)
        comps.append(decompose_plan(env, alpha))
    out = []
    for name, fb in zip(("Z1", "Z2", "Z3"), fallback):
        v = float(np.mean([c[name] for c in comps]))
        out.append(v if v > 1e-9 else fb)
    return tuple(out)


def to_alpha(w, scales, k):
    """Poids du simulateur. k = facteur d'echelle global (ne change pas l'optimum, seulement l'ordre de
    grandeur des recompenses : a regler avec beta de la perte de Huber)."""
    z1, z2, e = scales
    return (k * w[0] / z1, k * w[1] / z2, k * w[2] / e)


# ---------------------------------------------------------------------------
# Front de Pareto, choix
# ---------------------------------------------------------------------------
def pareto_mask(F):
    """F : une ligne par point, TOUTES les colonnes a minimiser. Vrai pour les points non domines."""
    F = np.asarray(F, dtype=float)
    keep = np.ones(len(F), dtype=bool)
    for i in range(len(F)):
        for j in range(len(F)):
            if i != j and np.all(F[j] <= F[i]) and np.any(F[j] < F[i]):
                keep[i] = False
                break
    return keep


def run_sweep(instances, solver, scales="anchor", d_ref=100.0, k=None, m=5):
    """solver(requests, satellites, ground_stations, horizon, alpha) -> plan : liste d'entrees
    {"request", "satellite", "opp_index", "key"}."""
    if scales == "anchor":
        sc = anchor_scales(instances, solver)
    elif scales == "theoretical":
        sc = theoretical_scales(instances)
    elif scales == "d_ref":
        sc = d_ref_scales(instances, d_ref)
    else:
        raise ValueError(scales)
    k = k if k is not None else float(np.mean([len(reqs) for reqs, *_ in instances]))
    rows = []
    for w in simplex_lattice(m):
        alpha = to_alpha(w, sc, k)
        comps = []
        for idx, (reqs, sats, gs, hor) in enumerate(instances):
            plan = solver(reqs, sats, gs, hor, alpha)
            env = replay_plan(make_ctx(reqs, sats, gs, hor, alpha, idx), plan)
            comps.append(decompose_plan(env, alpha))
        mean = {key: float(np.mean([c[key] for c in comps])) for key in comps[0]}
        rows.append({
            "w1": w[0], "w2": w[1], "w3": w[2],
            "alpha1": alpha[0], "alpha2": alpha[1], "alpha3": alpha[2],
            "delai_rentabilite": (w[0] * sc[1]) / (w[1] * sc[0]) if w[1] > 0 else float("inf"),
            "acquises": mean["acquises"], "delai_moyen": mean["delai_moyen"],
            "profit_frac": mean["Z1"] / sc[0],          # a maximiser
            "delai_frac": mean["Z2"] / sc[1],           # a minimiser
            "desequilibre_frac": mean["Z3"] / sc[2],    # a minimiser
        })
    F = [(-r["profit_frac"], r["delai_frac"], r["desequilibre_frac"]) for r in rows]
    for r, nd in zip(rows, pareto_mask(F)):
        r["pareto"] = bool(nd)
    return rows, sc, k


def effective_ranges(rows):
    """Etendue (max - min) de chaque composante normalisee sur les plans obtenus. Une composante dont l'etendue
    est tres inferieure a celle des autres est pratiquement ignoree, quel que soit son poids."""
    return {name: float(max(r[name] for r in rows) - min(r[name] for r in rows))
            for name in ("profit_frac", "delai_frac", "desequilibre_frac")}


def n_distinct(rows):
    return len({(round(r["profit_frac"], 4), round(r["delai_frac"], 4), round(r["desequilibre_frac"], 4))
                for r in rows})


def choose_ideal_point(rows):
    """Compromis le plus proche du point ideal (meilleur profit, meilleur delai, meilleur desequilibre
    observes), chaque critere ramene a [0, 1] entre ideal et pire valeur observee. Parmi les non domines."""
    cand = [r for r in rows if r["pareto"] and r["acquises"] > 0]
    cols = [("profit_frac", -1), ("delai_frac", 1), ("desequilibre_frac", 1)]
    scored = []
    for r in cand:
        d = 0.0
        for name, sign in cols:
            vals = np.array([c[name] for c in rows]) * sign
            lo, hi = vals.min(), vals.max()
            d += ((r[name] * sign - lo) / (hi - lo)) ** 2 if hi > lo else 0.0
        scored.append((d, r))
    if not scored:
        return None
    d_min = min(d for d, _ in scored)
    # Des poids differents donnent souvent le MEME plan. Parmi ces ex aequo, on prend la combinaison la plus
    # "interieure" (plus petit poids le plus grand) : milieu du plateau, choix le plus robuste.
    tied = [r for d, r in scored if d - d_min < 1e-9]
    return max(tied, key=lambda r: min(r["w1"], r["w2"], r["w3"]))


def choose_delay_limit(rows, delai_max):
    """Plus grand profit parmi les combinaisons dont le delai moyen ne depasse pas delai_max (minutes)."""
    cand = [r for r in rows if r["acquises"] > 0 and r["delai_moyen"] <= delai_max]
    return max(cand, key=lambda r: r["profit_frac"]) if cand else None


# ---------------------------------------------------------------------------
# Sorties
# ---------------------------------------------------------------------------
def save_outputs(rows, csv_path="balayage_poids_1.csv", fig_path="front_poids_1.png"):
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 5.5))
    sc = plt.scatter([r["delai_moyen"] for r in rows], [r["profit_frac"] for r in rows],
                     c=[r["w3"] for r in rows], cmap="viridis",
                     marker="o", s=60, edgecolors=["red" if r["pareto"] else "none" for r in rows])
    for r in rows:
        if r["pareto"]:
            plt.annotate(f'({r["w1"]:.1f},{r["w2"]:.1f},{r["w3"]:.1f})', (r["delai_moyen"], r["profit_frac"]),
                         fontsize=7, xytext=(3, 3), textcoords="offset points")
    plt.colorbar(sc, label="w3 (equilibrage)")
    plt.xlabel("Delai de restitution moyen (min)")
    plt.ylabel("Profit (fraction du profit 'profit seul')")
    plt.title("Compromis profit / delai selon les poids (contour rouge : non domine)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)


def print_table(rows):
    print(f'{"w1":>4}{"w2":>5}{"w3":>5}{"d*(min)":>9}{"acq":>6}{"delai":>8}{"profit":>8}{"desequ.":>9}  Pareto')
    for r in rows:
        ds = f'{r["delai_rentabilite"]:.0f}' if np.isfinite(r["delai_rentabilite"]) else "inf"
        print(f'{r["w1"]:>4.1f}{r["w2"]:>5.1f}{r["w3"]:>5.1f}{ds:>9}{r["acquises"]:>6.1f}{r["delai_moyen"]:>8.1f}'
              f'{r["profit_frac"]:>8.2f}{r["desequilibre_frac"]:>9.2f}  {"*" if r["pareto"] else ""}')


def plot_ternary_kpis(rows, path="ternaire_kpis_1.png"):
    """Trois cartes sur le simplexe des poids (profit, delai moyen, desequilibre). Sommets : w1 (profit) en bas a
    gauche, w2 (delai) en bas a droite, w3 (equilibre) en haut. Points colores par valeur du KPI, SANS
    interpolation (les plans etant constants par morceaux, une interpolation donnerait des degrades trompeurs)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sq3 = np.sqrt(3) / 2
    kpis = [("profit_frac", "Profit (fraction)", "{:.2f}"), ("delai_moyen", "Delai moyen (min)", "{:.0f}"),
            ("desequilibre_frac", "Desequilibre (fraction)", "{:.2f}")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, (key, title, fmt) in zip(axes, kpis):
        for p_, q_ in (((0, 0), (1, 0)), ((1, 0), (0.5, sq3)), ((0.5, sq3), (0, 0))):
            ax.plot([p_[0], q_[0]], [p_[1], q_[1]], color="gray", lw=1)
        xs = [r["w2"] + 0.5 * r["w3"] for r in rows]
        ys = [sq3 * r["w3"] for r in rows]
        sc = ax.scatter(xs, ys, c=[r[key] for r in rows], cmap="viridis", s=330, edgecolors="white", zorder=3)
        for r, x, y in zip(rows, xs, ys):
            ax.text(x, y, fmt.format(r[key]), ha="center", va="center", fontsize=6.5, color="white", zorder=4)
        ax.text(0.0, -0.09, "w1 (profit)", ha="center", va="top", fontsize=9)
        ax.text(1.0, -0.09, "w2 (delai)", ha="center", va="top", fontsize=9)
        ax.text(0.5, sq3 + 0.07, "w3 (equilibre)", ha="center", va="bottom", fontsize=9)
        ax.set_title(title, pad=24)
        ax.set_aspect("equal")
        ax.axis("off")
        plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.06)
    plt.tight_layout()
    plt.savefig(path, dpi=150)


# ---------------------------------------------------------------------------
# Adaptateur CP-SAT : A ADAPTER a votre solveur (cle du plan, noms des champs)
# ---------------------------------------------------------------------------
def solver_cpsat(reqs, sats, gs, hor, alpha):
    from solveur_cp_sat import solve_exact
    result = solve_exact(reqs, sats, gs, hor, alpha)
    return [{"request": e["request"], "satellite": e["satellite"],
             "opp_index": e["opp_index"], "key": e["t_start"]} for e in result["plan"]]


if __name__ == "__main__":
    # Exemple : classe S, 10 instances de validation, CP-SAT. Adaptez les imports a votre arborescence.
    from core.instanc_generator import generate_instance
    from core.instance_splits import TAILLE_CLASSES, VAL_SEEDS
    p = TAILLE_CLASSES["S"]
    instances = [generate_instance(n_requests=p["n_requests"], n_satellites=p["n_satellites"],
                                   n_ground_stations=p["n_ground_stations"], horizon=p["horizon"], seed=s)
                 for s in VAL_SEEDS]
    rows, sc, k = run_sweep(instances, solver_cpsat, scales="anchor")
    print_table(rows)
    print(f"\nPlans distincts : {n_distinct(rows)} sur {len(rows)} combinaisons")
    print("Etendue des composantes normalisees :", {a: round(b, 3) for a, b in effective_ranges(rows).items()})
    save_outputs(rows)
    plot_ternary_kpis(rows)
    print("Echelles (z1, z2, e) =", [round(x, 2) for x in sc], "| facteur k =", round(k, 2))
    print("Choix point ideal       :", choose_ideal_point(rows))
    print("Choix contrainte delai  :", choose_delay_limit(rows, delai_max=60.0))