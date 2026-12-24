"""
Etude d'ablation

Exemples (a lancer depuis la racine du projet) :

  # ABLATION : 6 variantes, entrainement sur S, 3 seeds
  python -m comparaison.run_study --stage train --variants all --train-classes S --seeds 0 1 2 --episodes 1000 --jobs 4

  # evaluation de TOUS les modeles sur S, M et L (zero-shot pour les modeles entraines sur S)
  python -m comparaison.run_study --stage eval --test-classes S M L

  # tableaux + figures
  python -m comparaison.run_study --stage report
"""

import argparse
import csv
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from core.instance_splits import TEST_SEEDS
from comparaison import study_utils as su


# ------------------------------------------------------------------
# ETAPE 1 : ENTRAINEMENT
# ------------------------------------------------------------------
def stage_train(args):
    tasks = [dict(variant=v, train_class=c, seed=s, out_dir=args.out, n_episodes=args.episodes,
                  weights=tuple(args.weights), eval_every=args.eval_every
                  )
             for v, c, s in itertools.product(args.variants, args.train_classes, args.seeds)]
    todo = [t for t in tasks if not os.path.exists(
        os.path.join(args.out, "checkpoints", su.run_name(t["variant"], t["train_class"], t["seed"]) + ".pt"))]
    est_h = len(todo) * args.episodes * 3.5 * 0.3 / max(args.jobs, 1) / 3600
    print(f"{len(tasks)} entrainements demandes, {len(tasks) - len(todo)} deja faits, {len(todo)} a lancer "
          f"sur {args.jobs} processus (ordre de grandeur : ~{est_h:.1f} h ; base sur 0,3 s/pas d'apprentissage).")
    if args.jobs <= 1:
        for t in todo:
            print("->", su.train_task(t))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futures = [ex.submit(su.train_task, t) for t in todo]
            for f in as_completed(futures):
                print("->", f.result())


# ------------------------------------------------------------------
# ETAPE 2 : EVALUATION
# ------------------------------------------------------------------
EVAL_FIELDS = ["variant", "train_class", "seed", "test_class", "instance_seed",
               "reward", "n_acq", "prio_frac", "mean_delay", "balance_E"]


def refs_path(out):
    return os.path.join(out, "references.json")


def stage_eval(args):
    test_seeds = TEST_SEEDS[: args.n_test] if args.n_test else TEST_SEEDS
    weights = tuple(args.weights)
    for c in args.test_classes:
        print(f"references classe {c} ...")
        su.get_references(c, test_seeds, weights, refs_path(args.out),
                          use_cpsat=not args.no_cpsat, cpsat_time=args.cpsat_time)

    csv_path = os.path.join(args.out, "eval_rows.csv")
    rows = list(csv.DictReader(open(csv_path))) if os.path.exists(csv_path) else []
    done = {(r["variant"], r["train_class"], r["seed"], r["test_class"], r["instance_seed"]) for r in rows}

    ckpt_dir = os.path.join(args.out, "checkpoints")
    for fn in sorted(os.listdir(ckpt_dir)) if os.path.isdir(ckpt_dir) else []:
        agent, meta = su.load_agent(os.path.join(ckpt_dir, fn))
        for tc in args.test_classes:
            todo = [s for s in test_seeds
                    if (meta["variant"], meta["train_class"], str(meta["seed"]), tc, str(s)) not in done]
            if not todo:
                continue
            for r in su.evaluate_agent(agent, tc, todo, weights):
                rows.append({"variant": meta["variant"], "train_class": meta["train_class"], "seed": meta["seed"],
                             "test_class": tc, **{k: r[k] for k in EVAL_FIELDS[4:]}})
            print(f"  evalue {fn} sur classe {tc} ({len(todo)} instances)")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EVAL_FIELDS); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} lignes -> {csv_path}")


# ------------------------------------------------------------------
# ETAPE 3 : RAPPORT
# ------------------------------------------------------------------
def _ms(vals, nd=None):
    """moyenne ± ecart-type. nd=None -> nombre de decimales adapte a l'amplitude (recompenses de faible echelle)."""
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return "n/a"
    m = abs(float(np.mean(vals)))
    if nd is None:
        nd = 3 if m < 1 else 2 if m < 10 else 1
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return f"{np.mean(vals):.{nd}f} ± {sd:.{nd}f}"


def _scalar(x):
    """valeur seule, avec le meme nombre de decimales adaptatif que _ms."""
    return f"{x:.{3 if abs(x) < 1 else 2 if abs(x) < 10 else 1}f}"


def _agg_gap(rewards, cps):
    pairs = [(r, c) for r, c in zip(rewards, cps) if r is not None and c is not None]
    if not pairs:
        return None
    gaps = [ 0.0 if c == 0 else 100.0 * (c - r) / abs(c) for r, c in pairs]
    return float(np.mean(gaps))


def read_refs(out, classe, test_seeds, weights):
    cache = json.load(open(refs_path(out))) if os.path.exists(refs_path(out)) else {}
    wkey = ",".join(f"{w:g}" for w in weights)
    return {s: cache.get(f"{classe}|{s}|{wkey}", {}) for s in test_seeds}


def per_seed_stats(rows, refs, variant, train_class, test_class, ref_key="greedy"):
    """Une entree par seed d'ENTRAINEMENT (moyenne sur les instances de test)."""
    out, by_seed = [], {}
    for r in rows:
        if (r["variant"], r["train_class"], r["test_class"]) == (variant, train_class, test_class):
            by_seed.setdefault(r["seed"], []).append(r)
    for seed, rs in by_seed.items():
        rs = sorted(rs, key=lambda r: int(r["instance_seed"]))
        R = [float(r["reward"]) for r in rs]
        cps = [refs.get(int(r["instance_seed"]), {}).get(ref_key) for r in rs]
        d_ref = [a - b for a, b in zip(R, cps) if b is not None]      # difference APPARIEE avec la reference
        out.append({
            "reward": float(np.mean(R)),
            "gap": _agg_gap(R, cps),
            "vs_ref": float(np.mean(d_ref)) if d_ref else None,
            "prio": 100 * float(np.mean([float(r["prio_frac"]) for r in rs])),
            "delay": float(np.mean([float(r["mean_delay"]) for r in rs])),
        })
    return out


def heuristic_stats(refs, ref_key="greedy"):
    ids = sorted(refs)
    ref_vals = [refs[i].get(ref_key) for i in ids]
    res = {}
    for nm in ("cp_sat", "cp_replay", "fcfs", "greedy", "random"):
        vals = [refs[i].get(nm) for i in ids]
        ok = [v for v in vals if v is not None]
        res[nm] = {"reward": float(np.mean(ok)) if ok else None, "gap": _agg_gap(vals, ref_vals) if ok else None}
    return res


def stage_report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    weights = tuple(args.weights)
    ablation_class = args.ablation_class
    test_seeds = TEST_SEEDS[: args.n_test] if args.n_test else TEST_SEEDS
    rows = list(csv.DictReader(open(os.path.join(args.out, "eval_rows.csv"))))
    classes = [c for c in ("S", "M", "L") if any(r["test_class"] == c for r in rows)]
    refs = {c: read_refs(args.out, c, test_seeds, weights) for c in classes}
    ref_key = args.ref
    REF_LABEL = {"greedy": "Greedy", "fcfs": "FCFS", "random": "Random",
                 "cp_replay": "CP-SAT rejoué", "cp_sat": "CP-SAT optimum"}[ref_key]
    heur = {c: heuristic_stats(refs[c], ref_key) for c in classes}
    variants = [v for v in su.VARIANTS if any(r["variant"] == v for r in rows)]
    md = []

    # ---------------- TABLEAU A : ablation (train S -> test S) ----------------
    md.append(f"## Tableau A : ablation (entraînement sur {ablation_class}, " f"test sur {ablation_class})\n")
    md.append("| Variante | Encodeur | Stations | Paramètres | Reward test | Gap vs " + REF_LABEL + " (%) | Δ reward vs " + REF_LABEL + " | Priorité acquise (%) | Délai moyen (min) |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    ablation = {}
    for v in variants:
        st = per_seed_stats( rows, refs.get(ablation_class, {}), v, ablation_class, ablation_class, ref_key)
        if not st:
            continue
        ablation[v] = st
        enc = {"gatv2": "GATv2", "gat": "GAT", "mlp": "MLP plat"}[su.VARIANTS[v]["arch"]]
        sta = "oui" if su.VARIANTS[v]["use_stations"] else "non"
        md.append(f"| {v} | {enc} | {sta} | {su.count_params(v)} | {_ms([x['reward'] for x in st])} | "
                  f"{_ms([x['gap'] for x in st], 1)} | {_ms([x['vs_ref'] for x in st])} | "
                  f"{_ms([x['prio'] for x in st], 1)} | {_ms([x['delay'] for x in st], 1)} |")
    if ablation_class in heur:
        for nm, lab in (("cp_sat", "CP-SAT (objectif théorique du modèle)"), ("cp_replay", "CP-SAT rejoué dans le simulateur"),
                        ("fcfs", "FCFS"), ("greedy", "Greedy priorité"), ("random", "Random")):
            h = heur[ablation_class][nm]
            if h["reward"] is not None:
                g = "n/a" if h["gap"] is None else f"{h['gap']:.1f}"
                md.append(f"| *{lab}* | | | | {_scalar(h['reward'])} | {g} | | | |")
    md.append("\nMoyenne ± écart-type **sur les seeds d'entraînement** ; chaque valeur est elle-même moyennée sur les instances de test.\n")


    # ---------------- FIGURE 1 : ablation ----------------
    if ablation:
        fig, ax = plt.subplots(figsize=(8, 0.6 * len(ablation) + 2))
        colors = {"gatv2": "tab:blue", "gat": "tab:orange", "mlp": "tab:gray"}
        names = list(ablation)[::-1]
        agent_max, agent_min = 1.0, 0.0
        for i, v in enumerate(names):
            gaps = [x["gap"] for x in ablation[v] if x["gap"] is not None]
            if gaps:
                sd = np.std(gaps, ddof=1) if len(gaps) > 1 else 0
                agent_max = max(agent_max, np.mean(gaps) + sd)
                agent_min = min(agent_min, np.mean(gaps) - sd)
                ax.barh(i, np.mean(gaps), xerr=sd, color=colors[su.VARIANTS[v]["arch"]], capsize=3,
                        hatch="" if su.VARIANTS[v]["use_stations"] else "//", edgecolor="black")
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
        ax.axvline(0, color="black", lw=1)
        ax.set_xlim(0, agent_max)
        ax.set_xlabel(f"Gap agrégé vs {REF_LABEL} (%)")
        ax.set_title( f"Ablation : encodeur et stations sol " f"(train {ablation_class}, test {ablation_class})" )
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
        ax.grid(alpha=0.3, axis="x"); fig.tight_layout()
        fig.savefig(os.path.join(args.out, "fig_ablation.png"), dpi=150); plt.close(fig)

    print(f"\nRapport -> {os.path.join(args.out, 'report.md')} (+ fig_ablation.png, fig_generalization.png)")


# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["train", "eval", "report", "all"], required=True)
    ap.add_argument("--out", default="results/study")
    ap.add_argument("--weights", type=float, nargs=3, default=list(su.WEIGHTS))
    ap.add_argument("--variants", nargs="+", default=["all"], help="'all' ou une liste parmi : " + ", ".join(su.VARIANTS))
    ap.add_argument( "--ablation-class",choices=["S", "M", "L"],default="S",help="Classe utilisée pour le tableau et la figure d'ablation")    
    ap.add_argument("--test-classes", nargs="+", default=["S", "M", "L"], choices=["S", "M", "L"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--episodes", type=int, default=1200)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=1, help="nombre de processus d'entrainement en parallele")
    ap.add_argument("--ref", choices=["greedy", "fcfs", "random", "cp_replay", "cp_sat"], default="cp_sat",
                    help="reference des gaps (plus bas = mieux)"
                         "'cp_sat' :  objectif theorique du modele CP-SAT. 'cp_replay' : plan CP-SAT rejoue dans le simulateur.")
    ap.add_argument("--n-test", type=int, default=None, help="nombre d'instances de test (defaut : toutes, 20)")
    ap.add_argument("--no-cpsat", action="store_true", help="ne pas calculer CP-SAT (plus rapide, pas de gap)")
    ap.add_argument("--cpsat-time", type=float, default=None, help="limite CP-SAT en s (necessite le patch max_time)")
    args = ap.parse_args()
    args.variants = list(su.VARIANTS) if args.variants == ["all"] else args.variants
    for v in args.variants:
        if v not in su.VARIANTS:
            ap.error(f"variante inconnue : {v}")
    os.makedirs(args.out, exist_ok=True)
    if args.stage in ("train", "all"):
        stage_train(args)
    if args.stage in ("eval", "all"):
        stage_eval(args)
    if args.stage in ("report", "all"):
        stage_report(args)


if __name__ == "__main__":
    main()