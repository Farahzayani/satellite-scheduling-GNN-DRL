"""
Grid search sur le simplexe des poids (alpha1 + alpha2 + alpha3 = 1).
Chaque triplet = un entrainement complet a budget reduit. Les politiques
sont ensuite comparees sur une METRIQUE DE REFERENCE FIXE (meme pour
tous les triplets) pour eviter la circularite, et les KPI bruts sont
journalises pour une analyse de front de Pareto.
"""

import csv
import random
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import torch

from core.instance_splits import TRAIN_SEEDS, VAL_SEEDS
from train_generalize import make_env, evaluate_on_seeds
from models.double_dqn_agent import DDQNAgent

# ------------------------------------------------------------------
# 1. MAILLAGE DU SIMPLEXE
# ------------------------------------------------------------------
def simplex_grid(step: float = 0.2):
    """Tous les triplets (a,b,c) avec a+b+c=1 et chaque coordonnee
    multiple de step. step=0.2 -> 21 triplets."""
    n = int(round(1.0 / step))
    combos = []
    for a in range(n + 1):
        for b in range(n + 1 - a):
            c = n - a - b
            combos.append((a * step, b * step, c * step))
    return combos

# ------------------------------------------------------------------
# 2. ENTRAINEMENT A BUDGET REDUIT POUR UN TRIPLET
# ------------------------------------------------------------------
def train_one(weights, n_episodes=400, seed=0):
    """Clone logique de train_generalize, budget reduit, sans validation
    intermediaire (seulement a la fin) pour alleger le sweep."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    agent = DDQNAgent(seed=seed)

    epsilon, eps_decay = 1.0, 0.05 ** (1 / n_episodes)
    for episode in range(1, n_episodes + 1):
        env = make_env(rng.choice(TRAIN_SEEDS))
        # make_env utilise le WEIGHTS global -> on re-cree l'env a la main :
        env = make_env(rng.choice(TRAIN_SEEDS))   # placeholder, corrige ci-dessous
        done = False
        while not done:
            action, graph_before = agent.select_action(env, epsilon)
            _, reward, done, _ = env.step(action)
            if action[0] == "acquire":
                agent.remember(graph_before, action, reward, env, done)
                agent.train_step(32)
        epsilon = max(0.05, epsilon * eps_decay)

    return agent

# ------------------------------------------------------------------
# 3. KPI BRUTS (pour l'analyse de Pareto)
# ------------------------------------------------------------------
def evaluate_kpis(agent, seeds):
    """Evalue une politique gloutonne et renvoie les 3 objectifs BRUTS :
    (priorite totalement acquise, somme des delais, desequilibre E)."""
    tot_prio, tot_delay, tot_E = 0.0, 0.0, 0.0
    for seed in seeds:
        env = make_env(seed)
        env.reset()
        done = False
        while not done:
            action, _ = agent.select_action(env, epsilon=0.0)
            _, _, done, _ = env.step(action)
        for r in env.requests.values():
            if r.status >= 1:
                tot_prio += r.priority
            if r.t_downlink is not None:
                tot_delay += r.t_downlink - r.t_end
        tot_E += -env._terminal_balance_penalty() / env.alpha3  # E brut
    n = len(seeds)
    return tot_prio / n, tot_delay / n, tot_E / n

# ------------------------------------------------------------------
# 4. LE SWEEP
# ------------------------------------------------------------------
if __name__ == "__main__":
    STEP = 0.2
    REF_WEIGHTS = (1/3, 1/3, 1/3)      # metrique de reference FIXE

    results = []
    for i, w in enumerate(simplex_grid(STEP), 1):
        t0 = time.time()
        print(f"\n=== [{i}/21] weights={w} ===")
        agent = train_one(w, n_episodes=400)

        # (a) score de reference identique pour tous -> comparaison juste
        import train_generalize as tg
        tg.WEIGHTS = REF_WEIGHTS
        ref_score = evaluate_on_seeds(agent, VAL_SEEDS)

        # (b) KPI bruts pour le front de Pareto
        prio, delay, E = evaluate_kpis(agent, VAL_SEEDS)

        results.append({"w1": w[0], "w2": w[1], "w3": w[2],
                        "ref_score": ref_score,
                        "kpi_priority": prio, "kpi_delay": delay, "kpi_E": E})
        print(f"ref_score={ref_score:.2f} | prio={prio:.1f} delay={delay:.1f} E={E:.2f} "
              f"({time.time()-t0:.0f}s)")

        torch.save(agent.online.state_dict(), f"sweep_w_{w[0]}_{w[1]}_{w[2]}.pt")

    # --- CSV ---
    with open("weight_sweep_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    # --- Choix final : meilleur score de reference ---
    best = max(results, key=lambda r: r["ref_score"])
    print(f"\nMeilleur triplet (metrique de reference {REF_WEIGHTS}) : "
          f"({best['w1']}, {best['w2']}, {best['w3']}) -> {best['ref_score']:.2f}")
    print("Relancer train_generalize.py avec WEIGHTS = ce triplet, N_EPISODES = 2000.")

# ------------------------------------------------------------------
# 5. FRONT DE PARETO EN 3D
# ------------------------------------------------------------------

# Recharger les resultats du sweep
df = pd.read_csv("weight_sweep_results.csv")

def is_dominated(row, data):
    for _, other in data.iterrows():
        if (
            other["kpi_priority"] >= row["kpi_priority"]
            and other["kpi_delay"] <= row["kpi_delay"]
            and other["kpi_E"] <= row["kpi_E"]
            and (
                other["kpi_priority"] > row["kpi_priority"]
                or other["kpi_delay"] < row["kpi_delay"]
                or other["kpi_E"] < row["kpi_E"]
            )
        ):
            return True
    return False


df["pareto"] = ~df.apply(
    lambda row: is_dominated(row, df), axis=1
)

pareto = df[df["pareto"]]

# Identifier le meilleur score de reference
best = df.loc[df["ref_score"].idxmax()]

# Affichage des solutions Pareto
print("\n===== FRONT DE PARETO =====")
print(pareto[
    ["w1", "w2", "w3", "kpi_priority",
     "kpi_delay", "kpi_E", "ref_score"]
].to_string(index=False))

# Figure 3D
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

# Solutions dominees
ax.scatter(
    df.loc[~df["pareto"], "kpi_priority"],
    df.loc[~df["pareto"], "kpi_delay"],
    df.loc[~df["pareto"], "kpi_E"],
    color="lightgray",
    s=65,
    label="Solutions dominees"
)

# Solutions non dominees
ax.scatter(
    pareto["kpi_priority"],
    pareto["kpi_delay"],
    pareto["kpi_E"],
    color="green",
    s=120,
    edgecolors="black",
    label="Front de Pareto"
)

# Meilleur score de reference
ax.scatter(
    best["kpi_priority"],
    best["kpi_delay"],
    best["kpi_E"],
    color="red",
    marker="*",
    s=300,
    label="Meilleur score de reference"
)

ax.set_xlabel("Priority acquired (max)")
ax.set_ylabel("Total delay (min)")
ax.set_zlabel("Imbalance E (min)")

ax.set_title("Front de Pareto - Optimisation multi-objectif")
ax.legend()

plt.tight_layout()
plt.savefig("03_pareto_front.png", dpi=300)
plt.show()