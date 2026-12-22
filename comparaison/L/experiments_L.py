"""
Evaluation finale : compare CP-SAT / DQN (poids geles) / Greedy / FCFS /
Random sur les instances de TEST uniquement (jamais vues a l'entrainement).

Produit :
  - detailed_results_<CLASSE>.csv   : detail par instance, analogue a Table A.1
  - un tableau imprime dans la console : statistiques agregees
    (min/Q1/mediane/moyenne/Q3/max) du gap (%) par rapport a CP-SAT,
    - runtime_<CLASSE>.csv : temps de calcul 
"""

import csv
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import time

from core.instance_splits import TAILLE_CLASSES, TEST_SEEDS
from core.instanc_generator import generate_instance
from simulator.simulator import SatelliteSchedulingEnv
from heuristics.baselines import greedy_priority_policy, fcfs_policy, random_policy, run_episode
from solveur_cp_sat import solve_exact
from models.double_dqn_agent import DDQNAgent 
from heuristics.ls import make_ctx, get_plan, improve_plan
CLASSE = "L"
WEIGHTS = (0.05263157894736842,0.002362718962030994, 0.10481858457338683)  


def make_instance(seed, classe=CLASSE):
    params = TAILLE_CLASSES[classe]
    return generate_instance(
        n_requests=params["n_requests"], n_satellites=params["n_satellites"],
        n_ground_stations=params["n_ground_stations"], horizon=params["horizon"], seed=seed)


def evaluate_ddqn(agent, requests, satellites, ground_stations, horizon, seed):
    env = SatelliteSchedulingEnv(requests, satellites, ground_stations, horizon,
                                  weights=WEIGHTS, seed=seed)
    env.reset()
    done = False
    while not done:
        action, _ = agent.select_action(env, epsilon=0.0)   # politique gloutonne, aucune exploration
        _, _, done, _ = env.step(action)
    return env.total_reward


def evaluate_heuristic(requests, satellites, ground_stations, horizon, seed, policy, is_random=False):
    env = SatelliteSchedulingEnv(requests, satellites, ground_stations, horizon,
                                  weights=WEIGHTS, seed=seed)
    if is_random:
        run_episode(env, policy, rng=random.Random(seed))
    else:
        run_episode(env, policy)
    return env.total_reward

def evaluate_ls_ddqn(requests, satellites, ground_stations, horizon, seed, agent):
    """
    Construit un plan initial avec DDQN, puis l'améliore par recherche locale.
    Retourne la récompense finale après amélioration.
    """
    ctx = make_ctx(
        requests,
        satellites,
        ground_stations,
        horizon,
        WEIGHTS,
        seed=seed
    )

    # Plan initial construit par DDQN sans exploration
    plan_initial, reward_initial = get_plan(
        lambda env: agent.select_action(env, epsilon=0.0)[0],
        ctx
    )

    # Amélioration du plan par recherche locale
    plan_final, reward_final, bilan = improve_plan(ctx, plan_initial)

    return reward_final

def gap_pct(reward, reward_cp_sat):
    """Ecart en % par rapport a CP-SAT (positif = moins bon que l'optimum, negatif = meilleur
    que la solution -- possible seulement si CP-SAT n'a atteint qu'une solution faisable, pas
    prouvee optimale, sur les instances plus grandes)."""
    if reward_cp_sat == 0:
        return 0.0
    return 100.0 * (reward_cp_sat - reward) / abs(reward_cp_sat)


if __name__ == "__main__":
    RUN_SEEDS = [0, 1, 2]

    # Chargement des trois meilleurs modèles
    agents = {}

    for run_seed in RUN_SEEDS:
        agent = DDQNAgent(seed=run_seed)

        checkpoint = f"BEST_DDQN_seed{run_seed}_{CLASSE}_1.pt"

        agent.online.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )

        agent.online.eval()
        agents[run_seed] = agent

        print(f"Modèle chargé : {checkpoint}")

    rows = []   # une ligne par instance de test 

    for instance_id, seed in enumerate(TEST_SEEDS, start=1):
        requests, satellites, ground_stations, horizon = make_instance(seed)

        t0 = time.perf_counter()
        cp = solve_exact(requests, satellites, ground_stations, horizon, WEIGHTS)
        time_cp_sat = time.perf_counter() - t0 
        r_cp = cp["objective_real"]
        if r_cp is None:
            print(f"instance {instance_id} (seed={seed}) : CP-SAT n'a pas trouve de solution, ignoree")
            continue

        # Résultats des trois modèles indépendants
        ddqn_rewards = []
        ls_rewards = []

        ddqn_times = []
        ls_times = []

        for run_seed, agent in agents.items():

            # DDQN
            t0 = time.perf_counter()

            reward = evaluate_ddqn(
                agent, requests, satellites, ground_stations, horizon, seed
            )

            ddqn_times.append(time.perf_counter() - t0)
            ddqn_rewards.append(reward)

            # DDQN + LS
            t0 = time.perf_counter()

            reward_ls = evaluate_ls_ddqn(
                requests, satellites, ground_stations, horizon, seed, agent
            )

            ls_times.append(time.perf_counter() - t0)
            ls_rewards.append(reward_ls)

        # Moyenne des trois entraînements
        r_ddqn = np.mean(ddqn_rewards)
        r_ls_ddqn = np.mean(ls_rewards)

        # Temps moyen des trois modèles
        time_ddqn = np.mean(ddqn_times)
        time_ls_ddqn = np.mean(ls_times)

        # Écart-type des récompenses entre les trois modèles
        std_ddqn = np.std(ddqn_rewards, ddof=1)
        std_ls_ddqn = np.std(ls_rewards, ddof=1)

        r_greedy = evaluate_heuristic(requests, satellites, ground_stations, horizon, seed, greedy_priority_policy)
        r_fcfs = evaluate_heuristic(requests, satellites, ground_stations, horizon, seed, fcfs_policy)
        r_random = evaluate_heuristic(requests, satellites, ground_stations, horizon, seed, random_policy, is_random=True)
        print(
            f"Temps | CP-SAT={time_cp_sat:.4f}s | "
            f"DDQN={time_ddqn:.4f}s | "
            f"DDQN+LS={time_ls_ddqn:.4f}s"
        )

        row = {
            "id": instance_id, "seed": seed,
            "cp_sat_obj": r_cp, "cp_sat_status": cp["status"], "cp_sat_ct": cp["computing_time"],
            "ddqn_reward": r_ddqn, "ddqn_gap_pct": gap_pct(r_ddqn, r_cp),
            "greedy_reward": r_greedy, "greedy_gap_pct": gap_pct(r_greedy, r_cp),
            "fcfs_reward": r_fcfs, "fcfs_gap_pct": gap_pct(r_fcfs, r_cp),
            "random_reward": r_random, "random_gap_pct": gap_pct(r_random, r_cp),
            "ls_ddqn_reward": r_ls_ddqn,
            "ls_ddqn_gap_pct": gap_pct(r_ls_ddqn, r_cp),
            "time_cp_sat": time_cp_sat,
            "time_ddqn": time_ddqn,
            "time_ls_ddqn": time_ls_ddqn,
            "ddqn_std_runs": std_ddqn,
            "ls_ddqn_std_runs": std_ls_ddqn,
        }
        rows.append(row)

        print(
            f"instance {instance_id:2d} (seed={seed:4d})  "
            f"CP-SAT={r_cp:7.2f}  "
            f"DDQN={r_ddqn:7.2f} ({row['ddqn_gap_pct']:+6.2f}%)  "
            f"DDQN+LS={r_ls_ddqn:7.2f} ({row['ls_ddqn_gap_pct']:+6.2f}%)  "
            f"Greedy={r_greedy:7.2f} ({row['greedy_gap_pct']:+6.2f}%)  "
            f"FCFS={r_fcfs:7.2f} ({row['fcfs_gap_pct']:+6.2f}%)  "
            f"Random={r_random:7.2f} ({row['random_gap_pct']:+6.2f}%)"
        )

    # ------------------------------------------
    # Résumé des temps de calcul
    # ------------------------------------------

    time_methods = {
        "CP-SAT": "time_cp_sat",
        "DDQN": "time_ddqn",
        "DDQN + LS": "time_ls_ddqn"
    }

    print(f"\n=== Temps de calcul (classe {CLASSE}) ===")

    for method, column in time_methods.items():
        values = np.array([r[column] for r in rows])

        print(
            f"{method:<12} "
            f"Moyenne={values.mean():.4f}s | "
            f"Médiane={np.median(values):.4f}s | "
            f"Écart-type={values.std(ddof=1):.4f}s"
        )

    with open(f"runtime_{CLASSE}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["classe", "methode", "temps_moyen_s",
                        "temps_median_s", "temps_std_s"])

        for method, column in time_methods.items():
            values = np.array([r[column] for r in rows])

            writer.writerow([
                CLASSE,
                method,
                values.mean(),
                np.median(values),
                values.std(ddof=1)
            ])
    # --- sauvegarde du detail par instance (Etape 3, futur Table A.1) ---
    with open(f"detailed_results_{CLASSE}_1.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # --- statistiques agregees ---
    print(f"\n=== Statistiques agregees (classe {CLASSE}, {len(rows)} instances de test) ===")
    print(f"{'Methode':<10}{'Min':>10}{'Q1':>10}{'Mediane':>10}{'Moyenne':>10}{'Q3':>10}{'Max':>10}")
    methods = ["ddqn", "ls_ddqn", "greedy", "fcfs", "random"]
    gap_values = {}
    for method in methods:
        values = np.array([r[f"{method}_gap_pct"] for r in rows])
        gap_values[method] = values
        stats = [values.min(), np.percentile(values, 25), np.median(values),
                 values.mean(), np.percentile(values, 75), values.max()]
        print(f"{method:<10}" + "".join(f"{v:10.2f}" for v in stats))

    # -----------------------------------------------------------
    # FIGURE 1 : boxplot du gap (%) par methode
    # (representation visuelle directe de min/Q1/mediane/Q3/max)
    # -----------------------------------------------------------
    plt.figure(figsize=(9, 5))

    plt.boxplot(
        [gap_values[m] for m in methods],
        tick_labels=["DDQN", "DDQN + LS", "Greedy", "FCFS", "Random"]
    )

    plt.axhline(
        0,
        color="gray",
        linestyle="--",
        linewidth=1,
        label="CP-SAT"
    )

    plt.ylabel("Écart à CP-SAT (%)")
    plt.title(
        f"Distribution des écarts à CP-SAT par méthode "
        f"-- classe {CLASSE} ({len(rows)} instances)"
    )

    plt.legend()
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(f"boxplot_{CLASSE}_1.png", dpi=150)
    plt.show()

    # -----------------------------------------------------------
    # FIGURE 2 : recompense obtenue par methode, instance par instance
    # -----------------------------------------------------------
    ids = [r["id"] for r in rows]
    plt.figure(figsize=(10, 5))
    plt.plot(ids, [r["cp_sat_obj"] for r in rows], "o-", color="black", label="CP-SAT (optimum)")
    plt.plot(ids, [r["ddqn_reward"] for r in rows], "o-", label="DDQN")
    plt.plot(ids, [r["ls_ddqn_reward"] for r in rows],"o-", label="DDQN + LS")
    plt.plot(ids, [r["greedy_reward"] for r in rows], "o-", label="Greedy")
    plt.plot(ids, [r["fcfs_reward"] for r in rows], "o-", label="FCFS")
    plt.plot(ids, [r["random_reward"] for r in rows], "o-", label="Random")
    plt.xlabel("Identifiant de l'instance de test")
    plt.ylabel("Recompense obtenue")
    plt.title(f"Comparaison instance par instance - classe {CLASSE}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"comparison_courbe_{CLASSE}_1.png", dpi=150)
    plt.show()