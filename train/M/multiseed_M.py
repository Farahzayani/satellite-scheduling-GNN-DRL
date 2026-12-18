"""
Entrainement Double_DQN generalise.

Difference cle par rapport a train_double_dqn.py : la seed d'instance change a
CHAQUE episode (tiree aleatoirement dans TRAIN_SEEDS), au lieu d'une
seed fixe. L'agent apprend ainsi une politique qui doit fonctionner sur
des instances variees, pas une sequence d'actions par coeur pour un
seul cas.

Le suivi de progression se fait sur VAL_SEEDS (jamais vues par
l'entrainement), moyenne sur toutes les instances de validation. Le
meilleur modele (au sens de cette moyenne de validation) est sauvegarde
au fil de l'entrainement -- c'est CE fichier de poids qui sera charge
ensuite pour l'evaluation finale sur le jeu de test.
"""

import csv
import random
import numpy as np 
import matplotlib.pyplot as plt
import torch
import time


from core.instance_splits import TAILLE_CLASSES, TRAIN_SEEDS, VAL_SEEDS

from core.instanc_generator import generate_instance
from simulator.simulator import SatelliteSchedulingEnv
from models.double_dqn_agent import DDQNAgent
CLASSE = "M"                     # classe de taille utilisee pour cette phase d'entrainement
WEIGHTS = (0.05263157894736842,0.002362718962030994, 0.10481858457338683)  

N_EPISODES = 1200 
EPSILON_START, EPSILON_END, EPSILON_DECAY = 1.0, 0.05, 0.05 ** (1 / N_EPISODES)
BATCH_SIZE = 32
EVAL_EVERY = 5


def make_env(seed, classe=CLASSE):
    params = TAILLE_CLASSES[classe]
    requests, satellites, ground_stations, horizon = generate_instance(
        n_requests=params["n_requests"], n_satellites=params["n_satellites"],
        n_ground_stations=params["n_ground_stations"], horizon=params["horizon"], seed=seed)
    return SatelliteSchedulingEnv(requests, satellites, ground_stations, horizon,
                                   weights=WEIGHTS, seed=seed,max_steps=50)




def evaluate_on_seeds(agent, seeds):
    """Moyenne de la recompense (politique gloutonne, epsilon=0) sur un ensemble de seeds."""
    total = 0.0
    for seed in seeds:
        env = make_env(seed)
        env.reset()
        done = False
        while not done:
            action, _ = agent.select_action(env, epsilon=0.0)
            _, _, done, _ = env.step(action)
        total += env.total_reward
    return total / len(seeds)



def train_one_run(run_seed):
    """Entraîne un agent avec une seed de reproductibilité donnée."""
    t_run_start = time.perf_counter()
    # Reproductibilité de chaque entraînement
    torch.manual_seed(run_seed)
    random.seed(run_seed)
    np.random.seed(run_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(run_seed)

    rng = random.Random(run_seed)
    agent = DDQNAgent(seed=run_seed)

    epsilon = EPSILON_START
    best_val = -float("inf")
    train_history = []
    history = []

    for episode in range(1, N_EPISODES + 1):
        t_episode = time.time()

        # Une instance tirée de TRAIN_SEEDS à chaque épisode
        train_seed = rng.choice(TRAIN_SEEDS)

        env = make_env(train_seed)
        env.reset()
        done = False

        n_steps = 0
        time_action = 0
        time_env = 0
        time_train = 0

        while not done:
            t = time.time()
            action, graph_before = agent.select_action(env, epsilon)
            time_action += time.time() - t

            t = time.time()
            _, reward, done, _ = env.step(action)
            time_env += time.time() - t

            if action[0] == "acquire":
                agent.remember(
                    graph_before, action, reward, env, done
                )

                t = time.time()
                agent.train_step(BATCH_SIZE)
                time_train += time.time() - t

            n_steps += 1
        train_history.append((episode, env.total_reward))
        # Décroissance de epsilon à chaque épisode
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)

        print(
            f"Run {run_seed} | Episode {episode} | "
            f"seed instance={train_seed} | "
            f"reward train={env.total_reward:.2f} | "
            f"epsilon={epsilon:.3f} | "
            f"buffer={len(agent.buffer)} | "
            f"train_steps={agent.train_steps} | "
            f"total={time.time()-t_episode:.2f}s"
        )

        # Validation périodique sur les mêmes VAL_SEEDS
        if episode % EVAL_EVERY == 0:
            t_eval = time.time()

            val_reward = evaluate_on_seeds(agent, VAL_SEEDS)

            history.append((episode, val_reward))

            print(
                f"VALIDATION | Run {run_seed} | Episode {episode} | "
                f"reward={val_reward:.4f} | "
                f"best={max(best_val, val_reward):.4f} | "
                f"time={time.time()-t_eval:.2f}s"
            )

            # Sauvegarder le meilleur modèle de CE run
            if val_reward > best_val:
                best_val = val_reward
                torch.save(
                    agent.online.state_dict(),
                    f"BEST_DDQN_seed{run_seed}_{CLASSE}_1.pt"
                )

    # Historique propre à ce run
    with open(
        f"history_DDQN_seed{run_seed}_{CLASSE}_1.csv",
        "w",
        newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward_val"])
        writer.writerows(history)

    print(
        f"\nRun {run_seed} terminé | "
        f"Meilleure validation={best_val:.4f}"
    )
    training_time = time.perf_counter() - t_run_start

    print(
        f"Temps d'entraînement du run {run_seed} : "
        f"{training_time / 60:.2f} minutes"
    )

    return train_history, history, training_time


if __name__ == "__main__":
    all_training_times = []
    RUN_SEEDS = [0, 1, 2]
    all_histories = {}
    all_train_histories = {}
    all_histories = {}
    # Trois entraînements indépendants
    for run_seed in RUN_SEEDS:
        print("\n" + "=" * 60)
        print(f"DEBUT DU RUN {run_seed}")
        print("=" * 60)

        train_history, val_history , training_time = train_one_run(run_seed)

        all_training_times.append(training_time)
        all_train_histories[run_seed] = train_history
        all_histories[run_seed] = val_history

    # Vérifier que les trois courbes ont les mêmes épisodes
    episodes = [e for e, _ in all_histories[RUN_SEEDS[0]]]
    mean_time = np.mean(all_training_times)
    std_time = np.std(all_training_times, ddof=1)

    print("\n--- Temps d'entraînement ---")
    print(f"Classe : {CLASSE}")
    print(f"Moyenne : {mean_time / 60:.2f} min")
    print(f"Écart-type : {std_time / 60:.2f} min")

    for seed in RUN_SEEDS:
        assert [e for e, _ in all_histories[seed]] == episodes

    # Matrice : lignes = épisodes, colonnes = runs
    rewards_matrix = np.array([
        [r for _, r in all_histories[seed]]
        for seed in RUN_SEEDS
    ])

    mean_rewards = np.mean(rewards_matrix, axis=0)
    std_rewards = np.std(rewards_matrix, axis=0, ddof=1)

    # CSV récapitulatif
    with open(
        f"HISTORY_DDQN_3seeds_{CLASSE}_1.csv",
        "w",
        newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "episode",
            "reward_seed0",
            "reward_seed1",
            "reward_seed2",
            "mean_reward",
            "std_reward"
        ])
    with open(f"training_time_{CLASSE}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["classe", "run_seed", "temps_secondes"])

        for seed, duration in zip(RUN_SEEDS, all_training_times):
            writer.writerow([CLASSE, seed, duration])

        writer.writerow(["Moyenne", "", mean_time])
        writer.writerow(["Ecart-type", "", std_time])
    with open(
        f"history_train_seed{run_seed}_{CLASSE}_1.csv",
        "w",
        newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward_train"])
        writer.writerows(train_history)

        for i, episode in enumerate(episodes):
            writer.writerow([
                episode,
                *rewards_matrix[:, i],
                mean_rewards[i],
                std_rewards[i]
            ])

    # Courbes individuelles + moyenne
    plt.figure(figsize=(11, 6))

    for i, seed in enumerate(RUN_SEEDS):
        plt.plot(
            episodes,
            rewards_matrix[i],
            alpha=0.35,
            linewidth=1,
            label=f"Run seed={seed}"
        )

    plt.plot(
        episodes,
        mean_rewards,
        color="black",
        linewidth=2,
        label="Moyenne des 3 runs"
    )

    plt.fill_between(
        episodes,
        mean_rewards - std_rewards,
        mean_rewards + std_rewards,
        color="gray",
        alpha=0.2,
        label="± 1 écart-type"
    )

    plt.xlabel("Épisode")
    plt.ylabel("Récompense moyenne de validation")
    plt.title(
        f"Double DQN - Validation sur 3 entraînements indépendants "
        f"(classe {CLASSE})"
    )
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        f"DDQN_3SEEDS_{CLASSE}_1.png",
        dpi=150
    )
    plt.show()

    print("\nEntraînements terminés.")
    print("Courbe moyenne et CSV récapitulatif sauvegardés.")

    plt.figure(figsize=(11, 6))

    for seed, hist in all_train_histories.items():
        episodes = [e for e, _ in hist]
        rewards = [r for _, r in hist]

        plt.plot(
            episodes,
            rewards,
            alpha=0.35,
            linewidth=0.8,
            label=f"Seed {seed}"
        )

    plt.xlabel("Épisode")
    plt.ylabel("Récompense d'entraînement")
    plt.title("Évolution de la récompense d'entraînement du Double DQN")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("DDQN_training_3seeds_M_1.png", dpi=150)
    plt.show()