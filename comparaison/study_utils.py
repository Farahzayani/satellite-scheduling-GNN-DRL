
"""
Fonctions utilitaires pour l'etude d'ablation.

Les six variantes utilisent exactement la meme procedure d'entrainement :
  - gatv2+sta
  - gatv2-sta
  - gat+sta
  - gat-sta
  - mlp+sta
  - mlp-sta
"""

import contextlib
import csv
import inspect
import io
import json
import os
import random
import time

import numpy as np
import torch

from core.instance_splits import TAILLE_CLASSES, TRAIN_SEEDS, VAL_SEEDS
from core.instanc_generator import generate_instance
from simulator.simulator import SatelliteSchedulingEnv
from models.double_dqn_agent import DDQNAgent


# ------------------------------------------------------------------
# PARAMETRES COMMUNS
# ------------------------------------------------------------------

WEIGHTS = (0.05263157894736842, 0.002362718962030994, 0.10481858457338683)

N_EPISODES = 1200
EPSILON_START = 1.0
EPSILON_END = 0.05
BATCH_SIZE = 32
EVAL_EVERY = 5

# Nom -> arguments de DDQNAgent.
VARIANTS = {
    "gatv2+sta": dict(arch="gatv2", use_stations=True),
    "gatv2-sta": dict(arch="gatv2", use_stations=False),
    "gat+sta":   dict(arch="gat", use_stations=True),
    "gat-sta":   dict(arch="gat", use_stations=False),
    "mlp+sta":   dict(arch="mlp", use_stations=True),
    "mlp-sta":   dict(arch="mlp", use_stations=False),
}

REFERENCE_VARIANT = "gatv2+sta"


# ------------------------------------------------------------------
# INSTANCES, ENVIRONNEMENT, INDICATEURS
# ------------------------------------------------------------------

def max_steps_for(classe):
    return max(50, 2 * TAILLE_CLASSES[classe]["n_requests"])


def make_instance(seed, classe):
    p = TAILLE_CLASSES[classe]

    return generate_instance(
        n_requests=p["n_requests"],
        n_satellites=p["n_satellites"],
        n_ground_stations=p["n_ground_stations"],
        horizon=p["horizon"],
        seed=seed
    )


def make_env(seed, classe, weights=WEIGHTS):
    requests, satellites, ground_stations, horizon = make_instance(
        seed, classe
    )

    return SatelliteSchedulingEnv(
        requests,
        satellites,
        ground_stations,
        horizon,
        weights=weights,
        seed=seed,
        max_steps=max_steps_for(classe)
    )


def episode_kpis(env):
    """Indicateurs de fin d'episode."""

    reqs = list(env.requests.values())

    prio_tot = sum(r.priority for r in reqs) or 1.0

    acquired = [r for r in reqs if r.status >= 1]

    delays = [
        r.t_downlink - r.t_end
        for r in reqs
        if r.t_downlink is not None
    ]

    pen = env._terminal_balance_penalty()
    balance_E = (-pen / env.alpha3) if env.alpha3 else 0.0

    return {
        "reward": env.total_reward,
        "n_acq": len(acquired),
        "prio_frac": sum(r.priority for r in acquired) / prio_tot,
        "mean_delay": float(np.mean(delays)) if delays else 0.0,
        "balance_E": balance_E,
    }


# ------------------------------------------------------------------
# AGENTS : CONSTRUCTION, EVALUATION, CHARGEMENT
# ------------------------------------------------------------------

def build_agent(variant, seed=0):
    """Construit l'agent correspondant a la variante demandee."""

    if variant not in VARIANTS:
        raise ValueError(f"Variante inconnue : {variant}")

    return DDQNAgent(
        seed=seed,
        **VARIANTS[variant]
    )


def count_params(variant):
    return sum(
        p.numel()
        for p in build_agent(variant).online.parameters()
    )


def evaluate_agent(agent, classe, seeds, weights=WEIGHTS):
    """Evaluation gloutonne (epsilon=0) sur plusieurs instances."""

    rows = []

    for seed in seeds:
        env = make_env(seed, classe, weights)
        env.reset()

        done = False

        while not done:
            action, _ = agent.select_action(env, epsilon=0.0)
            _, _, done, _ = env.step(action)

        k = episode_kpis(env)
        k["instance_seed"] = seed
        rows.append(k)

    return rows


def mean_reward(agent, classe, seeds, weights=WEIGHTS):
    """Recompense moyenne sur les seeds de validation."""

    results = evaluate_agent(agent, classe, seeds, weights)

    return float(np.mean([r["reward"] for r in results]))


def run_name(variant, train_class, seed):
    return f"{variant}__train{train_class}__seed{seed}"


def load_agent(ckpt_path):
    """Recharge un checkpoint sauvegarde par train_agent()."""

    ckpt = torch.load(ckpt_path, weights_only=True)

    agent = build_agent(
        ckpt["variant"],
        seed=ckpt.get("seed", 0)
    )

    agent.online.load_state_dict(ckpt["model"])
    agent.reward_norm.load_state_dict(ckpt["reward_norm"])

    return agent, ckpt


# ------------------------------------------------------------------
# ENTRAINEMENT : MEME PROTOCOLE QUE multiseed_S.py
# ------------------------------------------------------------------

def train_agent(
    variant,
    train_class,
    seed,
    out_dir,
    n_episodes=N_EPISODES,
    weights=WEIGHTS,
    eval_every=EVAL_EVERY,
    batch_size=BATCH_SIZE,
    log_every=100
):
    """
    Entraine un agent pour une variante, une classe et une seed.

    La boucle d'entrainement reprend celle de multiseed_S.py.
    Seule l'architecture de l'agent change selon variant.

    Le meilleur modele est sauvegarde selon la recompense moyenne
    obtenue sur VAL_SEEDS.

    Si le checkpoint existe deja, l'entrainement est ignore.
    """

    # --------------------------------------------------------------
    # Dossiers et nom du checkpoint
    # --------------------------------------------------------------

    ckpt_dir = os.path.join(out_dir, "checkpoints")
    hist_dir = os.path.join(out_dir, "histories")

    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(hist_dir, exist_ok=True)

    name = run_name(variant, train_class, seed)

    ckpt_path = os.path.join(
        ckpt_dir,
        name + ".pt"
    )

    if os.path.exists(ckpt_path):
        return {
            "name": name,
            "skipped": True
        }

    # --------------------------------------------------------------
    # Reproductibilite : meme initialisation que multiseed_S.py
    # --------------------------------------------------------------

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    rng = random.Random(seed)

    # Construction de l'agent selon la variante
    agent = build_agent(variant, seed)

    # --------------------------------------------------------------
    # Parametres epsilon-greedy
    # --------------------------------------------------------------

    epsilon = EPSILON_START

    epsilon_decay = EPSILON_END ** (1.0 / n_episodes)

    best_val = -float("inf")
    best_state = None
    best_norm = None
    best_ep = 0

    history = []

    t0 = time.perf_counter()

    # --------------------------------------------------------------
    # Boucle principale d'entrainement
    # --------------------------------------------------------------

    for episode in range(1, n_episodes + 1):

        # Une instance tiree aleatoirement a chaque episode
        train_seed = rng.choice(TRAIN_SEEDS)

        env = make_env(
            train_seed,
            train_class,
            weights
        )

        env.reset()
        done = False

        # Meme logique que multiseed_S.py :
        # aucune aggregation des recompenses des actions wait.
        while not done:

            action, graph_before = agent.select_action(
                env,
                epsilon
            )

            _, reward, done, _ = env.step(action)

            if action[0] == "acquire":

                agent.remember(
                    graph_before,
                    action,
                    reward,
                    env,
                    done
                )

                # min_buffer_size=250 est utilise par defaut
                # dans DDQNAgent.train_step().
                agent.train_step(batch_size)

        # Decroissance d'epsilon a chaque episode
        epsilon = max(
            EPSILON_END,
            epsilon * epsilon_decay
        )

        # ----------------------------------------------------------
        # Validation periodique sur VAL_SEEDS
        # ----------------------------------------------------------

        if episode % eval_every == 0 or episode == n_episodes:

            val_reward = mean_reward(
                agent,
                train_class,
                VAL_SEEDS,
                weights
            )

            history.append((
                episode,
                val_reward,
                epsilon
            ))

            # Sauvegarder le meilleur modele de ce run
            if val_reward > best_val:

                best_val = val_reward
                best_ep = episode

                best_state = {
                    k: v.detach().clone()
                    for k, v in agent.online.state_dict().items()
                }

                best_norm = dict(
                    agent.reward_norm.state_dict()
                )

        # ----------------------------------------------------------
        # Affichage de progression
        # ----------------------------------------------------------

        if log_every and episode % log_every == 0:

            latest_val = (
                history[-1][1]
                if history
                else float("nan")
            )

            print(
                f"[{name}] "
                f"Episode {episode}/{n_episodes} | "
                f"instance={train_seed} | "
                f"reward_train={env.total_reward:.2f} | "
                f"epsilon={epsilon:.3f} | "
                f"buffer={len(agent.buffer)} | "
                f"train_steps={agent.train_steps} | "
                f"val={latest_val:.4f} | "
                f"best={best_val:.4f}@{best_ep}",
                flush=True
            )

    # --------------------------------------------------------------
    # Sauvegarde du meilleur checkpoint
    # --------------------------------------------------------------

    if best_state is None:
        raise RuntimeError(
            f"Aucun checkpoint valide pour {name}. "
            "Verifier eval_every et n_episodes."
        )

    torch.save(
        {
            "model": best_state,
            "reward_norm": best_norm,
            "variant": variant,
            "train_class": train_class,
            "seed": seed,
            "episodes": n_episodes,
            "best_val": best_val,
            "best_episode": best_ep,
            "weights": list(weights)
        },
        ckpt_path
    )

    # --------------------------------------------------------------
    # Sauvegarde de l'historique de validation
    # --------------------------------------------------------------

    hist_path = os.path.join(
        hist_dir,
        name + ".csv"
    )

    with open(hist_path, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            "episode",
            "reward_val",
            "epsilon"
        ])

        writer.writerows(history)

    training_time = time.perf_counter() - t0

    print(
        f"\nRun termine : {name} | "
        f"Meilleure validation={best_val:.4f} "
        f"a l'episode {best_ep} | "
        f"Temps={training_time / 60:.2f} min",
        flush=True
    )

    return {
        "name": name,
        "skipped": False,
        "best_val": best_val,
        "best_episode": best_ep,
        "seconds": training_time
    }


def train_task(task):
    """Point d'entree pour les processus d'entrainement paralleles."""

    torch.set_num_threads(1)

    return train_agent(**task)


# ------------------------------------------------------------------
# REFERENCES : CP-SAT, GREEDY, FCFS, RANDOM (AVEC CACHE)
# ------------------------------------------------------------------

def _quiet_import():
    """
    Certains modules affichent des messages lors de leur import.
    On redirige leur sortie pour garder un affichage propre.
    """

    with contextlib.redirect_stdout(io.StringIO()):

        from heuristics.baselines import (
            greedy_priority_policy,
            fcfs_policy,
            random_policy,
            run_episode
        )

        import solveur_cp_sat

    return (
        greedy_priority_policy,
        fcfs_policy,
        random_policy,
        run_episode,
        solveur_cp_sat
    )


def get_references(
    classe,
    seeds,
    weights,
    cache_path,
    use_cpsat=True,
    cpsat_time=None,
    log=print
):
    """
    Calcule les references par instance :
    CP-SAT theorique, CP-SAT rejoue, Greedy, FCFS et Random.

    Les resultats sont sauvegardes dans un cache JSON reprenable.
    """

    cache = (
        json.load(open(cache_path))
        if os.path.exists(cache_path)
        else {}
    )

    (
        greedy_p,
        fcfs_p,
        random_p,
        run_episode,
        solver_mod
    ) = _quiet_import()

    supports_time = (
        "max_time"
        in inspect.signature(solver_mod.solve_exact).parameters
    )

    out = {}

    for seed in seeds:

        key = (
            f"{classe}|{seed}|"
            f"{','.join(f'{w:g}' for w in weights)}"
        )

        entry = cache.get(key, {})

        # ----------------------------------------------------------
        # References heuristiques
        # ----------------------------------------------------------

        if "greedy" not in entry:

            for nm, pol in (
                ("greedy", greedy_p),
                ("fcfs", fcfs_p)
            ):

                env = make_env(seed, classe, weights)

                run_episode(env, pol)

                entry[nm] = env.total_reward

            env = make_env(seed, classe, weights)

            run_episode(
                env,
                random_p,
                rng=random.Random(seed)
            )

            entry["random"] = env.total_reward

        # ----------------------------------------------------------
        # References CP-SAT
        # ----------------------------------------------------------

        if use_cpsat and (
            "cp_sat" not in entry
            or "cp_replay" not in entry
        ):

            requests, satellites, ground_stations, horizon = (
                make_instance(seed, classe)
            )

            kwargs = (
                {"max_time": cpsat_time}
                if supports_time and cpsat_time
                else {}
            )

            log(
                f"  CP-SAT classe {classe} seed {seed} ..."
            )

            res = solver_mod.solve_exact(
                requests,
                satellites,
                ground_stations,
                horizon,
                weights,
                **kwargs
            )

            entry["cp_sat"] = res["objective_real"]
            entry["cp_status"] = res["status_short"]

            # Rejouer le plan CP-SAT dans le simulateur.
            # Le resultat est distinct de l'objectif theorique CP-SAT.
            env = SatelliteSchedulingEnv(
                requests,
                satellites,
                ground_stations,
                horizon,
                weights=weights,
                seed=seed
            )

            with contextlib.redirect_stdout(io.StringIO()):

                solver_mod.replay_plan_in_simulator(
                    env,
                    res["plan"]
                )

            entry["cp_replay"] = env.total_reward

        # ----------------------------------------------------------
        # Mise a jour du cache
        # ----------------------------------------------------------

        cache[key] = entry
        out[seed] = entry

        os.makedirs(
            os.path.dirname(cache_path) or ".",
            exist_ok=True
        )

        with open(cache_path, "w") as f:
            json.dump(cache, f, indent=1)

    return out
