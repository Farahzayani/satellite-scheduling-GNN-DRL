"""
Operateurs d'amelioration locale (tache 7 du sujet, section 4.7 du memoire) -- version 2.

Un PLAN est une liste d'entrees {"request", "satellite", "opp_index", "key"}, ou "key" est la
position chronologique voulue de l'acquisition (son instant de debut dans le plan de depart).
Le rejeu execute les entrees triees par "key". Comme l'horloge du simulateur est monotone
(une acquisition ne peut pas commencer avant l'instant courant), toute entree devenue
irrealisable apres une modification est simplement ignoree.

Valeur d'un plan = recompense totale du rejeu + terme terminal d'equilibrage, MEME si des actions
valides restent non jouees (l'episode n'est alors pas termine et step() n'a pas ajoute ce terme).

Trois voisinages, chacun accepte seulement une amelioration STRICTE obtenue par re-simulation :
  1. swap_adjacent_in_satellite : echange deux acquisitions consecutives d'un meme satellite
  2. swap_between_satellites    : echange l'affectation satellite de deux requetes
  3. greedy_insert_unplanned    : insere les requetes non planifiees, priorite decroissante

Composition : descente a voisinages variables (VND, Mladenovic & Hansen 1997). Des qu'un
operateur ameliore le plan, on repart du premier ; on s'arrete quand plus aucun ne l'ameliore.
"""

import copy
import random

from simulator.simulator import SatelliteSchedulingEnv


# ---------------------------------------------------------------------------
# Contexte, evaluation
# ---------------------------------------------------------------------------
def make_ctx(requests, satellites, ground_stations, horizon, weights, seed):
    return {"requests": requests, "satellites": satellites, "ground_stations": ground_stations,
            "horizon": horizon, "weights": weights, "seed": seed}


def new_env(ctx):
    return SatelliteSchedulingEnv(ctx["requests"], ctx["satellites"], ctx["ground_stations"],
                                   ctx["horizon"], weights=ctx["weights"], seed=ctx["seed"])


def plan_value(env):
    """Recompense totale, terme terminal d'equilibrage inclus meme si l'episode n'est pas termine."""
    value = env.total_reward
    if not env.done:
        value += env._terminal_balance_penalty()
    return value


def replay_plan(ctx, plan):
    env = new_env(ctx)
    env.reset()
    for entry in sorted(plan, key=lambda e: e["key"]):
        if env.done:
            break
        action = ("acquire", entry["request"], entry["satellite"], entry["opp_index"])
        if action in env.get_valid_actions():
            env.step(action)
    return env


def evaluate(ctx, plan):
    return plan_value(replay_plan(ctx, plan))


def get_plan(choose_action, ctx):
    """Joue un episode avec `choose_action(env) -> action` (agent ou heuristique) et enregistre
    le plan obtenu. Renvoie (plan, valeur).
      agent      : lambda env: agent.select_action(env, epsilon=0.0)[0]
      heuristique: lambda env: greedy_priority_policy(env)"""
    env = new_env(ctx)
    env.reset()
    plan, done = [], False
    while not done:
        action = choose_action(env)
        _, _, done, _ = env.step(action)
        if action[0] == "acquire":
            t_start = next(e["t_start"] for e in reversed(env.plan)
                           if e["type"] == "acquire" and e["request"] == action[1])
            plan.append({"request": action[1], "satellite": action[2],
                         "opp_index": action[3], "key": t_start})
    return plan, plan_value(env)


# ---------------------------------------------------------------------------
# Voisinages : renvoient (nouveau_plan, valeur) si amelioration, sinon (None, valeur_de_base)
# ---------------------------------------------------------------------------
def swap_adjacent_in_satellite(ctx, plan, rng, max_moves):
    base = evaluate(ctx, plan)
    by_sat = {}
    for idx in sorted(range(len(plan)), key=lambda i: plan[i]["key"]):
        by_sat.setdefault(plan[idx]["satellite"], []).append(idx)
    moves = [(idxs[k], idxs[k + 1]) for idxs in by_sat.values() for k in range(len(idxs) - 1)]
    rng.shuffle(moves)
    for i, j in moves[:max_moves]:
        new_plan = copy.deepcopy(plan)
        new_plan[i]["key"], new_plan[j]["key"] = plan[j]["key"], plan[i]["key"]
        value = evaluate(ctx, new_plan)
        if value > base + 1e-9:
            return new_plan, value
    return None, base


def swap_between_satellites(ctx, plan, rng, max_moves):
    by_id = {r.id: r for r in ctx["requests"]}
    base = evaluate(ctx, plan)
    moves = []
    for i in range(len(plan)):
        for j in range(i + 1, len(plan)):
            ei, ej = plan[i], plan[j]
            if ei["satellite"] == ej["satellite"]:
                continue
            oi = next((o for o, opp in enumerate(by_id[ei["request"]].opportunities)
                       if opp.satellite_id == ej["satellite"]), None)
            oj = next((o for o, opp in enumerate(by_id[ej["request"]].opportunities)
                       if opp.satellite_id == ei["satellite"]), None)
            if oi is not None and oj is not None:
                moves.append((i, j, oi, oj))
    rng.shuffle(moves)
    for i, j, oi, oj in moves[:max_moves]:
        new_plan = copy.deepcopy(plan)
        for idx, other_sat, o in ((i, plan[j]["satellite"], oi), (j, plan[i]["satellite"], oj)):
            opp = by_id[new_plan[idx]["request"]].opportunities[o]
            new_plan[idx].update(satellite=other_sat, opp_index=o, key=opp.start)
        value = evaluate(ctx, new_plan)
        if value > base + 1e-9:
            return new_plan, value
    return None, base


def greedy_insert_unplanned(ctx, plan, rng, max_moves):
    base = evaluate(ctx, plan)
    planned = {e["request"] for e in plan}
    leftover = sorted((r for r in ctx["requests"] if r.id not in planned), key=lambda r: -r.priority)
    tried = 0
    for r in leftover:
        for o_idx, opp in enumerate(r.opportunities):
            if tried >= max_moves:
                return None, base
            tried += 1
            new_plan = plan + [{"request": r.id, "satellite": opp.satellite_id,
                                "opp_index": o_idx, "key": opp.start}]
            value = evaluate(ctx, new_plan)
            if value > base + 1e-9:
                return new_plan, value
    return None, base


OPERATORS = [
    ("echange consecutif intra-satellite", swap_adjacent_in_satellite),
    ("permutation inter-satellites", swap_between_satellites),
    ("insertion gloutonne", greedy_insert_unplanned),
]


# ---------------------------------------------------------------------------
# Composition VND
# ---------------------------------------------------------------------------
def improve_plan(ctx, plan, seed=0, max_moves=60, verbose=True):
    """Descente a voisinages variables. Renvoie (plan, valeur, bilan) ; le bilan donne, par
    operateur, le gain cumule et le nombre de mouvements acceptes (tableau du chapitre 5)."""
    rng = random.Random(seed)
    value = start_value = evaluate(ctx, plan)
    gains = {name: 0.0 for name, _ in OPERATORS}
    accepted = {name: 0 for name, _ in OPERATORS}

    improved = True
    while improved:
        improved = False
        for name, op in OPERATORS:
            new_plan, new_value = op(ctx, plan, rng, max_moves)
            if new_plan is not None:
                gains[name] += new_value - value
                accepted[name] += 1
                plan, value = new_plan, new_value
                improved = True
                break                      # VND : on repart du premier voisinage

    if verbose:
        print(f"Valeur de depart : {start_value:.2f}")
        for name, _ in OPERATORS:
            print(f"  {name:36s} gain={gains[name]:+.2f}  mouvements acceptes={accepted[name]}")
        print(f"Valeur finale    : {value:.2f}")
    return plan, value, {"start": start_value, "end": value, "gains": gains, "accepted": accepted}