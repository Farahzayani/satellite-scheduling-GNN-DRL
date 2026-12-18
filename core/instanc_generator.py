"""
instance_generator.py
---------------------
Genere des instances SYNTHETIQUES du probleme integre acquisition-downlink :
requetes, satellites, stations sol, fenetres de visibilite et de contact.

La dynamique orbitale est SIMPLIFIEE : il n'y a pas de propagateur orbital.
Les fenetres de visibilite sont tirees au hasard ; les contacts satellite-station
sont periodiques (periode = periode orbitale du satellite) avec un decalage de
phase propre a chaque couple (satellite, station).

Les ordres de grandeur sont inspires d'un systeme agile LEO de type Pleiades
(memoire, debit, agilite, duree de passage) mais NE SONT PAS calibres sur des
donnees reelles. Tous les parametres sont centralises dans GeneratorConfig :
c'est la SOURCE UNIQUE pour le code ET pour le tableau du rapport
(voir `python -m core.instance_generator --table md|latex`).

Unites : temps en minutes, volumes en Go (gigaoctets), angles en degres.
`Satellite.rotation_speed` reste en deg/MIN (unite attendue par le simulateur et
le solveur CP-SAT) ; le generateur tire la vitesse en deg/s puis convertit.

Changements par rapport a l'ancienne version :
  1. vitesse de rotation tiree en deg/s (1,5-3,0) puis convertie en deg/min
     (avant : 1,5-3,0 interprete comme deg/min, soit ~50-100x trop lent) ;
  2. periode entre contacts = periode orbitale PROPRE a chaque satellite,
     U(94 ; 101) min (avant : U(80 ; 100), borne basse non physique) ;
  3. contacts decales par couple (satellite, station) via une phase aleatoire
     (avant : tous les satellites d'une station en contact simultane a chaque cycle).
ATTENTION : l'ordre des tirages aleatoires a change -> une meme seed ne donne
plus la meme instance qu'avant. Tout modele/resultat produit avec l'ancienne
version doit etre regenere.
"""

from dataclasses import dataclass
import random

from core.entities import (Request, Satellite, GroundStation,
                           VisibilityWindow, ContactWindow)


@dataclass(frozen=True)
class GeneratorConfig:
    # ---------------- requetes ----------------
    priorities: tuple = (1, 2, 3, 5, 8)        # choix uniforme discret
    volume: tuple = (1.0, 4.0)                 # Go
    duration: tuple = (0.5, 2.0)               # min (duree d'acquisition)
    max_opps_per_request: int = 2              # 1..max fenetres, satellites distincts
    window_slack: tuple = (1.0, 6.0)           # min ; longueur fenetre = duree + slack
    window_tail_margin: float = 30.0           # min ; debut de fenetre <= horizon - marge
    pointing: tuple = (-45.0, 45.0)            # deg
    # ---------------- satellites ----------------
    memory: tuple = (30.0, 60.0)               # Go
    rotation_deg_per_s: tuple = (1.5, 3.0)     # deg/s (converti en deg/min)
    stabilization: tuple = (0.2, 0.5)          # min
    orbital_period: tuple = (94.0, 101.0)      # min, tire PAR satellite (~470-810 km)
    # ---------------- stations sol ----------------
    datarate: tuple = (0.5, 1.2)               # Go/min
    contact_duration: tuple = (6.0, 10.0)      # min
    contact_jitter: tuple = (0.0, 5.0)         # min, decalage du debut de chaque passage
    pass_probability: float = 1.0              # proba qu'une orbite ait un passage utilisable
    #   1.0  -> un contact par orbite (~15 par jour et par couple) : cas haute latitude
    #   0.25 -> ~4 passages/jour : cas station hors haute latitude


DEFAULT_CONFIG = GeneratorConfig()


# ------------------------------------------------------------------
# CONSTRUCTION
# ------------------------------------------------------------------
def _build_satellites(n_satellites, rng, cfg):
    satellites, periods = [], []
    for s in range(n_satellites):
        satellites.append(Satellite(
            id=s,
            memory_capacity=rng.uniform(*cfg.memory),
            rotation_speed=rng.uniform(*cfg.rotation_deg_per_s) * 60.0,   # deg/s -> deg/min
            stabilization_time=rng.uniform(*cfg.stabilization),
        ))
        periods.append(rng.uniform(*cfg.orbital_period))                  # propre a chaque satellite
    return satellites, periods


def _build_ground_stations(n_ground_stations, periods, horizon, rng, cfg):
    ground_stations = []
    for g in range(n_ground_stations):
        raw = []
        for s, period in enumerate(periods):
            t = rng.uniform(0.0, period)            # phase propre au couple (satellite, station)
            while t < horizon:
                if cfg.pass_probability >= 1.0 or rng.random() < cfg.pass_probability:
                    start = t + rng.uniform(*cfg.contact_jitter)
                    end = start + rng.uniform(*cfg.contact_duration)
                    raw.append((start, end, s))
                t += period
        raw.sort()                                   # indices k uniques et croissants par station
        contacts = [ContactWindow(satellite_id=s, ground_station_id=g, contact_index=k,
                                  start=start, end=end)
                    for k, (start, end, s) in enumerate(raw)]
        ground_stations.append(GroundStation(id=g, datarate=rng.uniform(*cfg.datarate),
                                             contacts=contacts))
    return ground_stations


def _build_requests(n_requests, n_satellites, horizon, rng, cfg):
    requests = []
    for i in range(n_requests):
        priority = rng.choice(cfg.priorities)
        volume = rng.uniform(*cfg.volume)
        duration = rng.uniform(*cfg.duration)

        n_opps = rng.randint(1, min(cfg.max_opps_per_request, n_satellites) if n_satellites > 1 else 1)
        chosen_sats = rng.sample(range(n_satellites), k=min(n_opps, n_satellites))
        opportunities = []
        for o, s in enumerate(chosen_sats):
            win_start = rng.uniform(0, max(horizon - cfg.window_tail_margin, 1))
            win_len = rng.uniform(duration + cfg.window_slack[0], duration + cfg.window_slack[1])
            opportunities.append(VisibilityWindow(
                request_id=i, satellite_id=s, opp_index=o,
                start=win_start, end=win_start + win_len,
                pointing_angle=rng.uniform(*cfg.pointing),
            ))
        requests.append(Request(id=i, priority=priority, volume=volume, duration=duration,
                                opportunities=opportunities))
    return requests


def generate_instance(n_requests=8, n_satellites=2, n_ground_stations=2,
                      horizon=600.0, seed=None, config: GeneratorConfig = DEFAULT_CONFIG):
    seed = seed if seed is not None else random.randint(0, 10_000)
    rng = random.Random(seed)
    satellites, periods = _build_satellites(n_satellites, rng, config)
    ground_stations = _build_ground_stations(n_ground_stations, periods, horizon, rng, config)
    requests = _build_requests(n_requests, n_satellites, horizon, rng, config)
    return requests, satellites, ground_stations, horizon


# ------------------------------------------------------------------
# TABLEAU DES DISTRIBUTIONS POUR LE RAPPORT (genere depuis la config)
# ------------------------------------------------------------------
import re


def _fmt(x):
    return f"{x:g}".replace(".", ",")


def distribution_rows(cfg: GeneratorConfig = DEFAULT_CONFIG):
    """(groupe, parametre, distribution, unite, justification).
    Les symboles sont ecrits en LaTeX ($...$) ; table_markdown() les convertit en Unicode."""
    U = lambda ab: f"U({_fmt(ab[0])} ; {_fmt(ab[1])})"
    prio = "{" + ", ".join(str(p) for p in cfg.priorities) + "}"
    return [
        ("Requêtes", "Priorité $P_i$", f"uniforme discrète sur {prio}", "—",
         "Choix de modélisation (échelle quasi-Fibonacci) ; la littérature utilise des profits entiers de 1 à 10"),
        ("Requêtes", "Volume $V_i$", U(cfg.volume), "Go",
         "Scène 20×20 km à 0,5 m ≈ 2,4 Go brut (calcul)"),
        ("Requêtes", "Durée d'acquisition $d_i$", U(cfg.duration), "min",
         "Choix de modélisation"),
        ("Requêtes", "Nombre de fenêtres de visibilité", ("uniforme sur {1, 2}" if cfg.max_opps_per_request == 2 else f"uniforme sur {{1, …, {cfg.max_opps_per_request}}}") + ", satellites distincts", "—",
         "Choix de modélisation (requêtes supposées accessibles)"),
        ("Requêtes", "Début de fenêtre", f"U(0 ; H − {_fmt(cfg.window_tail_margin)})", "min",
         "Simplification : indépendant de l'orbite"),
        ("Requêtes", "Longueur de fenêtre", f"$d_i$ + U({_fmt(cfg.window_slack[0])} ; {_fmt(cfg.window_slack[1])})", "min",
         "Géométrie : ≤ 3,7 min à ±45°, ≤ 7,7 min à ±60° (700 km, calcul simplifié)"),
        ("Requêtes", "Angle de pointage", U(cfg.pointing), "deg",
         "Choix de modélisation (satellite agile)"),
        ("Satellites", "Mémoire $M_s$", U(cfg.memory), "Go",
         "Pléiades : 600 Gbit ≈ 75 Go"),
        ("Satellites", "Vitesse de rotation $v^{rot}_s$", f"{U(cfg.rotation_deg_per_s)} (stockée en deg/min)", "deg/s",
         "Pléiades : 60° en 25 s ≈ 2,4 deg/s"),
        ("Satellites", "Temps de stabilisation $t^{sta}_s$", U(cfg.stabilization), "min",
         "Choix de modélisation (non calibré)"),
        ("Satellites", "Période orbitale (par satellite)", U(cfg.orbital_period), "min",
         "Orbite circulaire d'altitude ≈ 470–810 km"),
        ("Stations", "Débit $B_g$", U(cfg.datarate), "Go/min",
         "Pléiades : 465 Mbit/s ≈ 3,5 Go/min (ordre de grandeur inférieur)"),
        ("Stations", "Durée d'un contact", U(cfg.contact_duration), "min",
         "Passage LEO typique < 10 min"),
        ("Stations", "Période entre contacts", "période orbitale $T_s$ du satellite ; phase initiale $\\mathcal{U}(0 ; T_s)$ par couple (satellite, station)", "min",
         "Simplification : pas de géométrie sol"),
        ("Stations", "Décalage de début de passage", U(cfg.contact_jitter), "min",
         "Choix de modélisation"),
        ("Stations", "Probabilité de passage par orbite", _fmt(cfg.pass_probability), "—",
         "1 = un contact par orbite (haute latitude) ; ≈ 0,25 pour une station hors haute latitude"),
    ]


_UNICODE = {"$P_i$": "Pᵢ", "$V_i$": "Vᵢ", "$d_i$": "dᵢ", "$M_s$": "Mₛ", "$B_g$": "B_g",
            "$v^{rot}_s$": "vₛ(rot)", "$t^{sta}_s$": "tₛ(sta)", "$\\mathcal{U}(0 ; T_s)$": "U(0 ; Tₛ)", "$T_s$": "Tₛ"}


def _md(s):
    for k, v in _UNICODE.items():
        s = s.replace(k, v)
    return s.replace("$", "")


def table_markdown(cfg: GeneratorConfig = DEFAULT_CONFIG):
    lines = ["| Groupe | Paramètre | Distribution | Unité | Justification |",
             "|---|---|---|---|---|"]
    for row in distribution_rows(cfg):
        lines.append("| " + " | ".join(_md(c) for c in row) + " |")
    return "\n".join(lines)


def _tex(s):
    """Echappe le texte hors des segments mathematiques ($...$) et met U(a ; b) en $\\mathcal{U}(a ; b)$."""
    out = []
    for i, seg in enumerate(s.split("$")):
        if i % 2:                                   # segment mathematique deja en LaTeX
            out.append(f"${seg}$")
            continue
        seg = (seg.replace("%", r"\%").replace("&", r"\&").replace("{", r"\{").replace("}", r"\}")
                  .replace("≈", r"$\approx$").replace("≤", r"$\leq$").replace("×", r"$\times$")
                  .replace("±", r"$\pm$").replace("−", "-").replace("…", r"\ldots{}").replace("—", "--"))
        seg = re.sub(r"U\(([^)]*)\)",
                     lambda m: r"$\mathcal{U}(" + m.group(1).replace(",", "{,}") + ")$", seg)
        out.append(seg)
    return "".join(out)


def table_latex(cfg: GeneratorConfig = DEFAULT_CONFIG):
    rows = [" & ".join(_tex(c) for c in row) + r" \\" for row in distribution_rows(cfg)]
    return ("\\begin{tabular}{>{\\raggedright\\arraybackslash}p{1.7cm}>{\\raggedright\\arraybackslash}p{3cm}>{\\raggedright\\arraybackslash}p{3.6cm}>{\\raggedright\\arraybackslash}p{1.2cm}>{\\raggedright\\arraybackslash}p{4.6cm}}\n\\hline\n"
            "Groupe & Paramètre & Distribution & Unité & Justification \\\\\n\\hline\n"
            + "\n".join(rows) + "\n\\hline\n\\end{tabular}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Affiche le tableau des distributions du générateur.")
    ap.add_argument("--table", choices=["md", "latex"], default="md")
    args = ap.parse_args()
    print(table_markdown() if args.table == "md" else table_latex())