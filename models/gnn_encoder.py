"""
Encodeur GNN heterogene : transforme le graphe construit par graph_builder.py
en embeddings de noeuds + un embedding global du graphe.

NOUVEAUTE (etude d'ablation) -- deux options sur l'encodeur :
  * conv_type = "gatv2" (defaut, ton architecture actuelle) ou "gat" (GAT v1) ;
  * use_stations = True (defaut) ou False : retire les noeuds 'station' ET les
    aretes de contact du graphe vu par le reseau (le graphe construit par
    graph_builder.py n'est PAS modifie : on ignore simplement ces parties ici).

Architecture en 3 etapes :

  1. EXTRACTION : projection lineaire par type de noeud (h_i' = W.h_i), puis
     N couches de message passing heterogene. Chaque type d'arete utilise une
     convolution a attention "edge-aware" (les features d'arete, ex. la fenetre
     de visibilite, influencent directement le score d'attention -- important
     ici puisque ces fenetres sont sur les aretes, pas sur les noeuds).

  2. AGREGATION : embedding global du graphe = concatenation des MOYENNES
     par type de noeud present (request/satellite[/station]). Le pooling
     (mean) garde une dimension FIXE quelle que soit la taille de l'instance.

  3. ESTIMATION : ActionScorer note une action candidate (requete i,
     satellite s) a partir de ses embeddings + de l'embedding global.

Difference GAT / GATv2 (a bien expliquer dans la memoire) :
  * GAT  (Velickovic 2018) : attention "statique" -- le classement des voisins
    ne depend pas du noeud destination qui les observe.
  * GATv2 (Brody 2022)     : attention "dynamique" -- la non-linearite est
    appliquee apres la combinaison source/destination, ce qui permet a chaque
    noeud destination de classer ses voisins differemment.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATv2Conv, GATConv

from core.graph_builder import NODE_FEATURE_DIMS, EDGE_FEATURE_DIMS

# construit automatiquement la liste des types d'arete (directs + inverses)
# a partir de graph_builder, pour ne jamais desynchroniser les deux fichiers
EDGE_TYPES = []
EDGE_DIMS = {}
for (s, rel, d), dim in EDGE_FEATURE_DIMS.items():
    EDGE_TYPES += [(s, rel, d), (d, f"rev_{rel}", s)]
    EDGE_DIMS[(s, rel, d)] = dim
    EDGE_DIMS[(d, f"rev_{rel}", s)] = dim

CONV_TYPES = {"gatv2": GATv2Conv, "gat": GATConv}


class HeteroGNNEncoder(nn.Module):
    def __init__(self, hidden_dim=32, heads=4, n_layers=2,
                 conv_type="gatv2", use_stations=True):
        super().__init__()
        assert hidden_dim % heads == 0, "hidden_dim doit etre divisible par heads"
        if conv_type not in CONV_TYPES:
            raise ValueError(f"conv_type inconnu : {conv_type} (choix : {list(CONV_TYPES)})")
        self.hidden_dim = hidden_dim
        self.conv_type = conv_type
        self.use_stations = use_stations

        # types de noeuds / d'aretes REELLEMENT utilises par ce reseau
        self.node_types = ["request", "satellite"] + (["station"] if use_stations else [])
        self.edge_types = [et for et in EDGE_TYPES
                           if use_stations or "station" not in (et[0], et[2])]

        # --- etape 1a : projection lineaire par type de noeud ---
        self.input_proj = nn.ModuleDict({
            ntype: nn.Linear(NODE_FEATURE_DIMS[ntype], hidden_dim) for ntype in self.node_types
        })

        # --- etape 1b : message passing heterogene (edge-aware) ---
        Conv = CONV_TYPES[conv_type]
        self.convs = nn.ModuleList()
        for _ in range(n_layers):
            conv = HeteroConv({
                et: Conv(hidden_dim, hidden_dim // heads, heads=heads,
                         edge_dim=EDGE_DIMS[et], add_self_loops=False)
                for et in self.edge_types
            }, aggr="mean")
            self.convs.append(conv)

    @property
    def graph_dim(self):
        """Taille de l'embedding global : hidden_dim x (nombre de types de noeuds utilises)."""
        return self.hidden_dim * len(self.node_types)

    def forward(self, data):
        """Renvoie un dict {type_de_noeud: embeddings [n_noeuds, hidden_dim]}."""
        x_dict = {ntype: self.input_proj[ntype](data[ntype].x) for ntype in self.node_types}
        edge_index_dict = {et: data[et].edge_index for et in self.edge_types}
        edge_attr_dict = {et: data[et].edge_attr for et in self.edge_types}

        for conv in self.convs:
            out = conv(x_dict, edge_index_dict, edge_attr_dict=edge_attr_dict)
            # un noeud sans arete entrante d'un type ne recoit rien de ce type ;
            # on restaure la cle a partir de x_dict pour ne jamais perdre de noeuds.
            for ntype in x_dict:
                if ntype not in out:
                    out[ntype] = x_dict[ntype]
            # connexion residuelle (anti over-smoothing, cf. Res-GAT)
            x_dict = {k: F.elu(v + x_dict[k]) for k, v in out.items()}

        return x_dict

    def graph_embedding(self, x_dict):
        """Etape 2 : agregation -> embedding global, taille FIXE (graph_dim)."""
        parts = []
        for ntype in self.node_types:
            v = x_dict[ntype]
            parts.append(v.mean(dim=0) if v.size(0) > 0 else torch.zeros(self.hidden_dim))
        return torch.cat(parts, dim=-1)


class HeteroGATEncoder(HeteroGNNEncoder):
    """Alias de compatibilite : ancien nom = GATv2 + stations."""

    def __init__(self, hidden_dim=32, heads=4, n_layers=2):
        super().__init__(hidden_dim, heads, n_layers, conv_type="gatv2", use_stations=True)


class ActionScorer(nn.Module):
    """Score une action candidate (requete i, satellite s) a partir de h_i, h_s
    et de l'embedding global du graphe (de taille graph_dim)."""

    def __init__(self, hidden_dim=32, graph_dim=None):
        super().__init__()
        graph_dim = 3 * hidden_dim if graph_dim is None else graph_dim   # defaut = ancien comportement
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + graph_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h_request, h_satellite, h_graph):
        combined = torch.cat([h_request, h_satellite, h_graph], dim=-1)
        return self.mlp(combined).squeeze(-1)


"""NB:
Pourquoi coller h_graph aussi, et pas seulement h_req et h_sat ? Parce que la qualite d'une action depend
du contexte global : acquerir une requete peu prioritaire n'a pas la meme valeur si le satellite choisi est presque plein
(mauvais pour l'equilibrage) ou si la constellation entiere est peu chargee. h_graph apporte cette information de contexte
que h_req et h_sat seuls ne peuvent pas donner."""