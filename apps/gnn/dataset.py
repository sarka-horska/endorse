"""
Graph dataset for the GNN: one graph per view (<data>/samples/<key>/views/<view>/view.h5).
Runs in the conda env `gnn` (torch, torch_geometric, h5py, scipy, pyyaml); does not import endorse.

Graph (decisions 2026-12-01, research_notes/trenovaci_data_navrh.md):
  nodes   = view nodes: cube nodes (node_dim 3) + fracture nodes (node_dim 2), disjoint sets
  edges   both directions of
          type 0  cube-cube          edges of the cube tetrahedra
          type 1  fracture-fracture  edges of the fracture triangles
          type 2  fracture-cube      fracture node <-> the 4 vertices of the cube tetrahedron
                                     it lies in (option a)
  edge_attr  [dx/L (3), |dx|/L, one-hot type (3), crosses, side]
          crosses  1 if a cube-cube edge passes through a fracture disc, else 0
          side     coupling edges: +1/-1 = side of the cube vertex w.r.t. the fracture normal; else 0

Data fields
  pos (N, 3), x (N, F) node features (see NODE_FEATURES), node_dim (N), node_fracture (N)
  u (N, K, 3), stress (N, K, 6) [Voigt 11 22 33 23 13 12], for the K loads in `loads`
  u_plus, u_minus (N, K, 3), cross_section (N, K): fracture nodes only (NaN elsewhere)
  loads: list of load names; sample: sample key
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree
from torch_geometric.data import Data

LOADS = [f"kubc_E{c}" for c in ("11", "22", "33", "23", "13", "12")] + \
        [f"subc_S{c}" for c in ("11", "22", "33", "23", "13", "12")]
NODE_FEATURES = ["is_fracture", "log10_E", "nu", "aperture/L", "frac_r/L", "nx", "ny", "nz"]
VOIGT = [0, 4, 8, 5, 2, 1]  # row-major 3x3 -> 11 22 33 23 13 12
CUBE, FRAC, COUPLING = 0, 1, 2


def unique_edges(cells: np.ndarray) -> np.ndarray:
    # all node pairs of each cell, each undirected edge once, (E, 2) with i < j
    k = cells.shape[1]
    pairs = np.concatenate([cells[:, [a, b]] for a in range(k) for b in range(a + 1, k)])
    return np.unique(np.sort(pairs, axis=1), axis=0)


def containing_tets(P, points, tets, k=32):
    # index of the tet each point lies in (largest minimal barycentric among nearest candidates)
    xyz = points[tets]
    _, cand = cKDTree(xyz.mean(axis=1)).query(P, k=min(k, len(tets)))
    best, best_min = np.full(len(P), -1), np.full(len(P), -np.inf)
    for j in range(cand.shape[1]):
        X = xyz[cand[:, j]]
        A = np.transpose(X[:, 1:] - X[:, :1], (0, 2, 1))
        lam = np.linalg.solve(A, (P - X[:, 0])[..., None])[..., 0]
        m = np.minimum(1 - lam.sum(1), lam.min(1))
        better = m > best_min
        best[better], best_min[better] = cand[better, j], m[better]
    assert best_min.min() > -1e-6, "a fracture node lies outside the cube mesh"
    return best


def crossing(points, edges, fractures) -> np.ndarray:
    # 1 where the segment crosses one of the fracture discs
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    out = np.zeros(len(edges))
    for fr in fractures:
        c, n, r = np.array(fr["center"]), np.array(fr["normal"]), fr["r"]
        da, db = (a - c) @ n, (b - c) @ n
        hit = da * db < 0
        t = da[hit] / (da[hit] - db[hit])
        x = a[hit] + t[:, None] * (b[hit] - a[hit])
        inside = np.linalg.norm(x - c - ((x - c) @ n)[:, None] * n, axis=1) <= r
        idx = np.where(hit)[0][inside]
        out[idx] = 1.0
    return out


def build_graph(view_path, loads=LOADS) -> Data:
    view_path = Path(view_path)
    sample_dir = view_path.parents[2]
    with open(sample_dir / "spec.yaml") as f:
        spec = yaml.safe_load(f)
    L = float(spec["geometry"]["L"])
    fractures = spec["fractures"]

    with h5py.File(view_path, "r") as h:
        m, inp = h["mesh"], h["inputs"]
        P, tets, tris = m["points"][()], m["tets"][()], m["tris"][()]
        node_dim, node_fracture = m["node_dim"][()], m["node_fracture"][()]
        E, nu, aperture = inp["E"][()], inp["nu"][()], inp["aperture"][()]
        frac_r, frac_normal = inp["frac_r"][()], inp["frac_normal"][()]
        tg = {name: {k: h["targets"][name][k][()] for k in h["targets"][name]} for name in loads}

    # edges
    e_cube = unique_edges(tets)
    e_frac = unique_edges(tris) if len(tris) else np.zeros((0, 2), dtype=np.int64)
    frac_nodes = np.where(node_dim == 2)[0]
    if len(frac_nodes):
        host = tets[containing_tets(P[frac_nodes], P, tets)]  # (n_frac_nodes, 4)
        e_coup = np.c_[np.repeat(frac_nodes, 4), host.ravel()]
    else:
        e_coup = np.zeros((0, 2), dtype=np.int64)
    und = np.concatenate([e_cube, e_frac, e_coup])
    etype = np.r_[np.full(len(e_cube), CUBE), np.full(len(e_frac), FRAC), np.full(len(e_coup), COUPLING)]

    crosses = np.zeros(len(und))
    crosses[:len(e_cube)] = crossing(P, e_cube, fractures)
    side = np.zeros(len(und))
    if len(e_coup):
        fnode, cnode = e_coup[:, 0], e_coup[:, 1]
        side[len(und) - len(e_coup):] = np.sign(np.einsum("ij,ij->i", P[cnode] - P[fnode],
                                                         frac_normal[fnode]))

    # both directions; dx and side flip with the direction
    src = np.r_[und[:, 0], und[:, 1]]
    dst = np.r_[und[:, 1], und[:, 0]]
    etype2, crosses2, side2 = np.r_[etype, etype], np.r_[crosses, crosses], np.r_[side, -side]
    dx = (P[dst] - P[src]) / L
    edge_attr = np.c_[dx, np.linalg.norm(dx, axis=1), np.eye(3)[etype2], crosses2, side2]

    x = np.c_[(node_dim == 2).astype(float), np.log10(E), nu, aperture / L, frac_r / L, frac_normal]

    def stack(key, comps=None):
        a = np.stack([tg[n][key] for n in loads], axis=1)
        return a[..., comps] if comps is not None else a

    return Data(
        pos=torch.tensor(P, dtype=torch.float32),
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=torch.tensor(np.stack([src, dst]), dtype=torch.long),
        edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
        edge_type=torch.tensor(etype2, dtype=torch.long),
        node_dim=torch.tensor(node_dim, dtype=torch.long),
        node_fracture=torch.tensor(node_fracture, dtype=torch.long),
        u=torch.tensor(stack("u"), dtype=torch.float32),
        stress=torch.tensor(stack("stress", VOIGT), dtype=torch.float32),
        u_plus=torch.tensor(stack("u_plus"), dtype=torch.float32),
        u_minus=torch.tensor(stack("u_minus"), dtype=torch.float32),
        cross_section=torch.tensor(stack("cross_section"), dtype=torch.float32),
        loads=list(loads),
        sample=sample_dir.name,
    )


def view_paths(data_root, campaign: str, view: str = "nc_h1") -> list:
    # views of the ok samples of a campaign, in campaign order
    import csv
    data_root = Path(data_root)
    with open(data_root / "campaigns" / f"{campaign}.csv") as f:
        keys = [row["hash"] for row in csv.DictReader(f)]
    paths = [data_root / "samples" / k / "views" / view / "view.h5" for k in keys]
    return [p for p in paths if p.exists()]


def split(paths: list, fractions=(0.8, 0.1, 0.1), seed: int = 0) -> tuple:
    # random split by sample (a sample never appears in two parts)
    order = np.random.default_rng(seed).permutation(len(paths))
    n_train = int(round(fractions[0] * len(paths)))
    n_val = int(round(fractions[1] * len(paths)))
    pick = lambda idx: [paths[i] for i in idx]
    return pick(order[:n_train]), pick(order[n_train:n_train + n_val]), pick(order[n_train + n_val:])


class ViewDataset(torch.utils.data.Dataset):
    # graphs built once and kept in memory (a view is ~1500 nodes)
    def __init__(self, paths, loads=LOADS):
        self.graphs = [build_graph(p, loads) for p in paths]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, i):
        return self.graphs[i]


def graph_diameter(data: Data) -> int:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, shortest_path
    n = data.num_nodes
    ei = data.edge_index.numpy()
    A = coo_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n)).tocsr()
    n_comp, _ = connected_components(A, directed=False)
    assert n_comp == 1, f"graph of {data.sample} has {n_comp} components"
    D = shortest_path(A, unweighted=True, directed=False)
    return int(D.max())


def main():
    ap = argparse.ArgumentParser(description="Build the graphs of a campaign and print statistics")
    ap.add_argument("campaign")
    ap.add_argument("--data", default="/home/sarka/doktorat/data")
    ap.add_argument("--view", default="nc_h1")
    args = ap.parse_args()
    paths = view_paths(args.data, args.campaign, args.view)
    ds = ViewDataset(paths)
    rows = []
    for g in ds:
        et = g.edge_type.numpy()
        rows.append(dict(sample=g.sample, nodes=g.num_nodes, frac_nodes=int((g.node_dim == 2).sum()),
                         e_cube=int((et == CUBE).sum() // 2), e_frac=int((et == FRAC).sum() // 2),
                         e_coup=int((et == COUPLING).sum() // 2),
                         crossing=int(g.edge_attr[:, 7].sum() // 2), diameter=graph_diameter(g),
                         nan_u=int(torch.isnan(g.u).sum()), nan_stress=int(torch.isnan(g.stress).sum())))
    keys = [k for k in rows[0] if k != "sample"]
    print(f"{len(rows)} graphs ({args.campaign}, view {args.view})")
    for k in keys:
        v = np.array([r[k] for r in rows])
        print(f"  {k:11s} min {v.min():6d}  mean {v.mean():8.1f}  max {v.max():6d}")
    tr, va, te = split(paths)
    print(f"  split by sample: train {len(tr)}, val {len(va)}, test {len(te)}")
    print(json.dumps({k: rows[0][k] for k in rows[0]}))


if __name__ == "__main__":
    main()
