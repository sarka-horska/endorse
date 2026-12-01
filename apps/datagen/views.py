"""
View of a sample: a non-conforming mesh of the same spec (same DFN), with NN inputs and the
conforming Flow123d solution (truth.h5) evaluated at its nodes. No Flow123d run is needed,
so one sample can have many views.

<sample dir>/views/<view name>/  mesh/ (non-conforming mesh), view.h5

view.h5
  attrs        view params (JSON), sample key
  /mesh        points (N, 3), tets (T, 4), tris (R, 3), tri_fracture (R)
               node_dim (N): 3 = cube node, 2 = fracture node (the two sets are disjoint)
               node_fracture (N): fracture index into spec fractures, -1 for cube nodes
  /locate      where each node lies in the conforming mesh (truth.h5 element indices):
               cube node:     tet, bary (4)
               fracture node: tri, tri_bary (3), tri_dist (distance to that conforming triangle),
                              tet_plus / tet_minus, bary_plus / bary_minus: the bulk on the two
                              sides (+ along the fracture normal)
               -1 / NaN where not applicable
  /inputs      E, nu (N); aperture (N) = initial cross_section (0 for cube nodes);
               frac_r (N) (0 for cube nodes); frac_normal (N, 3) (0 for cube nodes)
  /targets/<load>
               u (N, 3)        cube node: P1 in its tet; fracture node: P1 on the fracture triangle
               stress (N, 9)   cube node: its tet (P0); fracture node: the fracture triangle
               u_plus, u_minus, stress_plus, stress_minus (N, ...)   fracture nodes: bulk sides
               cross_section (N)   fracture nodes: aperture after deformation
"""
import json
import os
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from bgem.gmsh import gmsh_io
from endorse.common import workdir

import spec as specs
import sample
from micro_mesh import make_micro_mesh


def view_name(params: dict) -> str:
    return f"nc_h{params['step']:g}"


# ---------------------------------------------------------------- point location

def tet_barycentric(P, tet_xyz):
    # P (n, 3), tet_xyz (n, 4, 3) -> (n, 4)
    A = np.transpose(tet_xyz[:, 1:] - tet_xyz[:, :1], (0, 2, 1))
    lam = np.linalg.solve(A, (P - tet_xyz[:, 0])[..., None])[..., 0]
    return np.c_[1 - lam.sum(1), lam]


def locate_in_tets(P, points, tets, k=32):
    # Containing tet and barycentrics of each point; a point outside every tet (round-off on the
    # boundary) gets the tet with the largest minimal barycentric
    xyz = points[tets]
    tree = cKDTree(xyz.mean(axis=1))
    _, cand = tree.query(P, k=min(k, len(tets)))
    best_t = np.full(len(P), -1)
    best_b = np.zeros((len(P), 4))
    best_min = np.full(len(P), -np.inf)
    for j in range(cand.shape[1]):
        b = tet_barycentric(P, xyz[cand[:, j]])
        m = b.min(axis=1)
        better = m > best_min
        best_t[better], best_b[better], best_min[better] = cand[better, j], b[better], m[better]
    lost = best_min < -1e-6
    for i in np.where(lost)[0]:  # not among the nearest candidates: search all
        b = tet_barycentric(np.repeat(P[i:i + 1], len(tets), 0), xyz)
        t = np.argmax(b.min(axis=1))
        best_t[i], best_b[i], best_min[i] = t, b[t], b[t].min()
    return best_t, best_b, best_min


def locate_on_tris(P, points, tris):
    # Nearest triangle (orthogonal distance, barycentrics clamped to the triangle)
    xyz = points[tris]
    best = (np.full(len(P), -1), np.zeros((len(P), 3)), np.full(len(P), np.inf))
    for t in range(len(tris)):
        a, b, c = xyz[t]
        e1, e2 = b - a, c - a
        M = np.c_[e1, e2]
        st, *_ = np.linalg.lstsq(M, (P - a).T, rcond=None)
        bary = np.c_[1 - st.sum(0), st.T]
        bary = np.clip(bary, 0, None)
        bary /= bary.sum(1, keepdims=True)
        dist = np.linalg.norm(bary @ xyz[t] - P, axis=1)
        better = dist < best[2]
        best[0][better], best[1][better], best[2][better] = t, bary[better], dist[better]
    return best


# ---------------------------------------------------------------- the view

def nonconforming_mesh(spec: dict, mesh_dir: Path):
    cfg = sample.upscale_cfg(spec)
    cfg.mesh["conforming"] = False
    mesh_dir.mkdir(parents=True, exist_ok=True)
    with workdir(mesh_dir):
        micro = make_micro_mesh(cfg.geometry, cfg.mesh, None, cfg.materials.aperture_per_r,
                                work_dir=".", subc_support=False, fracture_set=sample.fracture_set(spec))
        io = gmsh_io.GmshIO(micro.mesh_file.path)

    ids = np.array(list(io.nodes))
    index = {nid: i for i, nid in enumerate(ids)}
    points = np.array([io.nodes[i] for i in ids])
    frac_of = {pid: int(name.rsplit("_", 1)[1]) for name, (pid, _d) in io.physical.items()
               if name.startswith(sample.FRACTURE_PREFIX)}
    tets, tris, tri_fracture = [], [], []
    for el_type, tags, nodes in io.elements.values():
        if el_type == 4:
            tets.append([index[n] for n in nodes])
        elif el_type == 2 and tags[0] in frac_of:
            tris.append([index[n] for n in nodes])
            tri_fracture.append(frac_of[tags[0]])
    tets = np.array(tets, dtype=np.int64).reshape(-1, 4)
    tris = np.array(tris, dtype=np.int64).reshape(-1, 3)
    tri_fracture = np.array(tri_fracture, dtype=np.int32)

    # keep only nodes of cube tets and fracture triangles (boundary faces reuse cube nodes)
    used = np.unique(np.r_[tets.ravel(), tris.ravel()])
    renum = np.full(len(points), -1)
    renum[used] = np.arange(len(used))
    points, tets, tris = points[used], renum[tets], renum[tris]

    node_dim = np.zeros(len(points), dtype=np.int8)
    node_dim[np.unique(tets)] = 3
    assert not np.any(node_dim[np.unique(tris)] == 3), "fracture and cube nodes are not disjoint"
    node_fracture = np.full(len(points), -1, dtype=np.int32)
    node_fracture[tris.ravel()] = np.repeat(tri_fracture, 3)
    node_dim[tris.ravel()] = 2
    return dict(points=points, tets=tets, tris=tris, tri_fracture=tri_fracture,
                node_dim=node_dim, node_fracture=node_fracture)


def locate(mesh: dict, truth: h5py.File, spec: dict) -> dict:
    tm = truth["mesh"]
    regions = json.loads(tm.attrs["regions"])
    c_points, c_tets, c_tris = tm["points"][()], tm["tets"][()], tm["tris"][()]
    c_tri_fracture = tm["tri_fracture"][()]
    in_box = np.where(tm["tet_region"][()] == regions["box"])[0]  # not the SUBC support tets

    P, n = mesh["points"], len(mesh["points"])
    loc = dict(tet=np.full(n, -1), bary=np.full((n, 4), np.nan),
               tri=np.full(n, -1), tri_bary=np.full((n, 3), np.nan), tri_dist=np.full(n, np.nan),
               tet_plus=np.full(n, -1), bary_plus=np.full((n, 4), np.nan),
               tet_minus=np.full(n, -1), bary_minus=np.full((n, 4), np.nan))

    cube = np.where(mesh["node_dim"] == 3)[0]
    t, b, _ = locate_in_tets(P[cube], c_points, c_tets[in_box])
    loc["tet"][cube], loc["bary"][cube] = in_box[t], b

    eps = 1e-4 * spec["mesh"]["step"]
    for i_fr, fr in enumerate(spec["fractures"]):
        nodes = np.where(mesh["node_fracture"] == i_fr)[0]
        if len(nodes) == 0:
            continue
        sel = np.where(c_tri_fracture == i_fr)[0]
        if len(sel):
            t, b, d = locate_on_tris(P[nodes], c_points, c_tris[sel])
            loc["tri"][nodes], loc["tri_bary"][nodes], loc["tri_dist"][nodes] = sel[t], b, d
        normal = np.array(fr["normal"])
        for side, sign in (("plus", 1.0), ("minus", -1.0)):
            t, b, _ = locate_in_tets(P[nodes] + sign * eps * normal, c_points, c_tets[in_box])
            loc[f"tet_{side}"][nodes], loc[f"bary_{side}"][nodes] = in_box[t], b
    return loc


def evaluate(loc: dict, g: h5py.Group) -> dict:
    # Targets of one load case at the view nodes
    u_tets, u_tris = g["u_tets"][()], g["u_tris"][()]
    s_tets, s_tris = g["stress_tets"][()], g["stress_tris"][()]
    cs_tris = g["cross_section_tris"][()]
    n = len(loc["tet"])
    out = {k: np.full((n, 3), np.nan) for k in ("u", "u_plus", "u_minus")}
    out.update({k: np.full((n, 9), np.nan) for k in ("stress", "stress_plus", "stress_minus")})
    out["cross_section"] = np.full(n, np.nan)

    def from_tets(tet_key, bary_key, u_key, s_key):
        i = np.where(loc[tet_key] >= 0)[0]
        t = loc[tet_key][i]
        out[u_key][i] = np.einsum("nk,nkd->nd", loc[bary_key][i], u_tets[t])
        out[s_key][i] = s_tets[t]

    from_tets("tet", "bary", "u", "stress")
    from_tets("tet_plus", "bary_plus", "u_plus", "stress_plus")
    from_tets("tet_minus", "bary_minus", "u_minus", "stress_minus")
    i = np.where(loc["tri"] >= 0)[0]
    t = loc["tri"][i]
    out["u"][i] = np.einsum("nk,nkd->nd", loc["tri_bary"][i], u_tris[t])
    out["stress"][i] = s_tris[t]
    out["cross_section"][i] = cs_tris[t]
    return out


def inputs(mesh: dict, spec: dict) -> dict:
    # NN inputs per node; material is constant for now (later: a field sampled at the points)
    n = len(mesh["points"])
    m = spec["material"]
    is_frac = mesh["node_dim"] == 2
    E = np.where(is_frac, m["fracture"]["E"], m["rock"]["E"])
    nu = np.where(is_frac, m["fracture"]["nu"], m["rock"]["nu"])
    r = np.zeros(n)
    normal = np.zeros((n, 3))
    for i_fr, fr in enumerate(spec["fractures"]):
        sel = mesh["node_fracture"] == i_fr
        r[sel], normal[sel] = fr["r"], fr["normal"]
    return dict(E=E, nu=nu, aperture=m["fracture"]["aperture_per_r"] * r, frac_r=r, frac_normal=normal)


def make_view(sample_dir, params: dict) -> Path:
    sample_dir = Path(sample_dir).absolute()
    spec = specs.load_spec(sample_dir / "spec.yaml")
    view_dir = sample_dir / "views" / view_name(params)
    out = view_dir / "view.h5"
    if out.exists():
        return out
    vspec = {**spec, "mesh": {**spec["mesh"], "step": float(params["step"])}}

    mesh = nonconforming_mesh(vspec, view_dir / "mesh")
    tmp = view_dir / "view.h5.tmp"
    with h5py.File(sample_dir / "truth.h5", "r") as truth, h5py.File(tmp, "w") as f:
        loc = locate(mesh, truth, spec)
        f.attrs["params"] = json.dumps(params)
        f.attrs["sample"] = sample_dir.name
        for group, data in (("mesh", mesh), ("locate", loc), ("inputs", inputs(mesh, spec))):
            g = f.create_group(group)
            for k, v in data.items():
                g.create_dataset(k, data=v, compression="gzip")
        for name, lg in truth["loads"].items():
            g = f.create_group(f"targets/{name}")
            for k, v in evaluate(loc, lg).items():
                g.create_dataset(k, data=v, compression="gzip")
    os.replace(tmp, out)
    return out


def to_vtu(view_path, vtu_path) -> None:
    # ParaView view of view.h5: the non-conforming mesh (cube tets + fracture triangles) with
    # point data at its nodes: inputs, and per load u_<load>, stress_<load> (3x3 row-major),
    # for fracture nodes also u_plus/u_minus_<load>, cross_section_<load> (NaN at cube nodes)
    import pyvista as pv
    with h5py.File(view_path, "r") as f:
        m = f["mesh"]
        points, tets, tris = m["points"][()], m["tets"][()], m["tris"][()]
        cells = np.concatenate([np.c_[np.full(len(tets), 4), tets].ravel(),
                                np.c_[np.full(len(tris), 3), tris].ravel()])
        types = np.r_[np.full(len(tets), pv.CellType.TETRA), np.full(len(tris), pv.CellType.TRIANGLE)]
        grid = pv.UnstructuredGrid(cells, types.astype(np.uint8), points)
        grid.cell_data["is_fracture"] = np.r_[np.zeros(len(tets)), np.ones(len(tris))].astype(np.int8)
        grid.point_data["node_dim"] = m["node_dim"][()]
        grid.point_data["node_fracture"] = m["node_fracture"][()]
        for k, v in f["inputs"].items():
            grid.point_data[k] = v[()]
        for name, g in f["targets"].items():
            for k, v in g.items():
                grid.point_data[f"{k}_{name}"] = v[()]
    grid.save(str(vtu_path))
