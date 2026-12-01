"""
Flow123d output (gmsh .msh, one load case) -> truth.h5 of the sample.

truth.h5:
  /mesh/points      (N, 3)     nodes of the conforming input mesh
  /mesh/tets        (T, 4)     node indices into points;   /mesh/tet_region (T)
  /mesh/tris        (R, 3)     fracture triangles;         /mesh/tri_fracture (R) index into spec fractures
  /mesh attrs       regions    JSON {region name: gmsh physical id}
  /loads/<name>/u_tets   (T, 4, 3)   displacement at the element's nodes (Flow123d ElementNodeData,
               /u_tris   (R, 3, 3)   so a jump across a fracture is kept)
               /stress_tets (T, 9), /stress_tris (R, 9)   row-major 3x3, per element
  /loads/<name> attrs  bc, voigt, value, load_tensor, flow123d_version, seconds
Elements are in Flow123d output order; boundary elements are not part of the output.
"""
import json

import h5py
import numpy as np
from scipy.spatial import cKDTree

from bgem.gmsh import gmsh_io

TET, TRI = 4, 2  # gmsh element types


def _last_step(data: dict):
    return data[max(data)]


def read_flow_output(msh_path, input_mesh_path, fracture_prefix: str) -> dict:
    # Read the solution and express its connectivity in the nodes of the input mesh
    # (Flow123d writes a discontinuous mesh: every element has its own copies of the nodes)
    inp = gmsh_io.GmshIO(str(input_mesh_path))
    out = gmsh_io.GmshIO(str(msh_path))

    in_ids = np.array(list(inp.nodes))
    in_xyz = np.array([inp.nodes[i] for i in in_ids])
    tree = cKDTree(in_xyz)
    tol = 1e-9 * np.ptp(in_xyz, axis=0).max()

    regions = {name: int(pid) for name, (pid, _dim) in inp.physical.items()}
    frac_of_region = {pid: int(name.rsplit("_", 1)[1]) for name, pid in regions.items()
                      if name.startswith(fracture_prefix)}

    u_item = _last_step(out.element_node_data["displacement"])
    s_item = _last_step(out.element_data["stress"])
    el_ids = np.asarray(s_item.tags)
    assert np.array_equal(el_ids, np.asarray(u_item.tags))
    stress = np.asarray(s_item.values, dtype=float)
    u = u_item.values

    parts = {TET: dict(nodes=[], region=[], u=[], stress=[]),
             TRI: dict(nodes=[], region=[], u=[], stress=[])}
    for k, eid in enumerate(el_ids):
        el_type, tags, node_ids = out.elements[eid]
        p = parts[el_type]
        xyz = np.array([out.nodes[n] for n in node_ids])
        dist, idx = tree.query(xyz)
        assert dist.max() <= tol, f"element {eid}: node not found in the input mesh"
        p["nodes"].append(idx)
        p["region"].append(tags[0])
        # ElementNodeData values follow Flow123d's internal node order, which is the order of the
        # element's (consecutive, discontinuous-mesh) node ids, not the order they are listed in
        assert max(node_ids) - min(node_ids) == len(node_ids) - 1, f"element {eid}: node ids not consecutive"
        rank = np.argsort(np.argsort(node_ids))
        p["u"].append(np.asarray(u[k], dtype=float).reshape(-1, 3)[rank])
        p["stress"].append(stress[k])

    tet, tri = parts[TET], parts[TRI]
    return dict(
        points=in_xyz,
        regions=regions,
        tets=np.array(tet["nodes"], dtype=np.int64).reshape(-1, 4),
        tet_region=np.array(tet["region"], dtype=np.int32),
        tris=np.array(tri["nodes"], dtype=np.int64).reshape(-1, 3),
        tri_fracture=np.array([frac_of_region[r] for r in tri["region"]], dtype=np.int32),
        u_tets=np.array(tet["u"]).reshape(-1, 4, 3),
        u_tris=np.array(tri["u"]).reshape(-1, 3, 3),
        stress_tets=np.array(tet["stress"]).reshape(-1, 9),
        stress_tris=np.array(tri["stress"]).reshape(-1, 9),
    )


MESH_KEYS = ("points", "tets", "tet_region", "tris", "tri_fracture")
FIELD_KEYS = ("u_tets", "u_tris", "stress_tets", "stress_tris")


def write_load(h5_path, name: str, sol: dict, attrs: dict) -> None:
    # Add one load case; the first one also writes /mesh, the others must match it
    with h5py.File(h5_path, "a") as f:
        if "mesh" not in f:
            g = f.create_group("mesh")
            for k in MESH_KEYS:
                g.create_dataset(k, data=sol[k], compression="gzip")
            g.attrs["regions"] = json.dumps(sol["regions"])
        else:
            for k in MESH_KEYS:
                assert np.array_equal(f["mesh"][k][()], sol[k]), f"load {name}: mesh '{k}' differs"
        loads = f.require_group("loads")
        if name in loads:
            del loads[name]
        g = loads.create_group(name)
        for k in FIELD_KEYS:
            g.create_dataset(k, data=sol[k], compression="gzip")
        for k, v in attrs.items():
            g.attrs[k] = v
