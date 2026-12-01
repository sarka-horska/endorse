"""
Sample spec: one YAML file fully describing one sample (geometry, explicit DFN, material, mesh).

The spec is normalized (explicit types, unit normals) and hashed; the hash is the sample key.
Only the physics goes into the hash: `origin` (where the spec came from) and the loads do not.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

SPEC_VERSION = 1
HASHED_KEYS = ("spec_version", "geometry", "fractures", "material", "mesh")
MESH_INT_KEYS = ("min_circle_points", "min_curve_points")
MESH_FLOAT_KEYS = ("step", "size_min_fraction", "tolerance", "tolerance_boolean",
                   "tolerance_initial_delaunay", "heal_gamma_tol")


def _floats(values, n):
    out = [float(v) for v in values]
    assert len(out) == n, f"expected {n} numbers, got {values}"
    return out


def normalize(spec: dict) -> dict:
    # Explicit types for every value: YAML 1.1 reads '1e9' as a string, and the hash must not
    # depend on how a number was written. Unknown or missing keys are errors.
    assert int(spec["spec_version"]) == SPEC_VERSION, f"unsupported spec_version {spec['spec_version']}"
    g, m, mesh = spec["geometry"], spec["material"], spec["mesh"]
    assert set(mesh) == set(MESH_INT_KEYS + MESH_FLOAT_KEYS), \
        f"mesh keys must be exactly {sorted(MESH_INT_KEYS + MESH_FLOAT_KEYS)}"

    fractures = []
    for fr in spec.get("fractures") or []:
        assert set(fr) == {"center", "normal", "r"}, f"fracture keys must be center, normal, r: {fr}"
        normal = np.array(_floats(fr["normal"], 3))
        norm = np.linalg.norm(normal)
        # only rescale when not unit already: re-dividing a unit vector by its norm may change
        # the last bit, and so the hash of a spec loaded back from its file
        if abs(norm - 1.0) > 1e-9:
            normal /= norm
        fractures.append(dict(center=_floats(fr["center"], 3), normal=normal.tolist(), r=float(fr["r"])))

    return dict(
        spec_version=SPEC_VERSION,
        geometry=dict(L=float(g["L"]), support_fraction_d=float(g["support_fraction_d"])),
        fractures=fractures,
        material=dict(
            rock=dict(E=float(m["rock"]["E"]), nu=float(m["rock"]["nu"])),
            fracture=dict(E=float(m["fracture"]["E"]), nu=float(m["fracture"]["nu"]),
                          aperture_per_r=float(m["fracture"]["aperture_per_r"]))),
        mesh={**{k: int(mesh[k]) for k in MESH_INT_KEYS},
              **{k: float(mesh[k]) for k in MESH_FLOAT_KEYS}},
        origin=dict(spec.get("origin") or {}),
    )


def spec_hash(spec: dict) -> str:
    # sha256 of the canonical JSON of the hashed part of a normalized spec
    canonical = json.dumps({k: spec[k] for k in HASHED_KEYS}, sort_keys=True,
                           separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def load_spec(path) -> dict:
    with open(path) as f:
        return normalize(yaml.safe_load(f))


def save_spec(spec: dict, path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(spec, f, sort_keys=False, default_flow_style=None)


def load_catalog(path=Path(__file__).parent / "loads.yaml") -> dict:
    # name -> dict(bc, voigt, value); see loads.yaml
    with open(path) as f:
        catalog = yaml.safe_load(f)
    for name, load in catalog.items():
        assert load["bc"] in ("kubc", "subc") and 0 <= int(load["voigt"]) < 6, f"bad load {name}"
        load["value"] = float(load["value"])
    return catalog


VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def load_tensor(load: dict) -> np.ndarray:
    # symmetric 3x3 tensor with the single component given by the Voigt index
    i, j = VOIGT[int(load["voigt"])]
    tn = np.zeros((3, 3))
    tn[i, j] = tn[j, i] = load["value"]
    return tn
