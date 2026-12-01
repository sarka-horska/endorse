"""
Campaign: what to compute, written by hand (campaigns/<name>.yaml).

`plan` samples n_samples specs from it and writes them to <data>/specs/<hash>.yaml, plus the
campaign index <data>/campaigns/<name>.csv (one row per sample). Sample i gets its own random
generator from (master_seed, i), so it does not depend on n_samples: enlarging a campaign keeps
the existing samples and only adds new ones.

DFN sampler (fractures section of the campaign):
  n: [min, max]   number of fractures, uniform integer
  r: [min, max]   disc radius [m], uniform
  centers uniform in the cube, normals uniform on the sphere
"""
import csv
from pathlib import Path

import numpy as np
import yaml

import spec as specs


def load_campaign(path) -> dict:
    with open(path) as f:
        c = yaml.safe_load(f)
    for key in ("name", "master_seed", "n_samples", "geometry", "fractures", "material", "mesh"):
        assert key in c, f"campaign {path}: missing '{key}'"
    return c


def sample_fractures(rng: np.random.Generator, cfg: dict, L: float) -> list:
    n = int(rng.integers(int(cfg["n"][0]), int(cfg["n"][1]) + 1))
    fractures = []
    for _ in range(n):
        center = rng.uniform(-L / 2, L / 2, size=3)
        normal = rng.normal(size=3)
        normal /= np.linalg.norm(normal)
        r = rng.uniform(float(cfg["r"][0]), float(cfg["r"][1]))
        fractures.append(dict(center=center.tolist(), normal=normal.tolist(), r=float(r)))
    return fractures


def sample_spec(c: dict, i: int) -> dict:
    rng = np.random.default_rng(np.random.SeedSequence(int(c["master_seed"]), spawn_key=(i,)))
    raw = dict(
        spec_version=specs.SPEC_VERSION,
        geometry=c["geometry"],
        fractures=sample_fractures(rng, c["fractures"], float(c["geometry"]["L"])),
        material=c["material"],
        mesh=c["mesh"],
        origin=dict(campaign=c["name"], master_seed=int(c["master_seed"]), index=i),
    )
    return specs.normalize(raw)


INDEX_FIELDS = ("index", "hash", "n_fractures")


def plan(campaign_path, data_root) -> Path:
    c = load_campaign(campaign_path)
    data_root = Path(data_root)
    (data_root / "specs").mkdir(parents=True, exist_ok=True)
    (data_root / "campaigns").mkdir(parents=True, exist_ok=True)

    rows, n_new = [], 0
    for i in range(int(c["n_samples"])):
        spec = sample_spec(c, i)
        key = specs.spec_hash(spec)
        path = data_root / "specs" / f"{key}.yaml"
        if not path.exists():
            specs.save_spec(spec, path)
            n_new += 1
        assert specs.spec_hash(specs.load_spec(path)) == key, f"{path}: hash changes on reload"
        rows.append(dict(index=i, hash=key, n_fractures=len(spec["fractures"])))

    index_path = data_root / "campaigns" / f"{c['name']}.csv"
    with open(index_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(data_root / "campaigns" / f"{c['name']}.yaml", "w") as f:
        yaml.safe_dump(c, f, sort_keys=False)  # the campaign as planned, next to its index
    print(f"[datagen plan] {c['name']}: {len(rows)} samples, {n_new} new specs -> {index_path}")
    return index_path


def campaign_hashes(index_path) -> list:
    with open(index_path) as f:
        return [row["hash"] for row in csv.DictReader(f)]
