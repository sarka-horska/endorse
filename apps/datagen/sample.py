"""
One sample: spec -> conforming mesh -> Flow123d for each load case -> truth.h5

<data_root>/samples/<hash>/
  spec.yaml          the normalized spec (its hash is the directory name)
  status.json        state of the mesh and of every load case, timings, provenance, errors
  mesh/              conforming mesh (MSH 2.2) + cross_section field
  flow/<load>/       Flow123d input yaml, stdout/stderr, output/flow123.0.log,
                     output/mechanics_fields.msh.gz (the raw solution, kept as archive)
  truth.h5           the solution in arrays, see truth.py

Restartable: finished steps (status 'ok') are skipped.
"""
import os
os.environ.setdefault("ENDORSE_DISABLE_MEMOIZE", "1")  # status.json decides what is skipped

import gzip
import json
import shutil
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

from bgem.stochastic import EllipseShape, FractureSet
from endorse.common import dotdict, workdir
from endorse.common.config import resolve_machine_configuration

import spec as specs
import truth

sys.path.insert(0, str(Path(__file__).parents[1] / "upscale_m" / "src"))
from micro_mesh import make_micro_mesh  # noqa: E402
from bc import micro_problem  # noqa: E402

APP_DIR = Path(__file__).parent
REPO_DIR = APP_DIR.parents[1]
FRACTURE_PREFIX = "fam_"


def fracture_set(spec: dict) -> FractureSet:
    # bgem scales a disc of unit area: bgem radius = geometric radius / R, R = 1/sqrt(pi)
    frs = spec["fractures"]
    n = len(frs)
    r_bgem = np.array([fr["r"] for fr in frs]) / EllipseShape().R
    return FractureSet(
        EllipseShape.id,
        radius=np.stack([r_bgem, r_bgem], axis=1).reshape(n, 2),
        center=np.array([fr["center"] for fr in frs]).reshape(n, 3),
        normal=np.array([fr["normal"] for fr in frs]).reshape(n, 3),
        shape_axis=np.tile([1.0, 0.0], (n, 1)),
        family=np.zeros(n, dtype=np.int32))


def upscale_cfg(spec: dict) -> dotdict:
    # The upscale_m config its mesh and Flow123d functions expect, built from the spec
    g, m, mesh = spec["geometry"], spec["material"], spec["mesh"]
    with open(APP_DIR / "machine.yaml") as f:
        machine = yaml.safe_load(f)
    cfg = dotdict.create(dict(
        machine_config=machine,
        geometry=dict(
            L_inner=g["L"], L_ext_factor=1.0, support_fraction_d=g["support_fraction_d"],
            boundary_regions=[f".side_{a}{s}" for a in "xyz" for s in "01"],
            bulk_region="box", fracture_region_prefix=FRACTURE_PREFIX,
            support_region="support_tetras_volume"),
        mesh=dict(
            mesh_name="mesh", conforming=True, fracture_mesh_step=mesh["step"],
            mesh_size_min_fraction=mesh["size_min_fraction"],
            min_circle_points=mesh["min_circle_points"], min_curve_points=mesh["min_curve_points"],
            tolerance=mesh["tolerance"], tolerance_boolean=mesh["tolerance_boolean"],
            tolerance_initial_delaunay=mesh["tolerance_initial_delaunay"],
            heal_gamma_tol=mesh["heal_gamma_tol"]),
        materials=dict(
            young_modulus_rock=m["rock"]["E"], poisson_ratio_rock=m["rock"]["nu"],
            young_modulus_fracture=m["fracture"]["E"], poisson_ratio_fracture=m["fracture"]["nu"],
            aperture_per_r=m["fracture"]["aperture_per_r"]),
        loads=dict(
            input_template_kubc="mechanics_kubc_tmpl.yaml",
            input_template_subc="mechanics_subc_tmpl.yaml",
            output_fields_file="output/mechanics_fields.msh"),
    ))
    return resolve_machine_configuration(cfg, None)


def provenance(allow_dirty: bool) -> dict:
    def git(*args):
        return subprocess.run(["git", "-C", str(REPO_DIR), *args], capture_output=True,
                              text=True, check=True).stdout.strip()
    dirty = git("status", "--porcelain", "--untracked-files=no") != ""
    if dirty and not allow_dirty:
        raise RuntimeError("uncommitted changes in the endorse repo; commit them "
                           "(or pass --allow-dirty for a test run)")
    import bgem, gmsh
    return dict(git_commit=git("rev-parse", "HEAD"), git_dirty=dirty, host=socket.gethostname(),
                bgem=bgem.__version__ if hasattr(bgem, "__version__") else "?",
                gmsh=gmsh.__version__, python=sys.version.split()[0])


def flow_version(log_path) -> str:
    with open(log_path) as f:
        for line in f:
            if "This is Flow123d" in line:
                return line.split("This is ", 1)[1].strip()
    return "?"


class Status:
    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else dict(mesh={}, loads={})

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        os.replace(tmp, self.path)


def _cleanup_case(case_dir: Path):
    # drop copies of the mesh and Flow123d byproducts, compress the raw solution
    for pattern in ("*.msh", "*_tmpl.yaml", "output/profiler_info*", "output/water_balance*",
                    "output/flow_fields*"):
        for p in case_dir.glob(pattern):
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    out = case_dir / "output" / "mechanics_fields.msh"
    with open(out, "rb") as fi, gzip.open(str(out) + ".gz", "wb", compresslevel=6) as fo:
        shutil.copyfileobj(fi, fo)
    out.unlink()


def run_sample(spec_path, data_root, load_names=None, allow_dirty=False) -> Path:
    spec = specs.load_spec(spec_path)
    key = specs.spec_hash(spec)
    catalog = specs.load_catalog()
    load_names = list(catalog) if load_names is None else list(load_names)
    unknown = set(load_names) - set(catalog)
    assert not unknown, f"loads not in loads.yaml: {sorted(unknown)}"

    sample_dir = (Path(data_root) / "samples" / key).absolute()
    sample_dir.mkdir(parents=True, exist_ok=True)
    spec_file = sample_dir / "spec.yaml"
    if not spec_file.exists():
        specs.save_spec(spec, spec_file)
    status = Status(sample_dir / "status.json")
    status.data.update(spec_hash=key, provenance=provenance(allow_dirty))
    status.save()
    print(f"[datagen] sample {key}: {len(spec['fractures'])} fracture(s) -> {sample_dir}")

    cfg = upscale_cfg(spec)
    with workdir(sample_dir):
        t = time.time()
        Path("mesh").mkdir(exist_ok=True)
        try:
            # one mesh for both BC types: the SUBC support tetrahedra sit outside KUBC's regions
            micro = make_micro_mesh(cfg.geometry, cfg.mesh, None, cfg.materials.aperture_per_r,
                                    work_dir="mesh", subc_support=True,
                                    fracture_set=fracture_set(spec))
        except Exception:
            status.data["mesh"] = dict(state="failed", error=traceback.format_exc())
            status.data["state"] = "failed"
            status.save()
            print(f"[datagen] sample {key}: mesh FAILED")
            return sample_dir
        if status.data["mesh"].get("state") != "ok":
            status.data["mesh"] = dict(state="ok", seconds=round(time.time() - t, 1))
            status.save()

        for name in load_names:
            if status.data["loads"].get(name, {}).get("state") == "ok":
                continue
            load = catalog[name]
            print(f"[datagen] {key}/{name}", flush=True)
            t = time.time()
            try:
                case_dir = sample_dir / "flow" / name
                if case_dir.exists():
                    shutil.rmtree(case_dir)
                tensor = specs.load_tensor(load)
                out_msh = micro_problem(cfg, f"flow/{name}", tensor, micro, load["bc"])
                sol = truth.read_flow_output(out_msh, micro.mesh_file.path, FRACTURE_PREFIX)
                attrs = dict(bc=load["bc"], voigt=int(load["voigt"]), value=load["value"],
                             load_tensor=tensor, seconds=round(time.time() - t, 1),
                             flow123d_version=flow_version(case_dir / "output" / "flow123.0.log"))
                truth.write_load(sample_dir / "truth.h5", name, sol, attrs)
                _cleanup_case(case_dir)
                status.data["loads"][name] = dict(state="ok", seconds=attrs["seconds"])
            except Exception:
                status.data["loads"][name] = dict(state="failed", error=traceback.format_exc())
                print(f"[datagen] {key}/{name} FAILED", flush=True)
            status.save()

    done = all(status.data["loads"].get(n, {}).get("state") == "ok" for n in load_names)
    status.data["state"] = "ok" if done else "failed"
    status.save()
    print(f"[datagen] sample {key}: {status.data['state']}")
    return sample_dir
