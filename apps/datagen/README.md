# datagen – training data for the fractured-cube GNN

One **sample** = one cube with an explicit DFN, solved by Flow123d on the conforming mesh for
every load case in `loads.yaml` (6× KUBC + 6× SUBC).

## Run

```bash
export LD_LIBRARY_PATH=/home/sarka/doktorat/repo/syslibs/root/usr/lib/x86_64-linux-gnu
PY=/home/sarka/doktorat/repo/endorse/venv/bin/python

# a campaign: plan (sample specs, nothing computed) -> run -> status
$PY datagen.py plan   campaigns/pilot.yaml      # -> data/specs/<key>.yaml, data/campaigns/pilot.csv
$PY datagen.py run    pilot --jobs 16           # computes what is not ok yet; safe to re-run
$PY datagen.py status pilot

# single samples
$PY datagen.py hash    specs_manual/one_fracture.yaml          # sample key
$PY datagen.py run-one specs_manual/one_fracture.yaml          # all 12 loads
$PY datagen.py run-one <spec> --loads kubc_E11,subc_S11 --data /home/sarka/doktorat/data/_test --allow-dirty
$PY datagen.py vtu     /home/sarka/doktorat/data/samples/<key> # truth.vtu for ParaView
```
Runs refuse uncommitted code (the git commit is recorded with every sample); `--allow-dirty`
is for tests only. Re-running a sample skips what is already `ok` in its `status.json`.
The data root must be under `/home/sarka/doktorat` (the only dir the Flow123d Docker sees).
`run` keeps one Flow123d container for the whole campaign: starting a container per Flow123d call
costs ~5 s and the Docker daemon starts containers one at a time, which made 16 parallel jobs
~9x slower per sample. Failed samples (mesh or solver) are recorded in `status.json` and listed
by `status`; `run` retries them.

## Files

| file | job |
|---|---|
| `spec.py` | sample spec: normalize, hash (= sample key), load catalog |
| `sample.py` | `run_sample`: spec → conforming mesh → Flow123d per load → `truth.h5` |
| `truth.py` | Flow123d output `.msh` → arrays in `truth.h5` |
| `campaign.py` | campaign → sampled specs (DFN sampler, seeds), campaign index |
| `datagen.py` | command line: plan / run / status / run-one / hash / vtu |
| `campaigns/` | campaigns (what to compute), written by hand |
| `loads.yaml` | the 12 load cases (never change an entry, add a new name) |
| `machine.yaml` | Flow123d executable per host |
| `flow123d.sh` | Flow123d in Docker (image pinned here); `datagen.py run` starts one container and every Flow123d call is a `docker exec` into it |
| `specs_manual/` | hand-written specs (validation) |

Mesh and Flow123d input are reused from `apps/upscale_m/src` (`micro_mesh`, `bc`).

## Spec (`spec_version: 1`)

```yaml
geometry:  {L: 10.0, support_fraction_d: 0.1}       # cube edge [m]; SUBC support tetra size / L
fractures: [{center: [x, y, z], normal: [nx, ny, nz], r: 3.0}]   # discs, r = radius [m]
material:  {rock: {E, nu}, fracture: {E, nu, aperture_per_r}}    # cross_section = aperture_per_r * r
mesh:      {step, size_min_fraction, min_circle_points, min_curve_points, tolerance,
            tolerance_boolean, tolerance_initial_delaunay, heal_gamma_tol}
origin:    {...}                                     # informative only, not hashed
```
Key = first 12 hex chars of sha256 over the normalized `spec_version, geometry, fractures,
material, mesh`. Run key = `<key>/<load name>`.

## Campaign (`campaigns/<name>.yaml`)
`name, master_seed, n_samples`, the DFN sampler `fractures: {n: [min, max], r: [min, max]}`
(uniform count and radius, centers uniform in the cube, normals uniform on the sphere) and
`geometry, material, mesh` copied into every spec. Sample i uses the generator
`SeedSequence(master_seed, spawn_key=(i,))`: raising `n_samples` keeps the existing samples.

## Data root layout (`/home/sarka/doktorat/data`)
```
specs/<key>.yaml            every planned sample (immutable)
campaigns/<name>.csv|.yaml  campaign index (index, hash, n_fractures) + the campaign as planned
samples/<key>/              results, see below; run.log = output of the run
```

## Output: `<data>/samples/<key>/`

```
spec.yaml  status.json  mesh/  flow/<load>/output/{flow123.0.log, mechanics_fields.msh.gz}  truth.h5
```
`truth.h5` (see `truth.py`): `/mesh/{points, tets, tet_region, tris, tri_fracture}` and per load
`/loads/<name>/{u_tets (T,4,3), u_tris (R,3,3), stress_tets (T,9), stress_tris (R,9),
cross_section_tris (R)}`. Strain is not a Flow123d output: it is the symmetric gradient of the
P1 displacement `u_tets`.
Displacement is stored per element node, so the jump across a fracture is kept; stress is
row-major 3×3 per element. `tet_region` includes the SUBC support tetrahedra – use
`region == regions['box']` for the cube.

## Conventions
- Voigt order [11, 22, 33, 23, 13, 12]; a shear load sets both tensor entries
  (KUBC `kubc_E23`: ε23 = ε32 = 0.01, i.e. engineering γ23 = 0.02).
- Units: m, Pa.
