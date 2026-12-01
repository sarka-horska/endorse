"""
Training data generator - command line.

  python datagen.py plan    campaigns/pilot.yaml     sample specs -> <data>/specs, <data>/campaigns/pilot.csv
  python datagen.py run     pilot --jobs 16          compute every sample of the campaign not yet ok
  python datagen.py status  pilot                    ok / failed / not run, with the errors

  python datagen.py view    pilot --step 1.0 --jobs 16   non-conforming view of every ok sample
  python datagen.py run-one <spec.yaml> [--loads kubc_E11,subc_S11]   one sample
  python datagen.py view-one <sample dir> --step 1.0                  one view
  python datagen.py hash    <spec.yaml>              sample key of a spec
  python datagen.py vtu     <sample dir>             <sample dir>/truth.vtu for ParaView
  python datagen.py vtu     <sample dir> --view nc_h0.5   views/nc_h0.5/view.vtu (non-conforming mesh)

Common options: --data DIR (default /home/sarka/doktorat/data), --allow-dirty (tests only).
"""
import argparse
import contextlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import spec as specs  # noqa: E402

DEFAULT_DATA = "/home/sarka/doktorat/data"
FLOW_SH = Path(__file__).parent / "flow123d.sh"


@contextlib.contextmanager
def flow_container():
    # One Flow123d container for the whole run; every Flow123d call is a `docker exec` into it
    # (starting a container per call costs ~5 s and container starts do not run in parallel)
    name = f"datagen_flow_{os.getpid()}"
    subprocess.run([str(FLOW_SH), "--start-container", name], check=True, stdout=subprocess.DEVNULL)
    os.environ["FLOW123D_CONTAINER"] = name
    try:
        yield
    finally:
        os.environ.pop("FLOW123D_CONTAINER", None)
        subprocess.run([str(FLOW_SH), "--stop-container", name], stdout=subprocess.DEVNULL)


def sample_state(data_root: Path, key: str) -> dict:
    path = data_root / "samples" / key / "status.json"
    return json.loads(path.read_text()) if path.exists() else {}


def run_campaign(name: str, data_root: Path, jobs: int, allow_dirty: bool):
    # every sample in its own process (gmsh keeps global state), log in samples/<key>/run.log
    import campaign
    keys = campaign.campaign_hashes(data_root / "campaigns" / f"{name}.csv")
    todo = [k for k in keys if sample_state(data_root, k).get("state") != "ok"]
    print(f"[datagen run] {name}: {len(keys)} samples, {len(todo)} to compute, {jobs} jobs", flush=True)

    def one(key):
        sample_dir = data_root / "samples" / key
        sample_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, __file__, "run-one", str(data_root / "specs" / f"{key}.yaml"),
               "--data", str(data_root)] + (["--allow-dirty"] if allow_dirty else [])
        with open(sample_dir / "run.log", "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        state = sample_state(data_root, key).get("state", "failed")
        print(f"[datagen run] {key}: {state}" + (f" (exit {rc})" if rc else ""), flush=True)

    with flow_container(), ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(one, todo))
    print_status(name, data_root)


def view_campaign(name: str, data_root: Path, step: float, jobs: int):
    import campaign
    keys = [k for k in campaign.campaign_hashes(data_root / "campaigns" / f"{name}.csv")
            if sample_state(data_root, k).get("state") == "ok"]
    print(f"[datagen view] {name}: {len(keys)} ok samples, step {step:g}", flush=True)

    def one(key):
        sample_dir = data_root / "samples" / key
        cmd = [sys.executable, __file__, "view-one", str(sample_dir), "--step", str(step)]
        with open(sample_dir / "view.log", "a") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"[datagen view] {key}: {'ok' if rc == 0 else f'FAILED, see {sample_dir}/view.log'}",
              flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(one, keys))


def print_status(name: str, data_root: Path):
    import campaign
    keys = campaign.campaign_hashes(data_root / "campaigns" / f"{name}.csv")
    groups = {"ok": [], "failed": [], "not run": []}
    seconds = []
    for k in keys:
        st = sample_state(data_root, k)
        state = st.get("state", "not run")
        groups.setdefault(state, []).append(k)
        if state == "ok":
            seconds.append(st["mesh"]["seconds"] + sum(v["seconds"] for v in st["loads"].values()))
    print(f"[datagen status] {name}: " + ", ".join(f"{s} {len(v)}" for s, v in groups.items()))
    if seconds:
        print(f"  time per ok sample: mean {sum(seconds) / len(seconds):.0f} s, max {max(seconds):.0f} s")
    for k in groups["failed"]:
        st = sample_state(data_root, k)
        steps = {"mesh": st.get("mesh", {}), **st.get("loads", {})}
        bad = {n: v["error"].strip().splitlines()[-1] for n, v in steps.items()
               if v.get("state") == "failed"}
        print(f"  failed {k}: {bad or 'see samples/' + k + '/run.log'}")


def main(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", default=DEFAULT_DATA, help="data root (default %(default)s)")
    common.add_argument("--allow-dirty", action="store_true", help="allow uncommitted code (tests only)")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def cmd(name, help, *positional):
        p = sub.add_parser(name, help=help, parents=[common])
        for arg in positional:
            p.add_argument(arg)
        return p

    cmd("plan", "sample the specs of a campaign", "campaign_yaml")
    cmd("run", "compute all samples of a planned campaign", "name").add_argument(
        "--jobs", type=int, default=4)
    cmd("status", "state of a planned campaign", "name")
    cmd("run-one", "compute one sample from its spec", "spec").add_argument(
        "--loads", default=None, help="comma separated load names (default: all)")
    cmd("view", "non-conforming view of every ok sample of a campaign", "name")
    sub.choices["view"].add_argument("--step", type=float, required=True)
    sub.choices["view"].add_argument("--jobs", type=int, default=4)
    cmd("view-one", "non-conforming view of one sample", "sample_dir").add_argument(
        "--step", type=float, required=True)
    cmd("hash", "print the sample key of a spec", "spec")
    cmd("vtu", "export truth.h5 (or a view) of a sample to .vtu", "sample_dir").add_argument(
        "--view", default=None, help="view name, e.g. nc_h0.5: export its view.h5 instead")

    args = ap.parse_args(argv)
    data_root = Path(args.data)

    if args.cmd == "plan":
        import campaign
        campaign.plan(args.campaign_yaml, data_root)
    elif args.cmd == "run":
        run_campaign(args.name, data_root, args.jobs, args.allow_dirty)
    elif args.cmd == "status":
        print_status(args.name, data_root)
    elif args.cmd == "run-one":
        from sample import run_sample
        loads = args.loads.split(",") if args.loads else None
        run_sample(args.spec, data_root, loads, args.allow_dirty)
    elif args.cmd == "view":
        view_campaign(args.name, data_root, args.step, args.jobs)
    elif args.cmd == "view-one":
        import sample  # noqa: F401  (puts upscale_m on the path)
        import views
        print(views.make_view(args.sample_dir, dict(step=args.step)))
    elif args.cmd == "hash":
        print(specs.spec_hash(specs.load_spec(args.spec)))
    elif args.cmd == "vtu":
        if args.view:
            import sample  # noqa: F401  (puts upscale_m on the path)
            import views
            out = Path(args.sample_dir) / "views" / args.view / "view.vtu"
            views.to_vtu(out.with_name("view.h5"), out)
        else:
            import truth
            out = Path(args.sample_dir) / "truth.vtu"
            truth.to_vtu(Path(args.sample_dir) / "truth.h5", out)
        print(f"written {out} - open it in ParaView (copy it to a computer with ParaView first)")


if __name__ == "__main__":
    main()
