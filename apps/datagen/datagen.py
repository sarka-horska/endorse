"""
Training data generator - command line.

  python datagen.py run-one <spec.yaml> [--data DIR] [--loads kubc_E11,subc_S11] [--allow-dirty]
  python datagen.py hash <spec.yaml>
  python datagen.py vtu <sample dir>          -> <sample dir>/truth.vtu for ParaView
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import spec as specs  # noqa: E402

DEFAULT_DATA = "/home/sarka/doktorat/data"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run-one", help="compute one sample from its spec")
    p.add_argument("spec")
    p.add_argument("--data", default=DEFAULT_DATA, help="data root (default %(default)s)")
    p.add_argument("--loads", default=None, help="comma separated load names (default: all)")
    p.add_argument("--allow-dirty", action="store_true", help="allow uncommitted code (tests only)")

    p = sub.add_parser("hash", help="print the sample key of a spec")
    p.add_argument("spec")

    p = sub.add_parser("vtu", help="export truth.h5 of a sample to truth.vtu (ParaView)")
    p.add_argument("sample_dir")

    args = ap.parse_args(argv)
    if args.cmd == "hash":
        print(specs.spec_hash(specs.load_spec(args.spec)))
    elif args.cmd == "vtu":
        import truth
        out = Path(args.sample_dir) / "truth.vtu"
        truth.to_vtu(Path(args.sample_dir) / "truth.h5", out)
        print(out)
    elif args.cmd == "run-one":
        from sample import run_sample
        loads = args.loads.split(",") if args.loads else None
        run_sample(args.spec, args.data, loads, args.allow_dirty)


if __name__ == "__main__":
    main()
