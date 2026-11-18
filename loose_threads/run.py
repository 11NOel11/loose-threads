"""Run a list of units in parallel, spread over the GPUs the job was given.

    python -m loose_threads.run units.txt --out runs/main --workers 32 --gpus 4 [--data-dir data]

Each line of units.txt is one train.py argument list. Worker w runs its units on cuda:(w % gpus), one unit at a
time; finished units are skipped by train.py, so the same command resumes after an interruption. With --gpus 0
everything runs on the CPU. A unit that fails is reported at the end and does not stop the others.
"""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("units")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--threads", type=int, default=2, help="CPU threads per unit")
    p.add_argument("--data-dir", default=None)
    a = p.parse_args(argv)
    with open(a.units) as f:
        units = [line.split() for line in f if line.strip()]
    queues = [units[w :: a.workers] for w in range(a.workers)]

    def work(w):
        device = f"cuda:{w % a.gpus}" if a.gpus else "cpu"
        failed = []
        for args in queues[w]:
            cmd = [sys.executable, "-m", "loose_threads.train", *args, "--out", a.out]
            cmd += ["--device", device, "--threads", str(a.threads)]
            cmd += ["--data-dir", a.data_dir] if a.data_dir else []
            if subprocess.run(cmd, check=False).returncode:
                failed.append(" ".join(args))
        return failed

    with ThreadPoolExecutor(a.workers) as pool:
        failed = [u for f in pool.map(work, range(a.workers)) for u in f]
    print(f"{len(units) - len(failed)} of {len(units)} units finished", flush=True)
    for u in failed:
        print("FAILED:", u)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
