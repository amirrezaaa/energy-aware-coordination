import csv
import json
import random
from multiprocessing import Pool
from pathlib import Path

from coordination.scenarios import evaluation_cases

RESULTS = Path(__file__).resolve().parent.parent / "output"


def add_arguments(parser, sizes=(10, 15, 20, 25, 30, 35, 40)):
    parser.add_argument("-N", type=int, nargs="+", default=list(sizes), help="fleet sizes")
    parser.add_argument("--cases", type=int, nargs="+", default=list(range(1, 11)), help="case numbers, 1-10")
    parser.add_argument("--workers", type=int, default=1, help="use 1 if the runtimes matter")


def selected_cases(args):
    return [(n, case) for n, case, _, _ in evaluation_cases() if n in args.N and case in args.cases]


def run(function, jobs, path, workers=1):
    """Run function(job) -> list of dicts for all jobs and write the rows to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    with open(path, "w", newline="") as file, Pool(workers) as pool:
        for k, rows in enumerate(pool.imap(function, jobs), 1):
            for row in rows:
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow({key: json.dumps(v) if isinstance(v, list) else v for key, v in row.items()})
            file.flush()
            print(f"{k}/{len(jobs)}  {jobs[k - 1]}", flush=True)
    print("written to", path)


def random_order(n, seed):
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return order
