"""Dependency-free, deterministic analysis of paired measured training outcomes."""
import argparse
import base64
import gzip
import time
import uuid
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import random
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parent

def percentile(values, q):
    values = sorted(values)
    pos = q * (len(values) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)

def paired_statistics(deltas, margin, repetitions=20000, bootstrap_seed=42):
    if len(deltas) < 2 or not all(math.isfinite(x) for x in deltas):
        raise ValueError("At least two finite paired outcomes required.")
    rng = random.Random(bootstrap_seed)
    n = len(deltas)
    samples = [mean(rng.choices(deltas, k=n)) for _ in range(repetitions)]
    lower, upper = percentile(samples, 0.025), percentile(samples, 0.975)
    observed = abs(mean(deltas))
    # For n=10, exhaustive 2^n sign flips are small. This assumes symmetric paired errors.
    if n > 20:
        raise ValueError("Exact sign-flip test limited to twenty pairs.")
    p = sum(abs(mean(x*s for x, s in zip(deltas, signs))) >= observed-1e-12
            for signs in itertools.product((-1, 1), repeat=n)) / (2**n)
    verdict = ("supported" if lower > margin else
               "rejected_at_margin" if upper <= margin else
               "inconclusive")
    return dict(n=n, mean=mean(deltas), median=median(deltas), std=stdev(deltas),
                ci95=[lower, upper], practical_margin=margin, sign_flip_p=p, verdict=verdict,
                bootstrap_resamples=repetitions, bootstrap_seed=bootstrap_seed)

def paired_stage(runs, stage, baseline, candidate):
    indexed = {}
    for run in runs:
        if run["stage"] != stage:
            continue
        key = (run["seed"], run["algorithm"])
        if key in indexed:
            raise ValueError(f"duplicate training observation: {key}")
        indexed[key] = run["metric"]
    b = {seed for seed, algorithm in indexed if algorithm == baseline}
    c = {seed for seed, algorithm in indexed if algorithm == candidate}
    if not b or b != c:
        raise ValueError("Algorithms must share all training seeds in each phase.")
    return [{"seed":seed, "baseline":indexed[(seed,baseline)], "candidate":indexed[(seed,candidate)],
             "delta":indexed[(seed,candidate)] - indexed[(seed,baseline)]} for seed in sorted(b)]

def analyze(runs, baseline, candidate, margin):
    discovery = paired_stage(runs, "discovery", baseline, candidate)
    confirm = paired_stage(runs, "confirmation", baseline, candidate)
    if {p["seed"] for p in discovery} & {p["seed"] for p in confirm}:
        raise ValueError("Discovery and confirmation seed leakage")
    lucky = max(discovery, key=lambda p:p["delta"])
    stats = paired_statistics([p["delta"] for p in confirm], margin)
    return {
        "baseline":baseline, "candidate":candidate, "discovery":discovery,
        "confirmation":confirm, "naive_max_discovery_delta":lucky["delta"],
        "naive_selected_seed":lucky["seed"], "mean_discovery_delta":mean(p["delta"] for p in discovery),
        "apparent_optimism_gap":lucky["delta"] - stats["mean"],
        "confirmation_stats":stats,
        "naive_seed_claim": "passes_margin" if lucky["delta"] > margin else "below_margin",
        "note":"Maximum discovery delta is a deliberately naive selected-run statistic, not a valid estimate. Confirmation uses untouched independent training seeds. The optimism gap can also reflect genuine sample variation (and different split for digits)."
    }

def build_report(raw):
    protocol = raw["protocol"]
    return {
        "schema":"tensorgrade.experiment.verifier.1",
        "protocol":protocol, "protocol_sha256":raw["protocol_sha256"],
        "provenance":raw["provenance"], "completed_at":raw["completed_at"],
        "experiments":{
            "rl": analyze(raw["rl_runs"], "REINFORCE", "PPO", protocol["rl"]["practical_margin"]),
            "digits": analyze(raw["digits_runs"], "MLP lr=0.001", "MLP lr=0.003", protocol["digits"]["practical_margin"])
        },
        "raw":raw
    }

def read_raw(path):
    path = Path(path)
    if path.name.endswith(".b64"):
        data = gzip.decompress(base64.b64decode(path.read_bytes()))
    else:
        data = path.read_bytes()
    checksum = path.parent / "experiment_raw.sha256"
    if checksum.exists() and hashlib.sha256(data).hexdigest() != checksum.read_text().split()[0]:
        raise ValueError("Experiment raw artifact checksum mismatch")
    raw = json.loads(data)
    protocol_path = path.parent / "experiment_protocol.json"
    if protocol_path.exists():
        digest = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        if digest != raw["protocol_sha256"]:
            raise ValueError("Frozen protocol checksum mismatch")
    return raw

def load_report(directory=ROOT):
    directory = Path(directory)
    started = time.perf_counter()
    path = directory / "experiment_raw.json"
    if not path.exists():
        path = directory / "experiment_raw.json.gz.b64"
    report = build_report(read_raw(path))
    # Each request recomputes the paired statistics from checksummed measured logs.
    report["verification_run"] = {
        "id": uuid.uuid4().hex, "completed_at": datetime.now(timezone.utc).isoformat(),
        "analysis_ms": (time.perf_counter()-started)*1000,
        "mode": "recomputed statistics from measured training artifacts; no live retraining"
    }
    return report

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=ROOT/("experiment_raw.json" if (ROOT/"experiment_raw.json").exists() else "experiment_raw.json.gz.b64"))
    p.add_argument("--out",type=Path,default=ROOT/"experiment_report.json")
    args=p.parse_args()
    report=build_report(read_raw(args.raw))
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for task,result in report["experiments"].items():
        print(task,result["confirmation_stats"])
