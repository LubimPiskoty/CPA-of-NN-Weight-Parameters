"""Ablation study: change one attack parameter at a time and measure the bit-exact success rate.

    python analysis/ablation.py                    # attack set (weight 1.43), up to 500 traces
    python analysis/ablation.py --heldout          # 100 held-out profiling weights, up to 100 traces
    python analysis/ablation.py --sweeps n_pois    # only some sweeps

Output in results/ablation/ (results/ablation/heldout/ with --heldout):
    <sweep>.txt   success rate against the number of traces: column x, then one column per value
                  (tab-separated, read by paper/fig/ablation_*.tex)
"""
import argparse
import multiprocessing as mp
import os
import time
from dataclasses import replace

import numpy as np

import template_attack as ta

OUT_DIR = os.path.join(ta.ROOT, "results", "ablation")
BASE = ta.AttackConfig()          # the configuration of the article

# every variant changes one parameter of BASE; settings are never combined
VALUES = {"n_pois": [1, 2, 3, 5, 8, 12, 20],      # points of interest
          "k_coarse": [0, 4, 8, 12, 16, 23],      # fraction bits in the class of each stage
          "k_fine": [8, 11, 14, 17, 20, 23]}       # the exact stage always uses all 23 bits
SWEEPS = {name: [(f"{name}_{v}", {name: v}) for v in values] for name, values in VALUES.items()}
SWEEPS["components"] = [("full", {}),                          # one part of the search removed
                        ("no_fine", {"use_fine": False}),
                        ("no_exact", {"use_exact": False}),
                        ("no_pow2", {"exact_exp_range": 0}),
                        ("one_finalist", {"n_finalists": 1})]
# the one combination: the best value of each sweep above (mean success rate over all trace counts, averaged over
# the attack set and the held-out weights), compared with the baseline
SWEEPS["optimized"] = [("baseline", {}), ("optimized", {"n_pois": 12, "k_coarse": 12, "k_fine": 17})]

# --heldout: every 5th profiling batch (100 traces with one known weight) is attacked as the target and only the
# other 400 batches are used for profiling, so the results cover 100 weights instead of one
BATCH, EVERY, ORDERS = 100, 5, 20       # ORDERS: random trace orders per held-out weight

REPEATS = 500                   # random trace subsets per point of the attack-set curves (more = smoother)

DATA, TARGETS = None, None        # set in main(), shared with the forked workers


def heldout_split(data):
    """Profiling data without the held-out batches, and one Dataset per held-out batch."""
    n = len(data.p_inputs) // BATCH
    w = data.p_weights[:n * BATCH].reshape(n, BATCH)
    assert np.all(w == w[:, :1]), "profiling weights do not change in blocks of BATCH traces"
    test = np.arange(n) % EVERY == EVERY - 1
    train = (np.flatnonzero(~test)[:, None] * BATCH + np.arange(BATCH)).ravel()
    prof = replace(data, p_traces=data.p_traces[train], p_inputs=data.p_inputs[train], p_weights=data.p_weights[train])
    targets = [replace(data, a_traces=data.p_traces[b * BATCH:(b + 1) * BATCH],
                       a_inputs=data.p_inputs[b * BATCH:(b + 1) * BATCH], true_w=float(w[b, 0]))
               for b in np.flatnonzero(test)]
    return prof, targets


def every_tenth(name, items):
    """Yield items and print '<name>: i/n' after every tenth of them (progress of one configuration)."""
    items = list(items)
    for i, item in enumerate(items, 1):
        yield item
        if i % max(1, len(items) // 10) == 0:
            print(f"  {name}: {i}/{len(items)}", flush=True)


def run(job):
    """Attack outcomes ('exact', 'pow2', ...) of one configuration: (trace counts, outcomes (attacks, counts))."""
    name, cfg = job
    atk = ta.TemplateAttack(cfg, DATA)
    if TARGETS is None:
        r = ta.success_rate(atk, DATA, ta.default_trace_counts(500), n_repeats=REPEATS, seed=0,
                            progress=lambda it: every_tenth(name + " repeats", it))
        return r["counts"], r["outcomes"]
    counts = ta.default_trace_counts(BATCH)
    return counts, np.concatenate([ta.success_rate(atk, t, counts, n_repeats=ORDERS, seed=i)["outcomes"]
                                   for i, t in every_tenth(name + " weights", enumerate(TARGETS))])


def run_job(item):
    """Pool helper: (config, label) -> (config, result of run)."""
    cfg, label = item
    return cfg, run((label, cfg))


def main():
    global DATA, TARGETS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sweeps", default=",".join(SWEEPS), help=f"comma-separated, from: {', '.join(SWEEPS)}")
    ap.add_argument("--heldout", action="store_true", help="attack 100 held-out profiling weights")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="parallel worker processes")
    args = ap.parse_args()
    names = args.sweeps.split(",")

    DATA = ta.load_dataset()
    if args.heldout:
        DATA, TARGETS = heldout_split(DATA)
    out_dir = os.path.join(OUT_DIR, "heldout") if args.heldout else OUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    jobs = {}                                                       # config -> first label (the baseline runs once)
    for n in names:
        for label, over in SWEEPS[n]:
            jobs.setdefault(BASE.with_(**over), label)
    print(f"{len(jobs)} configurations on {args.jobs} workers", flush=True)
    t0, results = time.time(), {}
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for k, (cfg, res) in enumerate(pool.imap_unordered(run_job, list(jobs.items())), 1):
            results[cfg] = res
            print(f"[{k}/{len(jobs)}] {jobs[cfg]} done, {(time.time() - t0) / 60:.1f} min", flush=True)

    for n in names:
        cols, header = [], ["x"]
        for label, over in SWEEPS[n]:
            cfg = BASE.with_(**over)
            counts, outcomes = results[cfg]
            exact = (outcomes == "exact").mean(axis=0)
            cols.append(exact)
            header.append(label)
        with open(os.path.join(out_dir, f"{n}.txt"), "w") as f:
            f.write("\t".join(header) + "\n")
            for row in zip(counts, *cols):
                f.write("\t".join(f"{v:.6g}" for v in row) + "\n")
        print(f"{n}: " + ", ".join(f"{h} {c[-1]:.2f}" for h, c in zip(header[1:], cols)))
    print(f"written to {os.path.relpath(out_dir)}/")


if __name__ == "__main__":
    main()
