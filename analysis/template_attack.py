"""Profiled template attack on a float32 weight: the code behind TemplateAttack.ipynb and ablation.py.

Every tunable value of the attack lives in AttackConfig, so an experiment is "a config":

    data = load_dataset()
    atk = TemplateAttack(AttackConfig(n_pois=8), data)       # profiling: POIs + templates
    w, _ = atk.recover(data.a_inputs, atk.leak(data.a_traces))
    res = success_rate(atk, data)                             # success rate against the trace count

The steps (leakage class, POIs, pooled Gaussian templates, coarse -> fine -> exact search) are
explained in TemplateAttack.ipynb.
"""
import os
import re
from dataclasses import dataclass, replace
from decimal import Decimal

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNK = 2000          # candidates scored per batch (memory)


# ----------------------------------------------------------------------------- configuration

@dataclass(frozen=True)
class AttackConfig:
    """All parameters of the attack. The defaults are the configuration reported in the paper."""
    # leakage model: class = HW(sign + exponent + top k mantissa bits of w*x), one k per stage
    k_coarse: int = 8
    k_fine: int = 14
    k_exact: int = 23
    # points of interest
    n_pois: int = 5
    poi_min_dist: int = 20            # minimal distance between two POIs, in samples
    # templates
    covariance: str = "pooled"        # "pooled" | "diagonal" (independent POIs) | "per_class"
    min_count: int = 30               # classes with fewer profiling traces get an extrapolated mean
    n_profile: int | None = None      # profiling traces used (None: all)
    # candidate search
    w_max: float = 2.0
    coarse_step: float = 1e-4
    fine_step: float = 1e-6
    fine_half_width: float = 1e-4
    n_finalists: int = 6
    finalist_sep: float = 0.005
    exact_ulps: int = 512             # float32 neighbours of the fine result scored bit-exactly
    exact_exp_range: int = 10         # power-of-two variants w * 2^j, j in [-range, range]
    # stage switches (ablation)
    use_fine: bool = True
    use_exact: bool = True

    def with_(self, **changes):
        return replace(self, **changes)


# ----------------------------------------------------------------------------- data

@dataclass(frozen=True)
class Dataset:
    p_traces: np.ndarray      # (N, samples) profiling traces
    p_inputs: np.ndarray      # (N,) float32
    p_weights: np.ndarray     # (N,) float32, known labels
    a_traces: np.ndarray      # (M, samples) attack traces
    a_inputs: np.ndarray      # (M,) float32
    true_w: float             # ground truth, used for evaluation only
    window: tuple


def load_dataset(root=ROOT):
    """Load data/processed/{profile,attack}.npz and the ground-truth weight from the firmware header."""
    def load(name):
        d = np.load(os.path.join(root, "data", "processed", f"{name}.npz"))
        return d["traces"].astype(np.float64), d["textin"], tuple(int(v) for v in d["window"])

    p_traces, ti, window = load("profile")
    p_inputs, p_weights = ti[:, 0].astype(np.float32), ti[:, 1].astype(np.float32)
    a_traces, ti, a_window = load("attack")
    assert a_window == window, "profiling and attack traces clipped to different windows"

    header = open(os.path.join(root, "firmware", "network_config.h")).read()
    m = re.search(r"lay1_weights\[\d+\]\[\d+\]\s*=\s*\{\{\s*([-+\d.eE]+)", header)
    assert m, "lay1_weights not found in firmware/network_config.h"
    return Dataset(p_traces, p_inputs, p_weights, a_traces, ti[:, 0].astype(np.float32),
                   float(np.float32(m.group(1))), window)


# ----------------------------------------------------------------------------- leakage model

_HW16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)   # popcount lookup table


def hwu(u):
    """Hamming weight of uint32 values (any shape)."""
    u = np.asarray(u, dtype=np.uint32)
    return _HW16[u & 0xFFFF] + _HW16[u >> 16]


def top_mask(k):
    return np.uint32((0xFFFFFFFF << (32 - (9 + k))) & 0xFFFFFFFF)


def leak_class(product, k):
    """Leakage class of float32 products: HW of sign + exponent + top k mantissa bits."""
    return hwu(np.ascontiguousarray(product, dtype=np.float32).view(np.uint32) & top_mask(k)).astype(np.intp)


# ----------------------------------------------------------------------------- profiling

def poi_correlation(traces, inputs, weights):
    """Pearson correlation of every sample with HW(float32(w*x))."""
    labels = leak_class(inputs * weights, 23).astype(float)
    t = traces - traces.mean(axis=0)
    l = labels - labels.mean()
    return (t * l[:, None]).sum(axis=0) / np.sqrt((t ** 2).sum(axis=0) * (l ** 2).sum())


def select_pois(corr, n_pois, min_dist):
    """The n_pois samples with the highest |correlation| that are at least min_dist apart."""
    pois = []
    for s in np.argsort(-np.abs(corr)):
        if all(abs(s - q) >= min_dist for q in pois):
            pois.append(int(s))
        if len(pois) == n_pois:
            break
    return sorted(pois)


def build_template(leak, cls, k, min_count=30, covariance="pooled"):
    """Gaussian templates for the classes `cls` (0 .. 9+k) of the profiling leakage `leak` (traces, POIs).

    Classes with fewer than min_count traces get their mean from a line fitted through the measured classes.
    covariance: "pooled" (one matrix for all classes), "diagonal" (pooled, POIs independent) or
    "per_class" (own matrix for every measured class, pooled for the extrapolated ones).
    """
    n_cls, P = 9 + k + 1, leak.shape[1]
    count = np.bincount(cls, minlength=n_cls)
    valid = count >= min_count
    mean = np.zeros((n_cls, P))
    scatter = np.zeros((P, P))
    class_cov = {}
    for c in np.flatnonzero(valid):
        d = leak[cls == c]
        mean[c] = d.mean(axis=0)
        s = (d - mean[c]).T @ (d - mean[c])
        scatter += s
        class_cov[c] = s / count[c]
    cov = scatter / count[valid].sum()                                   # pooled covariance
    if covariance == "diagonal":
        cov = np.diag(np.diag(cov))
    elif covariance not in ("pooled", "per_class"):
        raise ValueError(f"unknown covariance {covariance!r}")

    cv = np.flatnonzero(valid)
    for p in range(P):                                                   # rare classes: extrapolated mean
        slope, icpt = np.polyfit(cv, mean[cv, p], 1, w=np.sqrt(count[cv]))
        mean[~valid, p] = icpt + slope * np.flatnonzero(~valid)

    tpl = dict(k=k, mean=mean, cov=cov, inv_cov=np.linalg.inv(cov), valid=valid, count=count)
    if covariance == "per_class":
        covs = np.stack([class_cov.get(c, cov) for c in range(n_cls)])
        tpl["inv_cov"] = np.linalg.inv(covs)                             # (classes, POIs, POIs)
        tpl["logdet"] = np.linalg.slogdet(covs)[1]
    return tpl


# ----------------------------------------------------------------------------- scoring

def class_loglik(leak, tpl):
    """Log-likelihood of every trace under the template of every class -> (traces, classes)."""
    d = leak[:, None, :] - tpl["mean"][None, :, :]                        # (traces, classes, POIs)
    if tpl["inv_cov"].ndim == 2:                                          # one covariance: ln|Sigma| drops out
        return -0.5 * np.einsum("ncp,pq,ncq->nc", d, tpl["inv_cov"], d)
    return -0.5 * (np.einsum("ncp,cpq,ncq->nc", d, tpl["inv_cov"], d) + tpl["logdet"][None, :])


def _chunks(cands, x, leak, tpl):
    """Yield (slice, per-trace log-likelihood (chunk, traces)) for the candidates in batches."""
    table = class_loglik(leak, tpl)
    cols = np.arange(len(x))
    for i in range(0, len(cands), CHUNK):
        prod = (cands[i:i + CHUNK, None] * x[None, :]).astype(np.float32)
        yield slice(i, i + CHUNK), table[cols, leak_class(prod, tpl["k"])]


def per_trace_loglik(cands, x, leak, tpl):
    """Log-likelihood of every attack trace under every candidate weight -> (candidates, traces).
    cands: float32 candidate weights, x: known inputs, leak: trace amplitudes at the POIs (traces, POIs)."""
    out = np.empty((len(cands), len(x)))
    for sl, ll in _chunks(cands, x, leak, tpl):
        out[sl] = ll
    return out


def scores_at(cands, x, leak, tpl, counts):
    """Score of every candidate from the first m traces, for every m in counts -> (candidates, len(counts)).
    Same numbers as np.cumsum(per_trace_loglik(...), axis=1)[:, counts - 1] without the full matrix."""
    idx = np.asarray(counts) - 1
    out = np.empty((len(cands), len(idx)))
    for sl, ll in _chunks(cands, x, leak, tpl):
        out[sl] = np.cumsum(ll, axis=1)[:, idx]
    return out


# ----------------------------------------------------------------------------- the attack

class TemplateAttack:
    """Profiles on construction (POIs and one template set per stage), then recovers weights."""

    def __init__(self, cfg, data):
        self.cfg = cfg
        n = cfg.n_profile or len(data.p_traces)
        traces, x, w = data.p_traces[:n], data.p_inputs[:n], data.p_weights[:n]

        self.corr = poi_correlation(traces, x, w)
        self.pois = select_pois(self.corr, cfg.n_pois, cfg.poi_min_dist)
        leak, prod = traces[:, self.pois], x * w
        self.tpl = {stage: build_template(leak, leak_class(prod, k), k, cfg.min_count, cfg.covariance)
                    for stage, k in (("coarse", cfg.k_coarse), ("fine", cfg.k_fine), ("exact", cfg.k_exact))}

        w_max, step = Decimal(str(cfg.w_max)), Decimal(str(cfg.coarse_step))
        self.grid = np.array([float(-w_max + step * i) for i in range(int(2 * w_max / step) + 1)], dtype=np.float32)
        n_fine = int(round(cfg.fine_half_width / cfg.fine_step))
        self.fine_offsets = np.arange(-n_fine, n_fine + 1) * cfg.fine_step
        self.exact_exps = np.arange(-cfg.exact_exp_range, cfg.exact_exp_range + 1)

    def leak(self, traces):
        """Trace amplitudes at the POIs."""
        return traces[:, self.pois]

    # --- stages

    def coarse_scores(self, x, leak, counts=None):
        """Score of every grid candidate; with counts, one column per trace count (first m traces)."""
        if counts is None:
            return per_trace_loglik(self.grid, x, leak, self.tpl["coarse"]).sum(axis=1)
        return scores_at(self.grid, x, leak, self.tpl["coarse"], counts)

    def finalists(self, coarse):
        """Grid indices of the best n_finalists coarse peaks that are more than finalist_sep apart."""
        fin = []
        for i in np.argsort(coarse)[::-1]:
            if all(abs(self.grid[i] - self.grid[j]) > self.cfg.finalist_sep for j in fin):
                fin.append(i)
            if len(fin) == self.cfg.n_finalists:
                break
        return fin

    def exact_candidates(self, w0):
        """Float32 values within exact_ulps ulps of w0, with both signs and scaled by 2^j."""
        ulps = self.cfg.exact_ulps
        base = np.float32(w0).view(np.int32)
        near = (base + np.arange(-ulps, ulps + 1)).astype(np.int32).view(np.float32)
        cands = np.concatenate([s * near * np.float32(2.0 ** j) for s in (1, -1) for j in self.exact_exps])
        cands = cands.astype(np.float32)
        return cands[np.abs(cands) <= self.cfg.w_max]

    def exact_stage(self, w0, x, leak):
        """Score the exact candidates around w0 with the exact templates and return the best one."""
        cands = self.exact_candidates(w0)
        s = per_trace_loglik(cands, x, leak, self.tpl["exact"]).sum(axis=1)
        return float(cands[np.argmax(s)])

    def refine(self, coarse, x, leak):
        """Coarse scores (one per grid candidate) -> weight. Picks the finalists, refines them with the fine
        templates and settles the best one with the exact stage. Also returns the refined finalists as
        (weight, score) pairs. Without the fine stage the best coarse finalist goes straight to the exact stage."""
        fin = self.finalists(coarse)
        if self.cfg.use_fine:
            refined = []
            for i in fin:
                fine_c = float(self.grid[i]) + self.fine_offsets
                s = per_trace_loglik(fine_c.astype(np.float32), x, leak, self.tpl["fine"]).sum(axis=1)
                j = int(np.argmax(s))
                refined.append((fine_c[j], s[j]))
        else:
            refined = [(float(self.grid[i]), coarse[i]) for i in fin]
        best = max(refined, key=lambda r: r[1])[0]
        if self.cfg.use_exact:
            best = self.exact_stage(best, x, leak)
        return float(best), refined

    def recover(self, x, leak):
        """Recover the weight from known inputs x and the trace amplitudes at the POIs."""
        return self.refine(self.coarse_scores(x, leak), x, leak)


# ----------------------------------------------------------------------------- evaluation

CLOSE_TOL = 1e-5      # "close": numerically right but not bit-exact (what an attack without the exact stage can reach)


def classify(rec, true_w):
    """Outcome of one attack: 'exact' (same float32), 'pow2' (±true * 2^j, the look-alike failure),
    'close' (within CLOSE_TOL) or 'miss'."""
    r, t = np.float32(rec), np.float32(true_w)
    if r == t:
        return "exact"
    if abs(float(r) - float(t)) <= CLOSE_TOL:
        return "close"
    if r != 0 and np.frexp(np.abs(r))[0] == np.frexp(np.abs(t))[0]:      # same mantissa bits
        return "pow2"
    return "miss"


def default_trace_counts(max_traces=500, points=30):
    return np.unique(np.round(np.logspace(0, np.log10(max_traces), points)).astype(int))


def success_rate(atk, data, trace_counts=None, n_repeats=100, seed=0, progress=None):
    """Repeat the attack on random subsets of the attack traces.

    Every repeat draws one random order of max(trace_counts) attack traces and attacks its first m traces for
    every m in trace_counts (nested subsets). The same seed gives every configuration the same subsets, so two
    configurations are compared on identical traces.
    Returns dict(counts, outcomes (repeats, counts) of classify() strings, exact / close / pow2 rates per count).
    """
    counts = default_trace_counts(min(500, len(data.a_inputs))) if trace_counts is None else np.asarray(trace_counts)
    rng = np.random.default_rng(seed)
    a_leak = atk.leak(data.a_traces)
    outcomes = np.empty((n_repeats, len(counts)), dtype="U5")
    for r in (progress(range(n_repeats)) if progress else range(n_repeats)):
        sub = rng.permutation(len(data.a_inputs))[:counts.max()]
        x, leak = data.a_inputs[sub], a_leak[sub]
        coarse = atk.coarse_scores(x, leak, counts)
        for j, m in enumerate(counts):
            rec, _ = atk.refine(coarse[:, j], x[:m], leak[:m])
            outcomes[r, j] = classify(rec, data.true_w)
    exact = (outcomes == "exact").mean(axis=0)
    return dict(counts=counts, outcomes=outcomes, exact=exact,
                close=exact + (outcomes == "close").mean(axis=0),      # exact or close
                pow2=(outcomes == "pow2").mean(axis=0))
