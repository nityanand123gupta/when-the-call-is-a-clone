"""Paired significance testing and per-attack breakdown.

    python src/analysis.py

Both analyses read the per-clip score arrays that `classical.py` and
`wav2vec2.py` already wrote to results/, so nothing is retrained here.

WHY THIS EXISTS. The headline comparison is 18.85% for the pooled CQCC-20 GMM
against 19.85% for wav2vec2 on In-the-Wild. Bootstrap intervals on those two
numbers are [18.41, 19.31] and [19.41, 20.26] — they fail to overlap, but only
just, and they are *marginal* intervals computed on the same 31,779 clips.
Two intervals on correlated estimates are not a significance test. McNemar's
test asks the right question: of the clips where the two systems disagree, is
the split further from 50/50 than chance allows?

The per-attack breakdown answers a different question the EER hides. A single
EER averages over thirteen attack algorithms; a system can look respectable
while failing completely on two of them.

Scope note: both of these belong to a later phase of the proposal timeline
than the rest of the project. They are included because they are cheap on
already-saved scores and because the parity claim is much weaker without a
paired test behind it.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import json                                                    # noqa: E402
import warnings                                                # noqa: E402
import itertools                                               # noqa: E402

import numpy as np                                             # noqa: E402

from config import RESULTS, BONAFIDE, SPOOF                    # noqa: E402
from data import ASVspoofSplit, InTheWild                      # noqa: E402
from metrics import compute_eer, mcnemar                       # noqa: E402

warnings.filterwarnings("ignore")

TAG = {"pooled-GMM": "pooledgmm", "pooled-SVM": "pooledsvm",
       "frame-GMM": "framegmm"}


def score_path(model, feature, tier):
    if model == "wav2vec2":
        return RESULTS / f"scores_w2v2_{tier}.npy"
    return RESULTS / f"scores_{TAG[model]}_{feature}_{tier}.npy"


def load_systems():
    """Every system that has a saved score array for both tiers."""
    out = []
    cls = json.load(open(RESULTS / "classical_results.json"))
    for r in cls:
        out.append((r["model"], r["feature"],
                    r["tiers"]["eval"]["eer"], r["tiers"]["itw"]["eer"]))
    mod = RESULTS / "modern_results.json"
    if mod.exists():
        m = json.load(open(mod))
        out.append(("wav2vec2", "wav2vec2",
                    m["tiers"]["eval"]["eer"], m["tiers"]["itw"]["eer"]))
    keep = []
    for mo, f, e1, e2 in out:
        if score_path(mo, f, "eval").exists() and score_path(mo, f, "itw").exists():
            keep.append((mo, f, e1, e2))
    return sorted(keep, key=lambda r: r[3])          # by Tier 2, best first


def name(model, feature):
    return model if model == feature else f"{feature} {model}"


# --------------------------------------------------------------------------
def run_mcnemar(systems, labels, tier="itw", top=6):
    """Pairwise McNemar over the best `top` systems on this tier.

    Each system is thresholded at its own equal-error point, which is the
    operating point its EER describes.
    """
    sub = systems[:top]
    scores, thr = {}, {}
    for mo, f, _, _ in sub:
        s = np.load(score_path(mo, f, tier))
        scores[(mo, f)] = s
        _, t = compute_eer(s, labels)
        thr[(mo, f)] = t

    rows = []
    for a, b in itertools.combinations(sub, 2):
        ka, kb = (a[0], a[1]), (b[0], b[1])
        res = mcnemar(scores[ka], scores[kb], labels,
                      thr_a=thr[ka], thr_b=thr[kb])
        rows.append(dict(
            system_a=name(*ka), system_b=name(*kb),
            eer_a=a[3], eer_b=b[3],
            acc_a=100 * res["acc_a"], acc_b=100 * res["acc_b"],
            only_a=res["only_a"], only_b=res["only_b"],
            n_discordant=res["n_discordant"],
            p_value=res["p_value"], test=res["test"],
            significant=bool(res["p_value"] < 0.05),
            better=name(*ka) if res["acc_a"] > res["acc_b"] else name(*kb),
        ))
    return rows


def run_per_attack(systems, labels, attacks, tier="eval"):
    """Detection accuracy per attack algorithm, at each system's EER point."""
    out = {}
    for mo, f, _, _ in systems:
        s = np.load(score_path(mo, f, tier))
        _, t = compute_eer(s, labels)
        pred = np.where(s >= t, BONAFIDE, SPOOF)
        per = {}
        m = labels == BONAFIDE
        if m.any():
            per["bonafide"] = dict(n=int(m.sum()),
                                   accuracy=float((pred[m] == BONAFIDE).mean()))
        for a in sorted({x for x, l in zip(attacks, labels) if l == SPOOF}):
            mm = (attacks == a) & (labels == SPOOF)
            per[str(a)] = dict(n=int(mm.sum()),
                               accuracy=float((pred[mm] == SPOOF).mean()))
        out[name(mo, f)] = per
    return out


def main():
    systems = load_systems()
    print(f"{len(systems)} systems with saved scores\n")

    itw = InTheWild()
    ev = ASVspoofSplit("eval", lazy=True)

    print("=" * 72)
    print("McNemar — paired per-clip decisions on In-the-Wild")
    print("=" * 72)
    pairs = run_mcnemar(systems, itw.labels, "itw")
    for r in pairs:
        mark = "SIGNIFICANT" if r["significant"] else "not significant"
        print(f"  {r['system_a']:>22s} vs {r['system_b']:<22s}"
              f" p = {r['p_value']:.3g}   {mark}")
        print(f"    {'':22s}    discordant {r['n_discordant']:,} "
              f"({r['only_a']:,} / {r['only_b']:,})  better: {r['better']}")

    print()
    print("=" * 72)
    print("Per-attack accuracy — Tier 1, 13 unseen attacks")
    print("=" * 72)
    per = run_per_attack(systems, ev.labels, ev.attacks, "eval")
    hardest = {}
    for sysname, d in per.items():
        atk = {k: v for k, v in d.items() if k != "bonafide"}
        worst = min(atk.items(), key=lambda kv: kv[1]["accuracy"])
        hardest[sysname] = worst
        print(f"  {sysname:>22s}  worst attack {worst[0]} "
              f"at {100*worst[1]['accuracy']:5.1f}%")

    # ---- Tier 3 ---------------------------------------------------------
    # Same clips as Tier 2 with only the channel changed, so the paired test
    # is the right instrument here too: it asks whether the ordering survives
    # the phone line, not merely whether the EERs moved.
    pairs_tel = []
    have_tel = all(score_path(mo, f, "itwtel").exists()
                   for mo, f, _, _ in systems)
    if have_tel:
        print()
        print("=" * 72)
        print("McNemar — paired per-clip decisions on In-the-Wild + telephony")
        print("=" * 72)
        pairs_tel = run_mcnemar(systems, itw.labels, "itwtel")
        for r in pairs_tel:
            mark = "SIGNIFICANT" if r["significant"] else "not significant"
            print(f"  {r['system_a']:>22s} vs {r['system_b']:<22s}"
                  f" p = {r['p_value']:.3g}   {mark}")
            print(f"    {'':22s}    discordant {r['n_discordant']:,} "
                  f"({r['only_a']:,} / {r['only_b']:,})  better: {r['better']}")
    else:
        print("\n(no Tier 3 score arrays yet — skipping the telephony test)")

    out = RESULTS / "analysis_results.json"
    json.dump({"mcnemar_itw": pairs,
               "mcnemar_itwtel": pairs_tel,
               "per_attack_eval": per},
              open(out, "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
