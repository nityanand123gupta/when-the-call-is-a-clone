"""Check every number on every slide against results/*.json.

    python final/verify_deck.py

The deck is generated from the result files, so most numbers cannot drift.
This catches the ones that can: anything typed as a literal in the slide
text, anything derived by hand, and anything that was true once and stopped
being true when a figure or a configuration changed. It found "each clip
becomes 120 numbers" (true for MFCC and CQCC-20, wrong for CQCC-30, which
pools to 180).

Every number found in the deck must be either
  * present in the computed set of facts below, or
  * listed in ALLOWED as a literal with a stated source.
Anything else is reported and the script exits non-zero.
"""
import sys
import json
import re
import hashlib
from pathlib import Path

from pptx import Presentation

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "voice_deepfake_detection" / "results"
HERE = Path(__file__).resolve().parent
DECKS = [HERE / "Final_Presentation.pptx", HERE / "Detailed_Deck.pptx"]
LOCK = HERE / "deck.lock.json"

# Literals that are not derived from results/*.json, each with its source.
# A number may only be here if a human has checked it against that source.
ALLOWED = {
    "893": "FBI IC3 2025 report — $893M lost to AI-enabled fraud",
    "22,364": "FBI IC3 2025 report — complaints filed",
    "2025": "year of the FBI IC3 report",
    "2019": "ASVspoof 2019 LA — dataset name",
    "25,380": "ASVspoof 2019 LA train split size",
    "24,844": "ASVspoof 2019 LA dev split size",
    "71,237": "ASVspoof 2019 LA eval split size",
    "31,779": "In-the-Wild size",
    "121,461": "clips verified against the official protocols",
    "9.57": "published ASVspoof 2019 LA B01 baseline EER",
    "960": "hours of unlabelled audio wav2vec2-base was pretrained on",
    "94.4": "wav2vec2-base parameter count, millions",
    "300": "telephone band lower edge, Hz",
    "3400": "telephone band upper edge, Hz",
    "8": "kHz — telephony sample rate (also the GMM component count)",
    "16": "kHz — project sample rate (also a GMM component count)",
    "711": "G.711, the telephone codec",
    "4": "seconds per clip / kHz band edge / number of fairness points",
    "0.3": "passband loss, dB, measured on a real clip",
    "24.8": "4-8 kHz band loss, dB, measured on a real clip",
    "10": "ms frame hop (also the number of systems)",
    "120": "pooled vector length for 20-coefficient features (6 x 20)",
    "180": "pooled vector length for CQCC-30 (6 x 30)",
    "70": "% of the work on the deep arm, fixed by the proposal",
    "30": "% of the work on the classical arm, fixed by the proposal",
    "1.7": "In-the-Wild real:fake ratio, and the CQCC-20 baseline gap",
    "9": "ASVspoof real:fake ratio 1:9, and the 9 classical systems",
    "4.4": "peak RAM in GB before the loader was fixed",
    "96": "CQCC bins per octave (src/cqcc.py)",
    "8.83": "window a plain constant-Q transform needs at 96 bins/octave",
    "0.29": "window the variable-Q form needs, after the gamma offset",
    "90": "'about 90% accuracy' — restates the 1 real : 9 fake mix",
    "5,580": "SVM search subsample: 2,580 bonafide + 3,000 spoof "
             "(classical.pooled_svm, grid_n=6000)",
    "6,000": "dev clips the SVM grid scores on (hyperparam_sweep notes)",
    "2,000,000": "frame cap per class when fitting the frame-level GMM",
    "99": "'over 99% right' — restates the sub-1% lab error rate",
    "1": "ratio components, tier numbers, '1 in 20'",
    "2": "tier numbers, 'two methods', '2,580'",
    "3": "tier numbers, 'three tests'",
    "5": "'3.5 calls'",
    "20": "'fewer than 1 in 20', CQCC-20, MFCC coefficient count",
    "32": "GMM sweep grid point",
    "512": "components in the official frame-level baseline recipe",
    "2,580": "bonafide training clips — caps the pooled GMM size",
    "50": "% — the random-guessing line",
    "0": "mismatches found when verifying against the protocols",
    "100": "% of Tier 3 clips that differ from Tier 2 after the fix",
    "12": "'twelve times better' — restates the Tier 1 ratio",
    "7": "CS7.403 course code",
    "403": "CS7.403 course code",
    "2024101147": "roll number",
    "2026": "Monsoon 2026",
    "17": "slide count in the footer",
    "11": "slide number", "13": "slide number", "14": "slide number",
    "15": "slide number", "6": "slide number",
}


def facts():
    """Every number the deck is allowed to state, computed from results."""
    cls = json.load(open(RESULTS / "classical_results.json"))
    mod = json.load(open(RESULTS / "modern_results.json"))
    ana = json.load(open(RESULTS / "analysis_results.json"))
    win = json.load(open(RESULTS / "fulllength_check_cqcc30.json"))
    abl = json.load(open(RESULTS / "ablation_results.json"))

    vals = set()

    def add(x):
        for p in (0, 1, 2):
            vals.add(f"{x:.{p}f}")

    rows = [dict(t1=r["tiers"]["eval"]["eer"], t2=r["tiers"]["itw"]["eer"],
                 t3=r["tiers"]["itwtel"]["eer"], dev=r.get("dev_eer"))
            for r in cls]
    rows.append(dict(t1=mod["tiers"]["eval"]["eer"],
                     t2=mod["tiers"]["itw"]["eer"],
                     t3=mod["tiers"]["itwtel"]["eer"], dev=None))
    for r in rows:
        for k in ("t1", "t2", "t3", "dev"):
            if r[k] is not None:
                add(r[k])

    # per-class metrics at each system's own equal-error threshold
    for r in cls + [mod]:
        for tier in ("eval", "itw", "itwtel"):
            t = r["tiers"][tier]
            add(100 * t["accuracy"])
            for cl in ("bonafide", "spoof"):
                for m in ("precision", "recall", "f1"):
                    add(t[cl][m])
                    vals.add(f"{t[cl][m]:.3f}")
            # macro F1 — the single column on the metrics slide
            macro = (t["bonafide"]["f1"] + t["spoof"]["f1"]) / 2
            add(macro)
            vals.add(f"{macro:.3f}")

    w2v = rows[-1]
    classical = rows[:-1]
    b1 = min(classical, key=lambda r: r["t1"])
    b2 = min(classical, key=lambda r: r["t2"])
    b3 = min(classical, key=lambda r: r["t3"])
    add(b1["t1"] / w2v["t1"])                     # "12x better"
    add(w2v["t2"] - b2["t2"])                     # "classical, by 1.0"
    add(100 / w2v["t3"])                          # "one in 3.5 calls"
    for r in (b1, b2, b3):
        for k in ("t1", "t2", "t3"):
            add(r[k])

    # family means on the experiments slide
    for model in ("frame-GMM", "pooled-GMM", "pooled-SVM"):
        rs = [r for r in cls if r["model"] == model]
        for t in ("eval", "itw", "itwtel"):
            add(sum(x["tiers"][t]["eer"] for x in rs) / len(rs))

    # ablation (the CQCC-20 pooled GMM block shown on the "why" slide)
    cq20 = abl["pooled_gmm"]["cqcc20"]
    for cfg in cq20.values():
        for t in ("eval", "itw", "itwtel"):
            add(cfg[t])
    full, mean = (cq20["full (static + d1 + d2, mean + std)"],
                  cq20["mean only (no std)"])
    add(mean["itw"] - full["itw"])
    add(mean["eval"] - full["eval"])

    # baseline reproduction and the window control
    for k in ("windowed_eer", "fulllength_eer", "published_eer"):
        add(win[k])
    add(win["windowed_eer"] - win["published_eer"])
    add(win["fulllength_eer"] - win["published_eer"])
    add(abs(win["windowed_eer"] - win["fulllength_eer"]))
    for r in cls:
        if r.get("published_eer"):
            add(r["tiers"]["eval"]["eer"] - r["published_eer"])

    # the whole hyperparameter search, both families
    sw = json.load(open(RESULTS / "hyperparam_sweep.json"))
    for fam in ("pooled_gmm", "pooled_svm"):
        for feat in sw[fam]:
            for pt in sw[fam][feat]["points"]:
                add(pt["dev_eer"])
    # the largest dev swing past 8 components, quoted on the settings slide
    for feat in sw["pooled_gmm"]:
        tail = [q["dev_eer"] for q in sw["pooled_gmm"][feat]["points"]
                if q["n_components"] >= 8]
        add(max(tail) - min(tail))

    # per-attack accuracies
    for sysname, by_attack in ana["per_attack_eval"].items():
        for a, v in by_attack.items():
            add(100 * v["accuracy"])

    # ablation, all three feature sets (not just the one on the final deck)
    for feat in abl["pooled_gmm"]:
        for cfg in abl["pooled_gmm"][feat].values():
            for t in ("eval", "itw", "itwtel"):
                add(cfg[t])

    # attention effect sizes and the layer they peak at
    att = json.load(open(RESULTS / "attention_results.json"))
    for tier in att["tiers"]:
        gap = att["tiers"][tier]["gap"]
        for k in ("max_abs_cohens_d", "max_abs_cohens_d_bonafide",
                  "max_abs_cohens_d_spoof"):
            add(gap[k])
        vals.add(str(gap["layer_of_max"]))

    # total clips cached across the four splits
    vals.add(f"{25380 + 24844 + 71237 + 31779:,}")

    # counts
    n_back = sum(1 for r in rows if r["t2"] > 50 or r["t3"] > 50)
    vals.update({str(n_back), str(len(rows)),
                 str(len(ana["mcnemar_itw"]) + len(ana["mcnemar_itwtel"])),
                 str(sum(1 for p in ana["mcnemar_itw"] + ana["mcnemar_itwtel"]
                         if p["significant"]))})
    return vals


def deck_numbers(DECK):
    """(slide number, token, context) for every number in the deck."""
    prs = Presentation(DECK)
    out = []
    FOOT = 6_350_000          # EMU; the footer rule sits at 6.98in
    for i, s in enumerate(prs.slides, 1):
        chunks = []
        for sh in s.shapes:
            if sh.top is not None and sh.top > FOOT:
                continue          # footer: author line and page number
            if sh.has_text_frame:
                chunks.append(sh.text_frame.text)
            elif getattr(sh, "has_table", False):
                chunks += [c.text for r in sh.table.rows for c in r.cells]
        for text in chunks:
            for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", text):
                out.append((i, m.group(0), text.replace("\n", " ")[:72]))
    return out


# A short form may not appear on a slide before the slide that spells it out.
# The value is a phrase from the slide that does the defining.
TERMS = {
    "EER": "Equal Error Rate",
    "MFCC": "mel-frequency cepstral",
    "CQCC": "constant-Q cepstral",
    "GMM": "Gaussian mixture model",
    "SVM": "support vector machine",
    "G.711": "phone codec",
    "POOLED": "summarises the whole clip into one fixed list",
    "FRAME-LEVEL": "divides the audio into short sections",
    "domain shift": "domain shift",
    "t-SNE": "A map of what the model hears",
}


# "We" and "our" are the ordinary academic voice and are fine. The singular
# first person is not: a solo project still reports its work, it does not
# narrate the author's experience of doing it. Checked because it is easy to
# slip back in during a later edit.
_FIRST_PERSON = re.compile(r"\b(my|mine)\b", re.I)
_BARE_I = re.compile(r"(?<![A-Za-z])I(?![A-Za-z])")


def check_person(DECK):
    """Report any first-person wording on a slide."""
    prs = Presentation(DECK)
    out = []
    for i, s in enumerate(prs.slides, 1):
        for sh in s.shapes:
            if sh.top is not None and sh.top > 6_350_000:
                continue
            if sh.has_text_frame:
                text = sh.text_frame.text
            elif getattr(sh, "has_table", False):
                text = " ".join(c.text for r in sh.table.rows
                                for c in r.cells)
            else:
                continue
            for line in text.split("\n"):
                if _FIRST_PERSON.search(line) or _BARE_I.search(line):
                    out.append((i, line.strip()))
    return out


def check_terms(DECK):
    """Report any short form used before the slide that defines it."""
    prs = Presentation(DECK)
    per_slide = []
    for s in prs.slides:
        parts = []
        for sh in s.shapes:
            if sh.has_text_frame:
                parts.append(sh.text_frame.text)
            elif getattr(sh, "has_table", False):
                parts += [c.text for r in sh.table.rows for c in r.cells]
        per_slide.append("\n".join(parts).lower())

    bad = []
    for term, definition in TERMS.items():
        use = next((i for i, t in enumerate(per_slide, 1)
                    if term.lower() in t), None)
        dfn = next((i for i, t in enumerate(per_slide, 1)
                    if definition.lower() in t), None)
        if use is None:
            continue
        if dfn is None or dfn > use:
            bad.append((term, use, dfn))
    return bad


def check(DECK, known):
    name = DECK.name
    bad = []
    for slide, tok, ctx in deck_numbers(DECK):
        plain = tok.replace(",", "")
        if tok in known or plain in known or tok in ALLOWED or \
                plain in ALLOWED:
            continue
        # a value written to fewer decimals than stored
        try:
            f = float(plain)
        except ValueError:
            continue
        if any(f"{f:.{p}f}" in known for p in (0, 1, 2)):
            continue
        bad.append((slide, tok, ctx))

    total = len(deck_numbers(DECK))
    rc = 0
    if bad:
        print(f"{name}: UNVERIFIED NUMBERS "
              f"({len(bad)} of {total}):")
        for slide, tok, ctx in bad:
            print(f"  slide {slide:2d}  {tok:>10s}   in: {ctx!r}")
        rc = 1
    else:
        print(f"{name}: all {total} numbers check out against "
              f"results/*.json (or a listed source)")

    terms = check_terms(DECK)
    if terms:
        print(f"{name}: SHORT FORMS USED BEFORE DEFINITION:")
        for term, use, dfn in terms:
            where = f"defined on slide {dfn}" if dfn else "never defined"
            print(f"  {term:14s} first used on slide {use}, {where}")
        rc = 1
    else:
        print(f"{name}: all {len(TERMS)} short forms are spelled "
              f"out at or before first use")

    person = check_person(DECK)
    if person:
        print(f"{name}: SINGULAR FIRST PERSON ON SLIDES:")
        for slide, line in person:
            print(f"  slide {slide:2d}  {line[:76]!r}")
        rc = 1
    else:
        print(f"{name}: no singular first person")
    return rc


def fingerprint(DECK):
    """A content fingerprint of one deck: slide count, section ribbons, and
    a hash of every slide's text. Figures are covered by the slide that
    names them, and by the figure builder being deterministic.

    Deliberately ignores formatting: this locks what the deck SAYS, which is
    what must not change silently after the deck is final.
    """
    prs = Presentation(DECK)
    per_slide, sections = [], []
    for s in prs.slides:
        parts = []
        for sh in s.shapes:
            if sh.has_text_frame:
                parts.append(sh.text_frame.text)
            elif getattr(sh, "has_table", False):
                parts += [c.text for r in sh.table.rows for c in r.cells]
        text = "\n".join(parts)
        per_slide.append(hashlib.sha256(text.encode()).hexdigest()[:16])
        if parts and parts[0].strip():
            sections.append(parts[0].strip())
    return {"slides": len(per_slide),
            "sections": sections,
            "per_slide": per_slide,
            "sha256": hashlib.sha256("".join(per_slide).encode()).hexdigest()}


def check_lock(relock=False):
    """Compare both decks against deck.lock.json."""
    current = {d.name: fingerprint(d) for d in DECKS if d.exists()}
    if relock or not LOCK.exists():
        LOCK.write_text(json.dumps(current, indent=2) + "\n",
                        encoding="utf-8")
        print(f"LOCKED: wrote {LOCK.name}")
        for name, fp in current.items():
            print(f"  {name}: {fp['slides']} slides, {fp['sha256'][:12]}")
        return 0
    locked = json.loads(LOCK.read_text(encoding="utf-8"))
    rc = 0
    for name, fp in current.items():
        want = locked.get(name)
        if want is None:
            print(f"{name}: NOT IN LOCK — run with --relock to add it")
            rc = 1
        elif want["sha256"] == fp["sha256"]:
            print(f"{name}: matches the lock ({fp['slides']} slides, "
                  f"{fp['sha256'][:12]})")
        else:
            rc = 1
            print(f"{name}: CHANGED SINCE THE LOCK")
            if want["slides"] != fp["slides"]:
                print(f"  slide count {want['slides']} -> {fp['slides']}")
            for i, (a, b) in enumerate(zip(want["per_slide"],
                                           fp["per_slide"]), 1):
                if a != b:
                    print(f"  slide {i} text changed")
            print("  If this was intended, re-lock with: "
                  "python final/verify_deck.py --relock")
    return rc


def main():
    known = facts()
    rc = max(check(d, known) for d in DECKS if d.exists())
    print()
    return max(rc, check_lock(relock="--relock" in sys.argv))


if __name__ == "__main__":
    sys.exit(main())
