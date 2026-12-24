"""Train the RDKit-only site pKa model and evaluate it on the held-out
external sets. Writes models/model_rdkit_site_v1.pkl in the repo.
"""
import sys, os, time
import numpy as np

# Run straight from a repository checkout without `pip install -e .`
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
if os.path.isdir(os.path.join(_REPO, "umapka")) and _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from rdkit import Chem, RDLogger
from umapka.rdkit_site import RDKitSitePredictor, global_features, site_features
from umapka.sites import find_sites, neutralize

RDLogger.DisableLog("rdApp.*")
D = sys.argv[1]
OUT = sys.argv[2]
if not os.path.isabs(OUT):
    OUT = os.path.join(_REPO, OUT)

t0 = time.time()
print("loading + featurizing training SDF ...", flush=True)
p = RDKitSitePredictor()
X, y, _ = p.load_sdf(f"{D}/combined_training_datasets_unique.sdf")
print(f"  train n={len(y)}  features={X.shape[1]}  ({time.time()-t0:.0f}s)", flush=True)

p.fit(X, y)
print(f"fitted ({time.time()-t0:.0f}s)", flush=True)

# ---- evaluation on external sets -------------------------------------
def eval_set(name):
    """Returns (annotated-site MAE, auto-choice MAE by rule)."""
    path = f"{D}/{name}_cleaned_mono_unique_notraindata.sdf"
    ann_err, rows = [], []
    for m in Chem.SDMolSupplier(path):
        if m is None:
            continue
        props = m.GetPropsAsDict()
        n = neutralize(m)
        kind = "acid" if props["marvin_pKa_type"] == "acidic" else "base"
        # annotated-site prediction (upper bound: site known)
        from umapka.rdkit_site import pair_features
        f = pair_features(n, int(props["marvin_atom"]), kind).reshape(1, -1)
        ann_err.append(abs(float(p.model.predict(np.ascontiguousarray(f))[0]) - props["pKa"]))
        # every detected site, for automatic choice
        g = global_features(n)
        cands = []
        for s in find_sites(n):
            ff = np.concatenate([g, site_features(n, s.atom, s.kind)]).reshape(1, -1)
            cands.append((s, float(p.model.predict(np.ascontiguousarray(ff))[0])))
        rows.append((props["pKa"], cands))

    def choose(cands, rule):
        if rule == "E1":
            return cands[0][1]
        if rule == "E2":
            acids = [v for s, v in cands if s.kind == "acid" and v < 12]
            if acids:
                return min(acids)
            bases = [v for s, v in cands if s.kind == "base"]
            return max(bases) if bases else cands[0][1]
        inwin = [v for _, v in cands if 2 <= v <= 12]
        pool = inwin or [v for _, v in cands]
        return min(pool, key=lambda v: abs(v - 7))

    auto = {}
    for rule in ("E1", "E2", "E3"):
        e = [abs(choose(c, rule) - yy) for yy, c in rows if c]
        auto[rule] = (float(np.mean(e)), len(e), len(rows))
    return float(np.mean(ann_err)), len(ann_err), auto

print()
for name in ("novartis", "AvLiLuMoVe"):
    ann, n_ann, auto = eval_set(name)
    print(f"{name}:  annotated-site MAE {ann:.3f} (n={n_ann})")
    for rule, (mae, k, tot) in auto.items():
        print(f"    auto {rule}: MAE {mae:.3f}  (scored {k}/{tot})")

p.save(OUT)
print(f"\nsaved -> {OUT}  ({time.time()-t0:.0f}s total)")
