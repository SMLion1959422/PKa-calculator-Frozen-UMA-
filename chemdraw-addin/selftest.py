#!/usr/bin/env python3
"""
selftest - check the pKa add-in's prediction path without ChemDraw.

Exercises exactly what the add-in exercises: build a CDXML document the
way ChemDraw would, post it to the running server, check the sites and
pKa values that come back, and check the label overlay is well-formed
CDXML positioned on the right atoms.

    python chemdraw-addin/server/pka_server.py --model models/model_rdkit_site_v1.pkl &
    python chemdraw-addin/selftest.py

Exits non-zero if anything fails.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
if os.path.isdir(os.path.join(_REPO, "umapka")) and _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from rdkit import Chem, RDLogger                       # noqa: E402
from rdkit.Chem import AllChem                         # noqa: E402

sys.path.insert(0, os.path.join(_HERE, "server"))
import cdxml_label                                     # noqa: E402

RDLogger.DisableLog("rdApp.*")

URL = os.environ.get("PKA_SERVER", "http://127.0.0.1:8765")
TOKEN = os.environ.get("PKA_TOKEN")
# never route a localhost call through a configured HTTP proxy
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

passed = failed = 0


def check(label: str, ok: bool, detail: str = ""):
    global passed, failed
    if ok:
        passed += 1
        print(f"  PASS  {label}" + (f"   {detail}" if detail else ""))
    else:
        failed += 1
        print(f"  FAIL  {label}" + (f"   {detail}" if detail else ""))


def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        URL + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 **({"X-Pka-Token": TOKEN} if TOKEN else {})})
    try:
        return json.load(_opener.open(req, timeout=120))
    except urllib.error.HTTPError as exc:
        return {"error": f"HTTP {exc.code}: {exc.read().decode()[:200]}"}


def cdxml_for(smiles: str) -> str:
    """A CDXML document with 2D coordinates, as ChemDraw would hand over."""
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    return Chem.MolToCDXMLBlock(mol)


# -- 1. server reachable ------------------------------------------------
print("\n1. server")
try:
    health = json.load(_opener.open(URL + "/health", timeout=10))
    check("/health responds", health.get("ok") is True,
          f"model trained on {health.get('n_train')} sites")
except Exception as exc:
    print(f"  FAIL  cannot reach {URL}: {exc}")
    print("\n  Start it first:")
    print("    python chemdraw-addin/server/pka_server.py "
          "--model models/model_rdkit_site_v1.pkl")
    sys.exit(1)

# -- 2. known pKa values ------------------------------------------------
# Experimental values; tolerance is deliberately loose because the model's
# honest external MAE is about 1 pKa unit.
print("\n2. predictions against experiment (tolerance 1.5 pKa units)")
KNOWN = [
    ("CC(=O)O",      "acetic acid",   "carboxylic_acid", 4.76),
    ("Oc1ccccc1",    "phenol",        "phenol",          9.99),
    ("CCN",          "ethylamine",    "prim_amine",     10.70),
    ("c1ccncc1",     "pyridine",      "pyridine_N",      5.23),
    ("Nc1ccccc1",    "aniline",       "aniline",         4.60),
    ("OC(=O)c1ccccc1", "benzoic acid", "carboxylic_acid", 4.20),
]
for smiles, name, group, expected in KNOWN:
    res = post("/sites", {"smiles": smiles})
    if "error" in res:
        check(name, False, res["error"])
        continue
    hit = [s for s in res["sites"] if s["group"] == group]
    if not hit:
        check(name, False,
              f"no {group} site found; got {[s['group'] for s in res['sites']]}")
        continue
    got = hit[0]["pka"]
    check(f"{name:14s} {group}", abs(got - expected) <= 1.5,
          f"predicted {got:.2f}, experiment {expected:.2f}")

# -- 3. the anilide fix -------------------------------------------------
print("\n3. anilide site fix (umapka/sites.py)")
res = post("/sites", {"smiles": "CC(=O)Nc1ccc(O)cc1"})
groups = [s["group"] for s in res.get("sites", [])]
check("acetaminophen amide N is not scored as a base",
      not any(g.startswith("aniline") for g in groups), f"sites: {groups}")
check("acetaminophen phenol is still found", "phenol" in groups)
for smiles, name in [("Nc1ccccc1", "aniline"), ("CNc1ccccc1", "N-methylaniline"),
                     ("CN(C)c1ccccc1", "N,N-dimethylaniline")]:
    g = [s["group"] for s in post("/sites", {"smiles": smiles}).get("sites", [])]
    check(f"{name} is still detected as a base",
          any(x.startswith("aniline") for x in g), f"sites: {g}")

# -- 4. CDXML round trip and label placement ----------------------------
print("\n4. CDXML round trip and label placement")
cdxml = cdxml_for("NCC(=O)O")           # glycine: two sites, far apart
res = post("/annotate", {"cdxml": cdxml})
check("/annotate returns labels", res.get("n_labels") == 2,
      f"n_labels={res.get('n_labels')}")

overlay = res.get("label_cdxml")
try:
    root = ET.fromstring(overlay)
    check("overlay is well-formed CDXML", root.tag == "CDXML")
    texts = list(root.iter("t"))
    check("overlay holds one text object per site", len(texts) == 2)
except Exception as exc:
    check("overlay is well-formed CDXML", False, str(exc))
    texts = []

# each label must sit nearest to its own site atom
mol = cdxml_label.mols_from_cdxml(cdxml)[0]
sites = {s["atom"] for s in res["fragments"][0]["sites"]}
atoms = [cdxml_label.atom_point(mol, a.GetIdx()) for a in mol.GetAtoms()]
bond = cdxml_label.bond_length_points(mol)
for t in texts:
    lx, ly = (float(v) for v in t.get("p").split())
    dist, nearest = min((((lx - ax) ** 2 + (ly - ay) ** 2) ** 0.5, i)
                        for i, (ax, ay) in enumerate(atoms))
    check(f"label {''.join(t.itertext())!r} sits on a titratable atom",
          nearest in sites and dist < bond * 1.2,
          f"nearest atom #{nearest}, {dist:.1f}pt (bond {bond:.1f}pt)")

# -- 5. multi-structure page -------------------------------------------
print("\n5. several structures on one page")
parts = []
for i, smiles in enumerate(["CC(=O)O", "Oc1ccccc1"]):
    frag = ET.fromstring(cdxml_for(smiles)).find("page/fragment")
    for node in frag.iter("n"):                      # shift the second one across
        px, py = node.get("p").split()
        node.set("p", f"{float(px) + i * 300:.2f} {py}")
    parts.append(ET.tostring(frag, encoding="unicode"))
doc = ('<?xml version="1.0" encoding="UTF-8" ?><CDXML id="1"><page id="2">'
       + "".join(parts) + "</page></CDXML>")
res = post("/annotate", {"cdxml": doc})
check("both structures scored", len(res.get("fragments", [])) == 2,
      f"{len(res.get('fragments', []))} fragment(s)")
check("one label per structure", res.get("n_labels") == 2,
      f"n_labels={res.get('n_labels')}")

# -- 6. coupled macro mode ---------------------------------------------
print("\n6. coupled macro mode")
res = post("/annotate", {"cdxml": cdxml_for("NCC(=O)O"), "macro": True, "pH": 7.4})
macro = res.get("fragments", [{}])[0].get("macro")
if not macro:
    check("glycine macro model builds", False, str(res)[:160])
else:
    pI = macro.get("isoelectric_point")
    check("glycine isoelectric point near 6.06", pI is not None and abs(pI - 6.06) < 1.0,
          f"pI {pI}")
    check("two macro pKas", len(macro["macro_pKas"]) == 2, str(macro["macro_pKas"]))

# -- 7. bad input is refused cleanly -----------------------------------
print("\n7. error handling")
check("nonsense SMILES rejected", "error" in post("/sites", {"smiles": "not[a]molecule"}))
check("empty CDXML rejected", "error" in post("/annotate", {"cdxml": "<CDXML></CDXML>"}))
check("missing field rejected", "error" in post("/sites", {}))

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
