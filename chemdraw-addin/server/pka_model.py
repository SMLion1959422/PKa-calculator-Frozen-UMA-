"""
pka_model - the GPU-free scoring layer behind the ChemDraw add-in.

Wraps ``umapka.rdkit_site.RDKitSitePredictor`` (RDKit features +
LightGBM, no UMA weights, no GPU) and, on request, the thermodynamic
microstate layer in ``umapka.microstates`` for macroscopic pKas.

Site indices
------------
``microstates.build_model`` re-parses a canonical SMILES and runs its
own ``find_sites``, so its site numbering is NOT the numbering of the
molecule we parsed out of CDXML. Atoms are mapped between the two via
RDKit's ``_smilesAtomOutputOrder`` so that apparent/macro pKas can be
attached to the correct atom of the drawing.
"""

from __future__ import annotations

from rdkit import Chem

from umapka.rdkit_site import RDKitSitePredictor
from umapka.sites import find_sites, neutralize

__all__ = ["PkaService"]

# Honest scope, straight from the project's own README.
TRUSTED_LOW, TRUSTED_HIGH = 2.0, 12.0


def _canonical_twin(mol: Chem.Mol):
    """(canonical SMILES, {atom index in `mol` -> atom index in a mol
    freshly parsed from that SMILES})."""
    smi = Chem.MolToSmiles(mol)
    order = mol.GetPropsAsDict(includePrivate=True, includeComputed=True) \
               .get("_smilesAtomOutputOrder")
    if order is None:
        return smi, None
    if isinstance(order, str):  # RDKit hands this back as e.g. "[0,1,2,]"
        order = [int(t) for t in order.strip("[]").split(",") if t.strip() != ""]
    return smi, {src: k for k, src in enumerate(order)}


class PkaService:
    def __init__(self, model_path: str):
        self.predictor = RDKitSitePredictor.load(model_path)
        self.model_path = model_path

    # -- per-site micro pKa, scored on the drawing's own molecule ------
    def score_sites(self, mol: Chem.Mol) -> list[dict]:
        neutral = neutralize(mol)
        out = []
        for s in find_sites(neutral):
            pka = self.predictor.predict_site(neutral, s)
            out.append({
                "index": s.index,
                "atom": s.atom,
                "group": s.group,
                "kind": s.kind,
                "element": s.element,
                "pka": round(float(pka), 2),
                "in_scope": TRUSTED_LOW <= pka <= TRUSTED_HIGH,
            })
        return out

    # -- coupled, thermodynamically consistent macro pKas --------------
    def macro(self, mol: Chem.Mol, pH: float = 7.4, T_K: float = 298.15,
              ionic_strength: float = 0.0) -> dict | None:
        """Macroscopic pKas, pI and speciation. Returns None when the
        molecule has fewer than two sites (nothing to couple)."""
        from umapka import microstates as ms

        neutral = neutralize(mol)
        smi, fwd = _canonical_twin(neutral)
        twin = neutralize(Chem.MolFromSmiles(smi))
        if twin is None:
            return None
        twin_sites = find_sites(twin)
        if len(twin_sites) < 2:
            return None
        intrinsic = {s.index: self.predictor.predict_site(twin, s)
                     for s in twin_sites}
        model = ms.build_model(smi, intrinsic, T_K=T_K,
                               ionic_strength=ionic_strength)
        summary = model.summary(pH)

        # attach each twin site back to an atom of the drawing
        back = {v: k for k, v in fwd.items()} if fwd else {}
        for s in summary["sites"]:
            s["drawing_atom"] = back.get(s["atom"])
        return summary

    def describe(self) -> dict:
        return {"model": self.model_path,
                "n_train": getattr(self.predictor, "n_train", None),
                "scope": {"low": TRUSTED_LOW, "high": TRUSTED_HIGH}}
