"""
cdxml_label - read structures out of ChemDraw CDXML and write pKa labels
back into it.

ChemDraw's add-in API gives us CDXML (``selection.getCDXML()`` /
``activeDocument.getCDXML()``) and takes CDXML back
(``activeDocument.addCDXML()``), which "honors the style and
coordinates of the supplied CDXML document". So to annotate an atom we
emit a CDXML document that contains *only* text objects, positioned in
the same coordinate space as the drawing; ChemDraw overlays them on
what is already on the page.

Coordinate space
----------------
RDKit's CDXML parser multiplies CDXML point coordinates by 65536 (CDX
internal units) and negates y (CDXML y grows downward, RDKit's grows
up). Both are inverted here, so a label position derived from an RDKit
conformer lands exactly on the ChemDraw atom it belongs to. No node-id
bookkeeping is needed, which keeps this robust against RDKit skipping
or reordering nodes.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

from rdkit import Chem

__all__ = ["CDX_SCALE", "mols_from_cdxml", "atom_point", "bond_length_points", "label_offset",
           "build_label_cdxml"]

CDX_SCALE = 65536.0


def mols_from_cdxml(cdxml: str) -> list[Chem.Mol]:
    """Every fragment in a CDXML document, as RDKit molecules with 2D
    coordinates. Raises ValueError if nothing parses."""
    try:
        mols = Chem.MolsFromCDXML(cdxml, sanitize=True, removeHs=False)
    except Exception as exc:
        raise ValueError(f"ChemDraw CDXML could not be parsed: {exc}") from exc
    mols = [m for m in mols if m is not None and m.GetNumAtoms() > 0]
    if not mols:
        raise ValueError("no chemical structure found in the selection")
    return mols


def atom_point(mol: Chem.Mol, atom_idx: int) -> tuple[float, float]:
    """CDXML (x, y) in points for one atom of a CDXML-parsed molecule."""
    pos = mol.GetConformer().GetAtomPosition(atom_idx)
    return (pos.x / CDX_SCALE, -pos.y / CDX_SCALE)


def bond_length_points(mol: Chem.Mol) -> float:
    """Median bond length of the drawing, in points. Used to scale label
    offsets so they sit sensibly whatever zoom/style the document uses."""
    conf = mol.GetConformer()
    lengths = []
    for b in mol.GetBonds():
        a, z = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        pa, pz = conf.GetAtomPosition(a), conf.GetAtomPosition(z)
        d = ((pa.x - pz.x) ** 2 + (pa.y - pz.y) ** 2) ** 0.5 / CDX_SCALE
        if d > 0:
            lengths.append(d)
    if not lengths:
        return 28.8  # ChemDraw's default bond length, in points
    lengths.sort()
    return lengths[len(lengths) // 2]


def label_offset(mol: Chem.Mol, atom_idx: int, reach: float) -> tuple[float, float]:
    """Push the label away from the molecule: opposite the mean direction
    of the site atom's neighbours, so text does not land on a bond."""
    conf = mol.GetConformer()
    here = conf.GetAtomPosition(atom_idx)
    dx = dy = 0.0
    n = 0
    for nb in mol.GetAtomWithIdx(atom_idx).GetNeighbors():
        there = conf.GetAtomPosition(nb.GetIdx())
        dx += there.x - here.x
        dy += there.y - here.y
        n += 1
    if not n:
        return (reach, 0.0)
    norm = (dx * dx + dy * dy) ** 0.5
    if norm == 0:
        return (reach, 0.0)
    # negate y back into CDXML's downward-positive space
    return (-dx / norm * reach, dy / norm * reach)


def build_label_cdxml(labels: list[dict], *, font_size: float = 10.0,
                      colour: str | None = None) -> str:
    """A CDXML document holding only text objects.

    Each label is ``{"x": float, "y": float, "text": str}`` in CDXML
    point coordinates. Passed to ``activeDocument.addCDXML()`` it draws
    the text on top of the existing structure without touching it.
    """
    page = []
    for i, lab in enumerate(labels):
        text = escape(str(lab["text"]))
        x, y = float(lab["x"]), float(lab["y"])
        style = f'size="{font_size}"'
        if colour is not None:
            style += f' color="{colour}"'
        page.append(
            f'<t id="{900000 + i}" p="{x:.2f} {y:.2f}" '
            f'Justification="Left" LineHeight="auto">'
            f'<s font="3" {style}>{text}</s></t>'
        )
    body = "".join(page)
    return (
        '<?xml version="1.0" encoding="UTF-8" ?>\n'
        '<!DOCTYPE CDXML SYSTEM '
        '"https://static.chemistry.revvitycloud.com/cdxml/CDXML.dtd" >\n'
        '<CDXML id="1"><page id="2">' + body + '</page></CDXML>'
    )


def annotate(cdxml: str, score_sites) -> dict:
    """Parse CDXML, score every structure in it, and return both the
    per-site numbers and a CDXML overlay that labels them.

    ``score_sites(mol)`` must return a list of
    ``{"atom": int, "group": str, "kind": str, "pka": float}``.
    """
    mols = mols_from_cdxml(cdxml)
    labels, report = [], []
    for frag_i, mol in enumerate(mols):
        reach = bond_length_points(mol) * 0.95
        try:
            sites = score_sites(mol)
        except Exception as exc:
            report.append({"fragment": frag_i, "error": str(exc), "sites": []})
            continue
        for s in sites:
            x, y = atom_point(mol, s["atom"])
            ox, oy = label_offset(mol, s["atom"], reach)
            labels.append({"x": x + ox, "y": y + oy,
                           "text": f'pKa {s["pka"]:.1f}'})
        report.append({
            "fragment": frag_i,
            "smiles": Chem.MolToSmiles(mol),
            "sites": sites,
        })
    return {"fragments": report,
            "cdxml": build_label_cdxml(labels) if labels else None,
            "n_labels": len(labels)}
