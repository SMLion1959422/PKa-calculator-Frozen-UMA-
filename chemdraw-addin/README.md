# pKa Predictor for ChemDraw

A ChemDraw add-in that predicts pKa for whatever you have drawn, using the
GPU-free RDKit site model from this repository. Select a structure, press
**Predict**, and optionally write the values back onto the drawing as
ChemDraw text.

No UMA weights, no HuggingFace account, no GPU. It runs on a laptop in
milliseconds per molecule.

---

## Why the RDKit model and not UMA

The UMA-embedding models in `models/` need gated `facebook/UMA` weights and
a GPU. On the two held-out external sets the RDKit-only site model is not a
compromise:

| External set | RDKit site model (this add-in) | UMA `model_core_v2` |
|---|---|---|
| Novartis (n = 280), automatic site | **1.077** | 1.170 |
| AvLiLuMoVe (n = 123), automatic site | **0.529** | 0.696 |

MAE in pKa units, automatic site selection, no annotation used at test time.
Reproduce with `server/train_rdkit_site.py` (it prints this table).

---

## Install

### 1. Dependencies

```bash
pip install rdkit lightgbm scikit-learn numpy pandas joblib
```

### 2. Train the model

The weights are not checked in — they are built from the MIT-licensed
Baltruschat & Czodrowski compilation.

```bash
git clone https://github.com/czodrowskilab/Machine-learning-meets-pKa
```

```bash
python chemdraw-addin/server/train_rdkit_site.py \
    Machine-learning-meets-pKa/datasets \
    models/model_rdkit_site_v1.pkl
```

Takes about 10 seconds and prints the accuracy table above.

### 3. Start the server

```bash
python chemdraw-addin/server/pka_server.py --model models/model_rdkit_site_v1.pkl
```

Leave it running while you use ChemDraw. It binds to `127.0.0.1:8765`.

### 4. Install the add-in

```bash
./chemdraw-addin/build_addin.sh
```

Then in ChemDraw: **Add-ins → Add-in Manager… → Install**, and pick
`chemdraw-addin/pKa-Predictor-umapka.chemdrawaddin`. Open it from the
**Add-ins** menu.

Requires ChemDraw 17.1 or later; not every ChemDraw tier supports add-ins.

---

## Using it

- **Predict** — scores every titratable site in the selection (or the whole
  page if nothing is selected). Each row is one site: element, group, acid or
  base, and predicted pKa. A `!` marks a value outside the validated 2–12
  window.
- **Label structure** — writes `pKa x.x` next to each site as a ChemDraw text
  object, about one bond length away from the atom, pushed away from its
  neighbours. These are ordinary text objects: move, restyle or delete them
  like anything else you drew. Pressing it twice adds a second set, so undo
  (Ctrl/Cmd-Z) rather than re-labelling.
- **couple sites** — switches from independent micro-pKa to the
  thermodynamic microstate layer (`umapka.microstates`): macroscopic pKas,
  isoelectric point and net charge at the chosen pH. Labels then show each
  site's *apparent* pKa instead of its intrinsic one.

### Scope

Validated for monoprotic acids and bases, pKa 2–12. Second ionizations,
values below 2 or above 12, and zwitterions are extrapolations. The coupled
mode gets the isoelectric point of glycine about right (6.19 vs 6.06
experimental) but spreads the two macro pKas too wide (1.04 / 11.34 vs
2.35 / 9.78), so treat coupled macro values as qualitative.

Research use. Not for safety or regulatory decisions.

---

## How it works

ChemDraw add-ins are HTML and JavaScript in an embedded browser, so they
cannot import Python. The add-in therefore talks to a small local server.

```
ChemDraw  --selection.getCDXML()-->  add-in  --HTTP-->  pka_server.py
          <--activeDocument.addCDXML()--        <--      RDKit + LightGBM
```

Only documented API is used: `selection.isEmpty/getCDXML/onChange`,
`activeDocument.getCDXML/addCDXML`, and `window.resizeTo`
(see `Documentation/ChemDraw JavaScript API Reference Guide.pdf` in
[Revvity/ChemDraw-AddIns](https://github.com/Revvity/ChemDraw-AddIns)).

Labels are positioned by coordinate, not by CDXML node id: RDKit's CDXML
parser scales point coordinates by 65536 and negates y, and `cdxml_label.py`
inverts both. That keeps placement correct even when RDKit reorders or skips
nodes. Apparent pKas from the microstate layer are mapped back onto the
drawn atoms through RDKit's `_smilesAtomOutputOrder`, since `build_model`
re-parses a canonical SMILES and renumbers everything.

### Files

| File | What |
|---|---|
| `addin/chemdraw-addin-metadata.json` | add-in manifest |
| `addin/main.html`, `addin/pka-addin.js` | the panel; no external dependencies |
| `server/pka_server.py` | localhost JSON API |
| `server/pka_model.py` | site scoring + microstate coupling |
| `server/cdxml_label.py` | CDXML in, text-object overlay out |
| `server/train_rdkit_site.py` | trains and evaluates the model |

### Server options

```
--model PATH   model pickle (default models/model_rdkit_site_v1.pkl)
--port N       default 8765
--token XYZ    require X-Pka-Token; enter the same value under "Server"
```

The server listens on `127.0.0.1` only, so nothing off your machine can
reach it. The add-in's webview origin is not predictable, so CORS is open:
a web page you visit while the server runs could also post a structure to it
and read the answer. Nothing else is exposed — no file access, no shell. Use
`--token` if that bothers you.

---

## Licensing

- This add-in and the umapka code: **MIT**, © Srikanth Mohan.
- Training data: Baltruschat & Czodrowski compilation, **MIT**
  (ChEMBL25 + DataWarrior; Novartis and AvLiLuMoVe held out).
- No ChemDraw code is redistributed here. The add-in uses only the public
  JavaScript API and installs through ChemDraw's own Add-in Manager. The SDK
  examples it was written against are BSD-3-Clause, © Revvity Signals
  Software.
- **No UMA weights are used or redistributed by this add-in**, so the gated
  FAIR Chemistry License does not reach it.

Not affiliated with, endorsed by, or sponsored by Revvity Signals Software,
Inc. "ChemDraw" is their trademark and is used here only to say what this
works with.
