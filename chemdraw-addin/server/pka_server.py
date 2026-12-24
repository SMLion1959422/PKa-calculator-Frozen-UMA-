#!/usr/bin/env python3
"""
pka_server - localhost HTTP bridge between ChemDraw and the GPU-free
umapka site model.

ChemDraw add-ins are HTML/JS running in an embedded browser, so they
cannot import Python. This serves the predictor on 127.0.0.1 and the
add-in talks to it with fetch().

Run:
    python chemdraw-addin/server/pka_server.py \
        --model models/model_rdkit_site_v1.pkl

Endpoints
---------
GET  /health              -> {"ok": true, "model": ..., "n_train": ...}
POST /annotate            -> score a CDXML document
       {"cdxml": "<CDXML...>", "macro": false, "pH": 7.4}
     returns per-fragment sites plus a CDXML text overlay to hand
     straight to activeDocument.addCDXML()
POST /sites               -> score a SMILES string
       {"smiles": "CC(=O)O", "macro": false, "pH": 7.4}

Security
--------
Binds to 127.0.0.1 only, so nothing outside this machine can reach it.
The add-in's webview origin is not predictable, so CORS is open by
default; that means a web page you visit while the server is running
could also POST a structure to it and read the prediction back. Nothing
else is exposed (no file access, no shell), but if you care, pass
--token XYZ and enter the same token in the add-in's Server box.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Make the umapka package importable when the server is run straight out
# of a repository checkout, without `pip install -e .`.
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
if os.path.isdir(os.path.join(_REPO, "umapka")) and _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from rdkit import Chem, RDLogger  # noqa: E402

import cdxml_label  # noqa: E402
from pka_model import PkaService  # noqa: E402

RDLogger.DisableLog("rdApp.*")

MAX_BODY = 8 * 1024 * 1024  # a big ChemDraw page is still well under this


class Handler(BaseHTTPRequestHandler):
    service: PkaService = None       # set in main()
    token: str | None = None
    server_version = "umapka-chemdraw/1.0"

    # -- plumbing ------------------------------------------------------
    def log_message(self, fmt, *args):
        sys.stderr.write("  %s - %s\n" % (self.address_string(), fmt % args))

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Pka-Token")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _reply(self, code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def _authorised(self) -> bool:
        if not self.token:
            return True
        return self.headers.get("X-Pka-Token") == self.token

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        if n > MAX_BODY:
            raise ValueError("request body too large")
        return json.loads(self.rfile.read(n).decode("utf-8"))

    # -- routes --------------------------------------------------------
    def do_GET(self):
        if self.path.split("?")[0] != "/health":
            return self._reply(404, {"error": "not found"})
        info = self.service.describe()
        return self._reply(200, {"ok": True, **info})

    def do_POST(self):
        route = self.path.split("?")[0]
        if not self._authorised():
            return self._reply(401, {"error": "bad or missing X-Pka-Token"})
        try:
            data = self._body()
        except Exception as exc:
            return self._reply(400, {"error": f"bad request body: {exc}"})

        try:
            if route == "/annotate":
                return self._reply(200, self._annotate(data))
            if route == "/sites":
                return self._reply(200, self._sites(data))
            return self._reply(404, {"error": "not found"})
        except ValueError as exc:
            return self._reply(400, {"error": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            return self._reply(500, {"error": f"{type(exc).__name__}: {exc}"})

    # -- handlers ------------------------------------------------------
    def _annotate(self, data: dict) -> dict:
        cdxml = data.get("cdxml")
        if not cdxml or not isinstance(cdxml, str):
            raise ValueError("expected a 'cdxml' string")
        want_macro = bool(data.get("macro"))
        pH = float(data.get("pH", 7.4))

        mols = cdxml_label.mols_from_cdxml(cdxml)
        fragments, labels = [], []
        for i, mol in enumerate(mols):
            entry = {"fragment": i, "smiles": Chem.MolToSmiles(mol)}
            try:
                sites = self.service.score_sites(mol)
            except Exception as exc:
                entry["error"] = str(exc)
                entry["sites"] = []
                fragments.append(entry)
                continue
            entry["sites"] = sites

            shown = {s["atom"]: s["pka"] for s in sites}
            if want_macro:
                try:
                    macro = self.service.macro(mol, pH=pH)
                except Exception as exc:
                    macro = None
                    entry["macro_error"] = str(exc)
                if macro:
                    entry["macro"] = {
                        "macro_pKas": [round(float(v), 2) for v in macro["macro_pKas"]],
                        "isoelectric_point": (
                            round(float(macro["isoelectric_point"]), 2)
                            if macro.get("isoelectric_point") is not None else None),
                        "net_charge": round(float(macro["net_charge"]), 2),
                        "pH": pH,
                    }
                    for st in macro["sites"]:
                        da, ap = st.get("drawing_atom"), st.get("pKa_apparent")
                        if da is not None and ap is not None:
                            shown[da] = round(float(ap), 2)

            reach = cdxml_label.bond_length_points(mol) * 0.95
            for atom, value in shown.items():
                x, y = cdxml_label.atom_point(mol, atom)
                ox, oy = cdxml_label.label_offset(mol, atom, reach)
                labels.append({"x": x + ox, "y": y + oy,
                               "text": f"pKa {value:.1f}"})
            fragments.append(entry)

        return {
            "fragments": fragments,
            "label_cdxml": cdxml_label.build_label_cdxml(labels) if labels else None,
            "n_labels": len(labels),
            "mode": "macro" if want_macro else "micro",
        }

    def _sites(self, data: dict) -> dict:
        smiles = data.get("smiles")
        if not smiles or not isinstance(smiles, str):
            raise ValueError("expected a 'smiles' string")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"could not parse SMILES: {smiles}")
        out = {"smiles": Chem.MolToSmiles(mol),
               "sites": self.service.score_sites(mol)}
        if data.get("macro"):
            macro = self.service.macro(mol, pH=float(data.get("pH", 7.4)))
            if macro:
                out["macro"] = {
                    "macro_pKas": [round(float(v), 2) for v in macro["macro_pKas"]],
                    "isoelectric_point": (
                        round(float(macro["isoelectric_point"]), 2)
                        if macro.get("isoelectric_point") is not None else None),
                }
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/model_rdkit_site_v1.pkl",
                    help="RDKitSitePredictor pickle (default: %(default)s)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address; leave as 127.0.0.1 unless you know why")
    ap.add_argument("--token", default=None,
                    help="require this value in the X-Pka-Token header")
    args = ap.parse_args()

    model = args.model
    if not os.path.isabs(model):
        here = os.path.join(_REPO, model)
        model = here if os.path.exists(here) else model
    if not os.path.exists(model):
        sys.exit(f"model not found: {model}\n"
                 f"Train it first:\n"
                 f"  python chemdraw-addin/server/train_rdkit_site.py "
                 f"<Machine-learning-meets-pKa/datasets> {args.model}")

    print(f"loading {model} ...", flush=True)
    Handler.service = PkaService(model)
    Handler.token = args.token
    info = Handler.service.describe()
    print(f"  model trained on {info['n_train']} annotated sites; "
          f"trusted window pKa {info['scope']['low']}-{info['scope']['high']}")

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"listening on http://{args.host}:{args.port}  "
          f"({'token required' if args.token else 'no token'})")
    print("point the ChemDraw add-in at that address; Ctrl-C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
        srv.shutdown()


if __name__ == "__main__":
    main()
