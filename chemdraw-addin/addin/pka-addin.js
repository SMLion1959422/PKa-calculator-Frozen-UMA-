//
// pka-addin.js - ChemDraw add-in front end for the local umapka pKa server.
//
// Reads the current selection (or the whole page if nothing is selected) as
// CDXML, posts it to a localhost predictor, lists the titratable sites it
// found, and can write the predicted pKa values back onto the drawing as
// ChemDraw text objects.
//
// Uses only the documented ChemDraw JavaScript API:
//   ChemDrawAPI.activeDocument.selection.{isEmpty,getCDXML,onChange}
//   ChemDrawAPI.activeDocument.{getCDXML,addCDXML}
//   ChemDrawAPI.window.resizeTo
//
// Not affiliated with or endorsed by Revvity Signals Software, Inc.

/* global ChemDrawAPI */

(function () {
  "use strict";

  var lastOverlay = null;   // CDXML overlay from the most recent prediction
  var busy = false;

  function $(id) { return document.getElementById(id); }
  function serverURL() { return $("url").value.replace(/\/+$/, ""); }

  function setStatus(text, state) {
    $("status").textContent = text;
    $("dot").className = "dot" + (state ? " " + state : "");
  }

  function show(html, cls) {
    var out = $("out");
    out.className = "msg" + (cls ? " " + cls : "");
    out.innerHTML = html;
    fit();
  }

  function showTable(html) {
    var out = $("out");
    out.className = "";
    out.innerHTML = html;
    fit();
  }

  function fit() {
    try {
      var h = document.body.scrollHeight + 24;
      ChemDrawAPI.window.resizeTo(380, Math.max(220, Math.min(h, 700)));
    } catch (e) { /* resizing is cosmetic */ }
  }

  function esc(s) {
    return String(s).replace(/[&<>"]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c];
    });
  }

  // -- talking to the predictor ---------------------------------------
  function post(path, payload, done, fail) {
    var xhr = new XMLHttpRequest();
    xhr.open("POST", serverURL() + path, true);
    xhr.setRequestHeader("Content-Type", "application/json");
    var tok = $("token").value.trim();
    if (tok) { xhr.setRequestHeader("X-Pka-Token", tok); }
    xhr.timeout = 120000;
    xhr.onload = function () {
      var body;
      try { body = JSON.parse(xhr.responseText); }
      catch (e) { fail("server sent a reply that is not JSON"); return; }
      if (xhr.status >= 200 && xhr.status < 300) { done(body); }
      else { fail(body && body.error ? body.error : "HTTP " + xhr.status); }
    };
    xhr.onerror = function () {
      fail("cannot reach " + serverURL() + " - is pka_server.py running?");
    };
    xhr.ontimeout = function () { fail("the predictor timed out"); };
    xhr.send(JSON.stringify(payload));
  }

  function checkHealth() {
    var xhr = new XMLHttpRequest();
    xhr.open("GET", serverURL() + "/health", true);
    xhr.timeout = 8000;
    xhr.onload = function () {
      try {
        var b = JSON.parse(xhr.responseText);
        setStatus("connected - model trained on " + b.n_train + " sites", "ok");
      } catch (e) { setStatus("unexpected reply from server", "bad"); }
    };
    xhr.onerror = function () { setStatus("no server at " + serverURL(), "bad"); };
    xhr.ontimeout = function () { setStatus("server not responding", "bad"); };
    xhr.send();
  }

  // -- reading the drawing ---------------------------------------------
  function currentCDXML() {
    var doc = ChemDrawAPI.activeDocument;
    var sel = doc.selection;
    // selection.getCDXML() arrived after the first add-in API release, so
    // fall back to the whole document where it is missing.
    if (sel && typeof sel.isEmpty === "function" && !sel.isEmpty() &&
        typeof sel.getCDXML === "function") {
      try {
        var s = sel.getCDXML();
        if (s) { return { cdxml: s, scope: "selection" }; }
      } catch (e) { /* fall through to the whole document */ }
    }
    return { cdxml: doc.getCDXML(), scope: "document" };
  }

  // -- rendering ---------------------------------------------------------
  function render(result, scope) {
    var frags = result.fragments || [];
    var rows = [], macroBlocks = [], total = 0;

    frags.forEach(function (f, i) {
      if (f.error) {
        rows.push('<tr><td colspan="3" class="flag">' + esc(f.error) + "</td></tr>");
        return;
      }
      if (frags.length > 1) {
        rows.push('<tr><td colspan="3" class="grp" style="padding-top:6px">structure ' +
                  (i + 1) + ": " + esc(f.smiles) + "</td></tr>");
      }
      (f.sites || []).forEach(function (s) {
        total++;
        rows.push(
          "<tr><td>" + esc(s.element) + ' <span class="grp">' +
          esc(s.group.replace(/_/g, " ")) + "</span></td>" +
          '<td class="grp">' + esc(s.kind) + "</td>" +
          '<td class="pka">' + s.pka.toFixed(2) +
          (s.in_scope ? "" : ' <span class="flag" title="outside the validated 2-12 window">!</span>') +
          "</td></tr>"
        );
      });
      if (f.macro) {
        var m = f.macro;
        macroBlocks.push(
          '<div class="macro">' +
          (frags.length > 1 ? "<b>structure " + (i + 1) + "</b><br>" : "") +
          "coupled macro pK<sub>a</sub>: <b>" +
          m.macro_pKas.map(function (v) { return v.toFixed(2); }).join(", ") + "</b><br>" +
          (m.isoelectric_point !== null && m.isoelectric_point !== undefined
            ? "isoelectric point: <b>" + m.isoelectric_point.toFixed(2) + "</b><br>" : "") +
          "net charge at pH " + m.pH + ": <b>" + m.net_charge.toFixed(2) + "</b>" +
          "</div>"
        );
      }
      if (f.macro_error) {
        macroBlocks.push('<div class="macro flag">coupling unavailable: ' +
                         esc(f.macro_error) + "</div>");
      }
    });

    if (!total) {
      show("No titratable site was found in the " + scope +
           ".<br><span class=\"grp\">The model covers carboxylic acids, phenols, " +
           "thiols, sulfonamides, tetrazoles, imides, amines, anilines, amidines, " +
           "guanidines and pyridine-type nitrogens.</span>");
      lastOverlay = null;
      $("label").disabled = true;
      return;
    }

    showTable(
      '<table><tr><th>site</th><th>type</th><th>pK<sub>a</sub></th></tr>' +
      rows.join("") + "</table>" + macroBlocks.join("") +
      '<div class="grp" style="margin-top:6px">' + total + " site" +
      (total === 1 ? "" : "s") + " in the " + scope +
      (result.mode === "macro" ? "; labels use coupled apparent values" : "") +
      "</div>"
    );

    lastOverlay = result.label_cdxml || null;
    $("label").disabled = !lastOverlay;
  }

  // -- actions -----------------------------------------------------------
  function predict() {
    if (busy) { return; }
    var got;
    try { got = currentCDXML(); }
    catch (e) { show("Could not read the drawing: " + esc(e.message), "err"); return; }

    if (!got.cdxml || got.cdxml.indexOf("<fragment") === -1) {
      show("Nothing to predict - draw or select a structure first.");
      lastOverlay = null; $("label").disabled = true;
      return;
    }

    busy = true;
    $("refresh").disabled = true;
    show("predicting…");
    post("/annotate",
      { cdxml: got.cdxml, macro: $("macro").checked, pH: parseFloat($("ph").value) || 7.4 },
      function (res) {
        busy = false; $("refresh").disabled = false;
        setStatus("connected", "ok");
        render(res, got.scope);
      },
      function (err) {
        busy = false; $("refresh").disabled = false;
        setStatus("error", "bad");
        show(esc(err), "err");
        lastOverlay = null; $("label").disabled = true;
      });
  }

  function applyLabels() {
    if (!lastOverlay) { return; }
    try {
      ChemDrawAPI.activeDocument.addCDXML(lastOverlay);
      $("label").disabled = true;
      setStatus("labels added to the document", "ok");
    } catch (e) {
      show("ChemDraw refused the labels: " + esc(e.message), "err");
    }
  }

  // -- wiring ------------------------------------------------------------
  window.onLoadBody = function () {
    fit();
    checkHealth();

    $("refresh").onclick = predict;
    $("label").onclick = applyLabels;
    $("reconnect").onclick = function () { checkHealth(); };
    $("macro").onchange = function () { if (lastOverlay !== null) { predict(); } };

    // Re-predict when the chemist selects something else. Guarded because
    // the Selection API is only present from API 1.1 on.
    try {
      var sel = ChemDrawAPI.activeDocument.selection;
      if (sel && typeof sel.onChange === "function") {
        sel.onChange(function () {
          lastOverlay = null;
          $("label").disabled = true;
          show("Selection changed - press Predict.");
        });
      }
    } catch (e) { /* older API: the Predict button still works */ }
  };
})();
