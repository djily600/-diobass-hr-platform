"""
app.py — Application Flask EFT Diobass HR Intelligence
Flux : Upload CVs → Extraction → Correction → Scoring SVM → Résultats
"""

import os
import json
from flask import Flask, render_template, request, redirect, url_for, session, flash
from ai_engine import (
    extract_all_cvs, score_all_candidates,
    POSTES_PAR_FAMILLE, CRITERES_PAR_FAMILLE
)
ALL_FAMILLES = sorted(POSTES_PAR_FAMILLE.keys())

app = Flask(__name__)
app.secret_key = "eft_diobass_rh_2026_secure"

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ── HELPERS ──────────────────────────────────────────────────────────

def allowed_pdf(filename):
    return filename.lower().endswith(".pdf")

def secure_name(filename):
    base = os.path.basename(filename)
    return "".join(c for c in base if c.isalnum() or c in "._- ")


# ════════════════════════════════════════════════════════════════════
# ROUTES
# ════════════════════════════════════════════════════════════════════

@app.route("/")
def home():
    return render_template("index.html")


# ── ÉTAPE 1 : Upload ─────────────────────────────────────────────────
@app.route("/upload")
def upload():
    return render_template("upload.html",
                           familles=ALL_FAMILLES,
                           postes=POSTES_PAR_FAMILLE)


# ── ÉTAPE 2 : Extraction + page de correction ────────────────────────
@app.route("/extract", methods=["POST"])
def extract():

    # Récupération du poste
    famille = request.form.get("famille_poste", "BTP")
    poste   = request.form.get("poste_exact", "")

    # Récupération des CV
    cv_files = request.files.getlist("cv_files")
    cv_valides = [f for f in cv_files
                  if f and f.filename and allowed_pdf(f.filename)]

    if not cv_valides:
        flash("❌ Aucun fichier PDF valide.")
        return redirect(url_for("upload"))

    # Nettoyage des anciens CV avant nouvelle analyse
    for f in os.listdir(UPLOAD_FOLDER):
        try:
            os.remove(os.path.join(UPLOAD_FOLDER, f))
        except Exception:
            pass

    # Sauvegarde
    cv_paths = []
    for cv in cv_valides:
        name = secure_name(cv.filename)
        path = os.path.join(UPLOAD_FOLDER, name)
        cv.save(path)
        cv_paths.append(path)

    print(f"\n📋 Poste : {poste} ({famille}) — {len(cv_paths)} CV")

    # Extraction automatique
    candidates = extract_all_cvs(cv_paths, famille)

    # Stocker en session (sérialisé sans les chemins)
    session["famille"]    = famille
    session["poste"]      = poste
    session["candidates"] = json.dumps([
        {k: v for k, v in c.items()
         if k not in ("conf_flags", "path")}
        for c in candidates
    ])
    session["cv_paths"] = json.dumps(cv_paths)

    return render_template("review.html",
                           candidates=candidates,
                           famille=famille,
                           poste=poste,
                           familles=ALL_FAMILLES,
                           postes=POSTES_PAR_FAMILLE)


# ── ÉTAPE 3 : Scoring après correction ───────────────────────────────
@app.route("/score", methods=["POST"])
def score():

    famille    = session.get("famille", "BTP")
    poste      = session.get("poste", "")
    candidates = json.loads(session.get("candidates", "[]"))
    cv_paths   = json.loads(session.get("cv_paths",   "[]"))

    # Appliquer les corrections du formulaire
    for i, cand in enumerate(candidates):
        prefix = f"cand_{i}_"

        niv_map = {"Bac":1, "Bac+2":2, "Bac+3":3, "Bac+5":5}
        niveau_str = request.form.get(f"{prefix}niveau", cand["niveau_str"])
        cand["niveau_str"] = niveau_str
        cand["niveau_num"] = niv_map.get(niveau_str, 2)

        cand["secteur"]    = request.form.get(f"{prefix}secteur",    cand["secteur"])
        cand["exp_domaine"] = request.form.get(f"{prefix}exp_domaine", cand.get("exp_domaine", "Non"))
        cand["permis"]     = request.form.get(f"{prefix}permis",     cand["permis"])

        exp = request.form.get(f"{prefix}experience", str(cand["experience"]))
        try:
            cand["experience"] = int(exp)
        except ValueError:
            pass

    # Scoring SVM
    results = score_all_candidates(candidates, famille)

    # NE PAS supprimer les fichiers — le RH doit pouvoir les télécharger
    # Ils seront supprimés lors de la prochaine analyse (nettoyage auto)

    # Associer le chemin du PDF à chaque résultat
    path_map = {os.path.splitext(os.path.basename(p))[0]: p for p in cv_paths}
    for r in results:
        r["pdf_path"] = path_map.get(r["name"], "")
        r["pdf_url"]  = f"/download/{os.path.basename(r['pdf_path'])}" if r["pdf_path"] else ""

    return render_template("results.html",
                           results=results,
                           famille=famille,
                           poste=poste)


@app.route("/download/<filename>")
def download_cv(filename):
    from flask import send_from_directory
    safe = "".join(c for c in filename if c.isalnum() or c in "._- ")
    return send_from_directory(UPLOAD_FOLDER, safe, as_attachment=True)


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)