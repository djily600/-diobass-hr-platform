"""
ai_engine.py — Moteur IA EFT Diobass
Extraction PDF genérique → Features → SVM → Top 10
"""

import os, re, joblib
import numpy as np
import pandas as pd
import pdfplumber

# ════════════════════════════════════════════════════════════════════
# CONFIGURATION — adaptez ici sans toucher au reste du code
# ════════════════════════════════════════════════════════════════════

POSTES_PAR_FAMILLE = {
    "BTP"        : ["Chef de chantier","Conducteur de travaux","Ingénieur Génie Civil",
                    "Topographe","Technicien BTP","Architecte","Chef de projet BTP"],
    "Gestion"    : ["Comptable","Directeur Financier","Contrôleur de Gestion",
                    "Auditeur","Assistant Administratif","Responsable Administratif et Financier"],
    "IT"         : ["Développeur Web","Développeur Mobile","Administrateur Réseau",
                    "Data Analyst","Data Scientist","Technicien Informatique","Chef de Projet SI"],
    "RH"         : ["Responsable RH","Assistant RH","Chargé de Recrutement",
                    "Gestionnaire de Paie","Chargé de Formation","DRH"],
    "Logistique" : ["Responsable Logistique","Magasinier","Agent de Transport",
                    "Supply Chain Manager","Responsable Stock","Chauffeur","Livreur"],
    "Commercial" : ["Commercial Terrain","Responsable Commercial","Agent de Vente",
                    "Chargé de Clientèle","Représentant Commercial"],
    "Autre"      : ["Assistant de Direction","Agent de Sécurité","Réceptionniste",
                    "Technicien de Maintenance","Autre poste"],
}

# Critères OBLIGATOIRES par famille
# permis=True     → permis B exigé (BTP, Logistique, Commercial...)
# exp_min=N       → N années d'expérience minimum
# niveau_min=N    → niveau diplôme minimum (1=Bac 2=Bac+2 3=Bac+3 5=Bac+5)
CRITERES_PAR_FAMILLE = {
    "BTP"        : {"permis": True,  "exp_min": 2, "niveau_min": 2},
    "Logistique" : {"permis": True,  "exp_min": 1, "niveau_min": 1},
    "Commercial" : {"permis": True,  "exp_min": 1, "niveau_min": 1},
    "Gestion"    : {"permis": False, "exp_min": 0, "niveau_min": 2},
    "IT"         : {"permis": False, "exp_min": 0, "niveau_min": 2},
    "RH"         : {"permis": False, "exp_min": 0, "niveau_min": 2},
    "Autre"      : {"permis": False, "exp_min": 0, "niveau_min": 1},
}

# Mots-clés par secteur — génériques et extensibles
MOTS_CLES = {
    "BTP"        : ["génie civil","btp","construction","chantier","architecture",
                    "topographie","bâtiment","travaux","béton","maçonnerie",
                    "terrassement","assainissement","voirie","ouvrage"],
    "Gestion"    : ["comptabilité","finance","gestion","management","économie",
                    "audit","contrôle de gestion","bilan","rapprochement","sage",
                    "analytique","fiscalité","trésorerie","raf","daf"],
    "IT"         : ["informatique","développement","software","réseaux","web",
                    "mobile","programmation","cybersécurité","data","cloud",
                    "base de données","système d'information"],
    "RH"         : ["ressources humaines","recrutement","formation","paie",
                    "administration du personnel","gpec","talent","sirh"],
    "Logistique" : ["logistique","supply chain","transport","magasin","stock",
                    "approvisionnement","entreposage","livraison","fret"],
    "Commercial" : ["commercial","vente","marketing","client","prospection",
                    "négociation","portefeuille client","business development"],
}

# Diplômes → secteur prioritaire (règle absolue, avant les mots-clés)
DIPLOMES_PRIORITAIRES = {
    "Gestion"    : ["miage","gestion informatisée","gestion informatisee",
                    "gestion administrative","comptabilité et gestion",
                    "management","sciences de gestion","economie et gestion",
                    "méthodes informatiques appliquées"],
    "BTP"        : ["génie civil","ingénierie civile","architecture",
                    "topographie","bâtiment et travaux publics"],
    "RH"         : ["ressources humaines","gestion des ressources humaines",
                    "psychologie du travail","droit social"],
    "IT"         : ["informatique","systèmes d'information","réseaux et télécoms",
                    "génie logiciel","data science","intelligence artificielle"],
    "Logistique" : ["logistique","supply chain management","transport et logistique"],
    "Commercial" : ["marketing","commerce","technique de vente","muc","nrc"],
}

# Mapping secteurs/familles vers les 6 classes du SVM entraîné
SVM_MAP      = {"BTP":"BTP","Gestion":"Gestion","IT":"IT",
                "RH":"RH","Logistique":"Logistique","Commercial":"Autre","Autre":"Autre"}
SVM_6CLASSES = ['Autre','BTP','Gestion','IT','Logistique','RH']
COLS_STD     = ['Age','Annees_Experience','Nb_Competences','Niveau_Num','Score_Composite']

# ── Chargement modèle ────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
try:
    MODEL  = joblib.load(os.path.join(BASE_DIR,"models","svm.pkl"))
    SCALER = joblib.load(os.path.join(BASE_DIR,"models","scaler.pkl"))
    print("✅ Modèle SVM chargé")
except FileNotFoundError:
    MODEL = SCALER = None
    print("⚠️  SVM introuvable → scoring de secours")


# ════════════════════════════════════════════════════════════════════
# EXTRACTION PDF
# ════════════════════════════════════════════════════════════════════

def extract_text(path):
    text = ""
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t: text += t + "\n"
    except Exception as e:
        print(f"⚠️  PDF illisible {os.path.basename(path)}: {e}")
    return text


# ════════════════════════════════════════════════════════════════════
# DÉTECTION FEATURES — toutes génériques
# ════════════════════════════════════════════════════════════════════

def detect_niveau(text):
    t = text.lower()
    if any(k in t for k in ["master","bac+5","bac +5","ingénieur","ingenieur",
                              "mba","dess","dea","miage","m2 ","m1 ",
                              "master 2","master 1","diplôme d'ingénieur"]):
        return "Bac+5", 5, True
    elif any(k in t for k in ["licence","bac+3","bac +3","bachelor","l3","l2",
                                "licence professionnelle"]):
        return "Bac+3", 3, True
    elif any(k in t for k in ["bts","dut","bac+2","bac +2","deug","hnd","deust"]):
        return "Bac+2", 2, True
    elif any(k in t for k in ["baccalauréat","bac ","terminale","cap ","bepc","bfem"]):
        return "Bac", 1, True
    return "Bac+2", 2, False


def detect_secteur(text):
    t = text.lower()
    # Règle 1 — diplôme prioritaire
    for secteur, diplomes in DIPLOMES_PRIORITAIRES.items():
        for d in diplomes:
            if d in t:
                return secteur, True
    # Règle 2 — score mots-clés
    scores = {s: sum(1 for m in mots if m in t) for s, mots in MOTS_CLES.items()}
    if not any(scores.values()):
        return "Autre", False
    best = max(scores, key=scores.get)
    return best, scores[best] >= 2


def detect_experience(text):
    t = text.lower()
    # Patterns explicites uniquement
    for p in [r"(\d+)\s+ans?\s+d['\u2019\u2018]exp[eé]rience",
              r"exp[eé]rience\s+(?:professionnelle\s+)?de\s+(\d+)\s+ans?",
              r"(\d+)\s+ans?\s+d['\u2019\u2018]anciennet[eé]",
              r"plus\s+de\s+(\d+)\s+ans?\s+d['\u2019\u2018]"]:
        vals = [int(m) for m in re.findall(p, t) if 0 < int(m) < 40]
        if vals: return max(vals), True
    # Mois explicites (stages)
    mois = [int(m) for m in re.findall(r"(\d+)\s+mois", t) if 0 < int(m) < 36]
    if mois: return round(sum(mois)/12, 1), False
    # Intervalles dans section expérience uniquement
    idx = t.find("expérience")
    if idx > 0:
        section = t[idx:idx+800]
        intervals = re.findall(r'\b(20\d{2}|19\d{2})\s*[-\u2013]\s*(20\d{2}|19\d{2})\b', section)
        if intervals:
            total = sum(max(0, int(e)-int(s)) for s,e in intervals)
            return min(total, 35), False
    return 0, False


def detect_exp_domaine(text, famille):
    t = text.lower()
    mots = MOTS_CLES.get(famille, [])
    found = sum(1 for m in mots if m in t)
    return ("Oui", True) if found >= 2 else ("Non", found == 0)


def detect_permis(text):
    t = text.lower()
    found = any(k in t for k in ["permis b","permis de conduire","titulaire du permis",
                                  "permis catégorie b","permis a","permis c",
                                  "permis poids lourd","permis valide"])
    return ("Oui" if found else "Non"), True


def detect_genre(text):
    t = text.lower()
    f = sum(1 for m in ["madame","mme","elle ","née ","directrice","ingénieure","assistante"] if m in t)
    m = sum(1 for k in ["monsieur","m. ","mr ","né ","directeur","ingénieur ","assistant "] if k in t)
    return ("F",0,True) if f > m else ("M",1,m>0)


def detect_age(text):
    t = text.lower()
    m = re.search(r"né[e]?\s+(?:le\s+\d+\s+\w+\s+)?(\d{4})", t)
    if m:
        a = int(m.group(1))
        if 1965 < a < 2007: return 2025-a, True
    m = re.search(r"\b([2-5][0-9])\s+ans\b", t)
    if m:
        a = int(m.group(1))
        if 18 < a < 65: return a, True
    return 29, False


def detect_nb_comp(text):
    t = text.lower()
    sections = re.findall(
        r"(?:compétences?|skills?|outils?|competences?)[^\n]*\n(.*?)(?:\n\n|\Z)",
        t, re.DOTALL)
    if sections:
        items = [i.strip() for i in re.split(r"[|,;\n•·\-–▪►]", sections[0])
                 if 2 < len(i.strip()) < 60]
        if items: return min(len(items), 8), True
    all_mots = set(m for mots in MOTS_CLES.values() for m in mots)
    found = sum(1 for k in all_mots if k in t)
    return min(max(found,1), 8), found >= 2


def compute_confidence(flags):
    poids = {"niveau":25,"secteur":20,"experience":20,
             "exp_domaine":15,"permis":10,"genre":5,"age":5}
    return sum(poids[k] for k in poids if flags.get(k, False))


# ════════════════════════════════════════════════════════════════════
# VÉRIFICATION CRITÈRES OBLIGATOIRES
# ════════════════════════════════════════════════════════════════════

def verifier_criteres(data, famille):
    criteres = CRITERES_PAR_FAMILLE.get(famille, CRITERES_PAR_FAMILLE["Autre"])
    alertes  = []
    niv_labels = {1:"Bac",2:"Bac+2",3:"Bac+3",5:"Bac+5"}

    if criteres["permis"] and data["permis"] != "Oui":
        alertes.append({"type":"danger",
                        "message":"⚠️ Permis B exigé — non mentionné dans le CV"})

    if criteres["exp_min"] > 0 and data["experience"] < criteres["exp_min"]:
        alertes.append({"type":"warning",
                        "message":f"⚠️ {criteres['exp_min']} an(s) d'expérience exigés — "
                                  f"{data['experience']} détecté(s)"})

    if criteres["niveau_min"] > 0 and data["niveau_num"] < criteres["niveau_min"]:
        alertes.append({"type":"warning",
                        "message":f"⚠️ Niveau {niv_labels.get(criteres['niveau_min'])} "
                                  f"exigé — {data['niveau_str']} détecté"})
    return alertes


# ════════════════════════════════════════════════════════════════════
# VECTEUR FEATURES POUR SVM
# ════════════════════════════════════════════════════════════════════

def build_feature_vector(data, famille):
    fs = SVM_MAP.get(famille, "Autre")
    ss = SVM_MAP.get(data["secteur"], "Autre")

    adequation      = 1 if ss == fs else 0
    profil_senior   = 1 if data["experience"] >= 5 else 0
    profil_qualifie = 1 if data["niveau_num"] >= 3 else 0
    exp_dom_num     = 1 if data["exp_domaine"] == "Oui" else 0
    permis_num      = 1 if data["permis"] == "Oui" else 0
    score_composite = adequation*3 + exp_dom_num*2 + profil_senior*2 + profil_qualifie + permis_num

    return {
        'Genre'             : data["genre_num"],
        'Age'               : data["age"],
        'Niveau_Num'        : data["niveau_num"],
        'Annees_Experience' : data["experience"],
        'Experience_BTP'    : exp_dom_num,
        'Nb_Competences'    : data["nb_comp"],
        'Permis_B'          : permis_num,
        'Adequation_Secteur': adequation,
        'Profil_Senior'     : profil_senior,
        'Profil_Qualifie'   : profil_qualifie,
        'Score_Composite'   : score_composite,
        **{f'Secteur_Diplome_{s}': int(s==ss) for s in SVM_6CLASSES},
        **{f'Famille_Poste_{f}':   int(f==fs) for f in SVM_6CLASSES},
    }


# ════════════════════════════════════════════════════════════════════
# SCORING
# ════════════════════════════════════════════════════════════════════

def score_svm(feature_row):
    if not MODEL or not SCALER: return None
    try:
        df = pd.DataFrame([feature_row])
        df[COLS_STD] = SCALER.transform(df[COLS_STD])
        return round(MODEL.predict_proba(df)[0][1]*100, 1)
    except Exception as e:
        print(f"⚠️  SVM error: {e}")
        return None


def score_fallback(data, famille):
    score = 0
    if data["secteur"] == famille  : score += 35
    if data["exp_domaine"] == "Oui": score += 20
    niv = {"Bac":5,"Bac+2":10,"Bac+3":15,"Bac+5":20}
    score += niv.get(data["niveau_str"], 10)
    score += min(data["experience"], 15) * 1.0
    criteres = CRITERES_PAR_FAMILLE.get(famille, {})
    if criteres.get("permis") and data["permis"] == "Oui": score += 15
    elif not criteres.get("permis") and data["permis"] == "Oui": score += 5
    score += data["nb_comp"] * 1.0
    return round(min(score, 100), 1)


# ════════════════════════════════════════════════════════════════════
# FONCTIONS PRINCIPALES
# ════════════════════════════════════════════════════════════════════

def extract_all_cvs(cv_paths, famille_poste):
    results = []
    for path in cv_paths:
        text = extract_text(path)
        name = os.path.splitext(os.path.basename(path))[0]
        if not text.strip():
            print(f"  ⚠️  CV illisible ignoré : {name}")
            continue

        niv_str, niv_num, c_niv   = detect_niveau(text)
        secteur,          c_sect  = detect_secteur(text)
        experience,       c_exp   = detect_experience(text)
        exp_dom,          c_expd  = detect_exp_domaine(text, famille_poste)
        permis,           c_perm  = detect_permis(text)
        g_str, g_num,     c_genre = detect_genre(text)
        age,              c_age   = detect_age(text)
        nb_comp,          c_comp  = detect_nb_comp(text)

        conf = compute_confidence({"niveau":c_niv,"secteur":c_sect,"experience":c_exp,
                                   "exp_domaine":c_expd,"permis":c_perm,"genre":c_genre,"age":c_age})
        data = {
            "name":name, "path":path,
            "niveau_str":niv_str, "niveau_num":niv_num,
            "secteur":secteur, "experience":experience,
            "exp_domaine":exp_dom, "permis":permis,
            "genre_str":g_str, "genre_num":g_num,
            "age":age, "nb_comp":nb_comp,
            "confiance":conf, "conf_flags":{},
        }
        results.append(data)
        s = "🟢" if conf >= 70 else "🟠"
        print(f"  {s} {name:35s} → {conf}% conf | {secteur} | {experience}ans | permis:{permis}")
    return results


def score_all_candidates(candidates_data, famille_poste):
    results = []
    for data in candidates_data:
        fv      = build_feature_vector(data, famille_poste)
        sv      = score_svm(fv)
        score   = sv if sv is not None else score_fallback(data, famille_poste)
        model_u = "SVM" if sv is not None else "Fallback"
        alertes = verifier_criteres(data, famille_poste)

        # Pénalité si critère obligatoire non rempli
        criteres = CRITERES_PAR_FAMILLE.get(famille_poste, {})
        if criteres.get("permis") and data["permis"] != "Oui":
            score = round(score * 0.5, 1)

        results.append({**data, "score":score, "model_used":model_u, "alertes":alertes})

    results.sort(key=lambda x: x["score"], reverse=True)
    top10 = results[:10]

    print(f"\n{'='*60}\nTOP 10 — {famille_poste}")
    for i,r in enumerate(top10,1):
        a = " ⚠️" if r["alertes"] else ""
        print(f"  {i:2}. {r['name']:35s} → {r['score']:5.1f}% ({r['model_used']}){a}")
    print(f"{'='*60}\n")
    return top10
