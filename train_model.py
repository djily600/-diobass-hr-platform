"""
train_model.py — Entraîne le SVM directement sur votre PC
Exécuter : python train_model.py
"""
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

# ── CHEMIN DU FICHIER EXCEL ──────────────────────────────────────────
EXCEL_PATH = "EFT_Diobass_Base_CV_Final.xlsx"

if not os.path.exists(EXCEL_PATH):
    print(f"❌ Fichier introuvable : {EXCEL_PATH}")
    print("   Copiez EFT_Diobass_Base_CV_Final.xlsx dans ce dossier.")
    exit()

print("📂 Chargement des données...")
df = pd.read_excel(EXCEL_PATH, sheet_name='Base_CV')
print(f"   {len(df)} lignes chargées")

# ── NETTOYAGE ────────────────────────────────────────────────────────
df['Permis_B']        = df['Permis_B'].str.strip().str.capitalize()
df['Experience_BTP']  = df['Experience_BTP'].str.strip().str.capitalize()
df['Famille_Poste']   = df['Famille_Poste'].str.strip()
df['Secteur_Diplome'] = df['Secteur_Diplome'].replace({'BTS': 'Autre'})
df['Niveau']          = df['Niveau'].replace({'CAP': 'Bac'})
df['Age']             = pd.to_numeric(df['Age'], errors='coerce').fillna(29).astype(int)
df['Nb_Competences']  = df['Competences'].apply(
    lambda x: len(str(x).split('|')) if pd.notna(x) else 0)

# ── FEATURES DÉRIVÉES ────────────────────────────────────────────────
df['Adequation_Secteur'] = (df['Secteur_Diplome'] == df['Famille_Poste']).astype(int)
df['Profil_Senior']      = (df['Annees_Experience'] >= 5).astype(int)
df['Profil_Qualifie']    = (df['Niveau_Num'] >= 3).astype(int)
df['Score_Composite']    = (
    df['Adequation_Secteur'] * 3 +
    (df['Experience_BTP'] == 'Oui').astype(int) * 2 +
    df['Profil_Senior'] * 2 +
    df['Profil_Qualifie'] * 1 +
    (df['Permis_B'] == 'Oui').astype(int) * 1
)

# ── ENCODAGE ────────────────────────────────────────────────────────
df['Genre']          = df['Genre'].map({'M': 1, 'F': 0})
df['Experience_BTP'] = df['Experience_BTP'].map({'Oui': 1, 'Non': 0})
df['Permis_B']       = df['Permis_B'].map({'Oui': 1, 'Non': 0})
df['Decision_Finale']= df['Decision_Finale'].map({'Retenu': 1, 'Non retenu': 0})

df = pd.get_dummies(df, columns=['Secteur_Diplome', 'Famille_Poste'],
                    drop_first=False, dtype=int)

# ── FEATURES FINALES ────────────────────────────────────────────────
FEATURES = [
    'Genre', 'Age', 'Niveau_Num', 'Annees_Experience',
    'Experience_BTP', 'Nb_Competences', 'Permis_B',
    'Adequation_Secteur', 'Profil_Senior', 'Profil_Qualifie', 'Score_Composite',
    'Secteur_Diplome_Autre', 'Secteur_Diplome_BTP', 'Secteur_Diplome_Gestion',
    'Secteur_Diplome_IT', 'Secteur_Diplome_Logistique', 'Secteur_Diplome_RH',
    'Famille_Poste_Autre', 'Famille_Poste_BTP', 'Famille_Poste_Gestion',
    'Famille_Poste_IT', 'Famille_Poste_Logistique', 'Famille_Poste_RH',
]

# Ajouter colonnes manquantes si besoin
for col in FEATURES:
    if col not in df.columns:
        df[col] = 0

X = df[FEATURES]
y = df['Decision_Finale']

print(f"   Features : {X.shape[1]} colonnes")
print(f"   Cible    : {y.value_counts().to_dict()}")

# ── STANDARDISATION ─────────────────────────────────────────────────
COLS_STD = ['Age', 'Annees_Experience', 'Nb_Competences',
            'Niveau_Num', 'Score_Composite']

scaler   = StandardScaler()
X_scaled = X.copy()
X_scaled[COLS_STD] = scaler.fit_transform(X[COLS_STD])

# ── GRIDSEARCH SVM ───────────────────────────────────────────────────
print("\n⚙️  Optimisation SVM (environ 1 minute)...")
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
gs = GridSearchCV(
    SVC(probability=True, random_state=42, class_weight='balanced'),
    {
        'C'     : [0.1, 0.5, 1, 5, 10],
        'gamma' : ['scale', 'auto', 0.01, 0.1],
        'kernel': ['rbf', 'linear'],
    },
    cv=cv, scoring='f1', n_jobs=-1, verbose=1
)
gs.fit(X_scaled, y)
best_svm = gs.best_estimator_

print(f"\n✅ Meilleurs paramètres : {gs.best_params_}")
print(f"   Meilleur CV F1      : {gs.best_score_:.4f}")

# ── ÉVALUATION RAPIDE ────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)
best_svm.fit(X_train, y_train)
y_pred = best_svm.predict(X_test)
y_prob = best_svm.predict_proba(X_test)[:, 1]

print(f"\n📊 Performances sur jeu de test :")
print(f"   Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"   F1-Score : {f1_score(y_test, y_pred):.4f}")
print(f"   AUC-ROC  : {roc_auc_score(y_test, y_prob):.4f}")

# ── RÉENTRAÎNER SUR TOUT LE DATASET ─────────────────────────────────
best_svm.fit(X_scaled, y)

# ── SAUVEGARDE ───────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)
joblib.dump(best_svm, "models/svm.pkl")
joblib.dump(scaler,   "models/scaler.pkl")

print(f"\n✅ models/svm.pkl    sauvegardé")
print(f"✅ models/scaler.pkl sauvegardé")
print(f"\n🚀 Lancez maintenant : python app.py")
