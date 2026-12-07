"""Interface Streamlit - AssiTrack, contrôle d'assiduité (ENSA Fès).

Lancement (depuis le dossier du projet, celui qui contient pipeline.py) :
    streamlit run interface/app.py

Ce fichier ne contient QUE de l'interface : la logique (logique.py) et le moteur
(pipeline.py, reconnaissance.py, ...) sont utilisés tels quels, sans modification.
"""
import csv
import html
import os
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent      # dossier qui contient pipeline.py
sys.path.insert(0, str(RACINE))
os.chdir(RACINE)   # reconnaissance.py charge bibliotheque_*.npy depuis le dossier courant

import cv2
import numpy as np
import streamlit as st

from interface.logique import SeanceAssiduite, DeclencheurAuto, STATUT_MANUEL

DOSSIER_SORTIE = RACINE / "interface" / "sorties"
# Détection automatique du logo (png, jpg, jpeg...) dans interface/assets
# Tous les fichiers logo*.png/jpg/jpeg de interface/assets sont affichés côte à côte (ordre alphabétique)
LOGOS = sorted(p for p in (RACINE / "interface" / "assets").glob("logo*.*")
               if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
APERCU_SECONDES = 1.5
IMAGES_STABLES = 8          # ~0,5 s de visage stable devant la caméra avant de lancer le contrôle
PAUSE_APRES_CONTROLE = 3.0  # secondes d'attente avant un nouveau contrôle automatique
IMAGES_SANS_VISAGE = 15     # ~1 s sans visage pour ré-armer après une présence validée
LARGEUR_DETECTION = 320     # largeur de l'image utilisée pour la détection rapide du visage
CAMERA_INDEX = 0      # indice de la webcam (0 = caméra par défaut ; 1 pour une caméra externe)
PAGES = ["Tableau de bord", "Historique des séances"]

st.set_page_config(page_title="ENSA Fès · Contrôle d'assiduité", layout="wide")

# ------------------------------------------------------------------ style
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
/* Thème sombre inspiré de ensaf.ac.ma : navy #1e385c, violet #6354ff, texte blanc ; orange du logo */
:root {
  --navy:#1e385c; --navy-fonce:#0f1d33; --navy-clair:#2b4a78;
  --violet:#6354ff; --violet-fonce:#4a3fd1; --violet-clair:#9a90ff;
  --orange:#f28c1b; --rouge:#d62839; --vert:#2e9e5b;
  --texte:#e8edf7; --texte-doux:#b9c4d9;
  --verre:rgba(255,255,255,.06); --bord:rgba(255,255,255,.12);
}
html, body, .stApp, button, input, textarea,
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] * {
  font-family: 'Poppins', 'Segoe UI', sans-serif;
}
.stApp {
  color: var(--texte);
  background:
    radial-gradient(circle at 100% 0%, rgba(99,84,255,.30) 0, rgba(99,84,255,0) 34%),
    radial-gradient(circle at 0% 100%, rgba(99,84,255,.16) 0, rgba(99,84,255,0) 36%),
    linear-gradient(160deg, #11223c 0%, var(--navy) 55%, #172c4d 100%);
  background-attachment: fixed;
}
.stApp [data-testid="stMarkdownContainer"] p, .stApp label p, .stApp [data-testid="stWidgetLabel"] * { color: var(--texte); }
.block-container { padding-top: 3.6rem; max-width: 1180px; }
/* on cache le menu / Deploy, mais PAS le bouton qui rouvre la barre latérale */
footer, #MainMenu, [data-testid="stMainMenu"], [data-testid="stToolbarActions"],
[data-testid="stAppDeployButton"], .stDeployButton { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
  visibility: visible !important; display: flex !important; opacity: 1 !important;
  z-index: 999999; color:#fff !important;
}
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] * { color:#fff !important; }
[data-testid="stSidebarCollapseButton"] { visibility: visible !important; }
[data-testid="stSidebarCollapseButton"] * { color:#fff !important; }
/* logos : pas de fond */
[data-testid="stImage"] img { background: transparent; }

/* ---------- barre latérale ---------- */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #14263f 0%, var(--navy-fonce) 100%);
  border-right: 1px solid rgba(255,255,255,.08);
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
section[data-testid="stSidebar"] label * { color:var(--texte); }
section[data-testid="stSidebar"] h3 {
  color:#fff !important; font-size:1.05rem; font-weight:700;
  border-left:3px solid var(--violet); padding-left:.6rem; margin-top:.2rem;
}
section[data-testid="stSidebar"] [role="radiogroup"] label {
  padding:.45rem .7rem; border-radius:10px; transition:background .15s;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:rgba(255,255,255,.08); }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background:rgba(99,84,255,.35); box-shadow: inset 3px 0 0 var(--violet-clair);
}
/* « Terminer la séance » : orange du logo */
section[data-testid="stSidebar"] button[kind="primary"],
section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
  background: var(--orange) !important; box-shadow:0 4px 12px rgba(242,140,27,.3);
}

/* ---------- boutons ---------- */
button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: var(--violet) !important; border: none !important; color:#fff !important;
  font-weight: 600 !important; border-radius: 10px !important; padding: .65rem 1.4rem !important;
  box-shadow: 0 4px 16px rgba(99,84,255,.45); transition: all .15s;
}
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
  background: #7a6dff !important; box-shadow: 0 6px 20px rgba(99,84,255,.6); transform: translateY(-1px);
}
button[kind="primary"]:disabled, [data-testid="stBaseButton-primary"]:disabled { opacity:.4; box-shadow:none; transform:none; }
button[kind="secondary"], [data-testid="stBaseButton-secondary"] {
  background: transparent !important; border-radius: 10px !important; border:1px solid var(--violet-clair) !important;
  color:#d9d5ff !important; font-weight:600 !important;
}
button[kind="secondary"] *, [data-testid="stBaseButton-secondary"] * { color:#d9d5ff !important; }
button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover { background: rgba(99,84,255,.25) !important; }

/* ---------- bandeau de titre ---------- */
.bandeau {
  background: linear-gradient(135deg, rgba(99,84,255,.85) 0%, rgba(43,74,120,.95) 100%);
  border:1px solid rgba(255,255,255,.14); border-radius: 18px; padding: 1.3rem 1.6rem; margin: .8rem 0 1.2rem 0;
  box-shadow: 0 10px 28px rgba(0,0,0,.25); position:relative; overflow:hidden;
}
.bandeau::after {
  content:""; position:absolute; right:-40px; top:-60px; width:220px; height:220px; border-radius:50%;
  background: radial-gradient(circle, rgba(255,255,255,.18) 0, rgba(255,255,255,0) 70%);
}
.bandeau .titre { color:#fff; font-size:1.7rem; font-weight:700; margin:0; position:relative; z-index:1; }
.bandeau .sous-titre { color:#dfe5f3; font-size:.92rem; margin-top:.15rem; position:relative; z-index:1; }

/* ---------- logos + accueil ---------- */
.brand { display:flex; flex-direction:column; }
.brand-sub { color:#fff; font-size:.95rem; font-weight:600; line-height:1.25; }
hr.sep { border:none; border-top:1px solid rgba(255,255,255,.15); margin:.6rem 0 1rem 0; }
.hero2 {
  display:flex; flex-direction:column; align-items:center; width:100%; text-align:center;
  padding:2.2rem 1.4rem 2rem 1.4rem; border-radius:22px; position:relative; overflow:hidden;
  border:1px solid rgba(255,255,255,.14);
  background:
    radial-gradient(circle at 85% 10%, rgba(99,84,255,.55) 0, rgba(99,84,255,0) 38%),
    radial-gradient(circle at 10% 100%, rgba(99,84,255,.30) 0, rgba(99,84,255,0) 40%),
    linear-gradient(135deg, #14263f 0%, var(--navy) 55%, var(--navy-clair) 100%);
  box-shadow: 0 16px 40px rgba(0,0,0,.35);
}
.hero2 svg { width:170px; height:170px; position:relative; z-index:1; }
.hero2 h1 { color:#fff; font-size:2.1rem; font-weight:700; line-height:1.2; margin:.5rem auto .6rem auto !important;
            padding:0 !important; width:100%; text-align:center !important; position:relative; z-index:1; }
.hero2 h1 span { color: var(--violet-clair); }
.hero2 h1 a { display:none !important; }
.stApp .hero2 p { color:#c9d3e6; font-size:1rem; max-width:560px; margin:0 auto; text-align:center !important;
           position:relative; z-index:1; }
.hero2 .etapes { display:flex; gap:.6rem; flex-wrap:wrap; justify-content:center; margin-top:1.2rem; position:relative; z-index:1; }
.hero2 .etapes span { background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.22); color:#fff;
                      border-radius:999px; padding:.3rem .85rem; font-size:.82rem; }
.pied { text-align:center; color:#8fa0bd; font-size:.78rem; margin-top:1.6rem; }
.pied .trait { display:flex; align-items:center; gap:.8rem; max-width:420px; margin:0 auto .3rem auto; }
.pied .trait::before, .pied .trait::after { content:""; flex:1; border-top:1px solid rgba(255,255,255,.15); }

/* ---------- cartes (verre) ---------- */
.carte { background:var(--verre); border:1px solid var(--bord); border-top:3px solid var(--violet); border-radius:14px;
         padding:1rem 1.2rem; box-shadow: 0 6px 20px rgba(0,0,0,.18); margin-bottom: .9rem; }
.carte h4 { margin:0 0 .6rem 0; color:#fff; font-size: 1.05rem; font-weight:700; }
.vide { color:#8fa0bd; font-size:.92rem; }

/* ---------- compteurs ---------- */
.compteur { display:flex; align-items:center; gap:.8rem; border-radius:12px; padding:.55rem .9rem; border:1px solid var(--bord); }
.compteur .ic { width:38px; height:38px; border-radius:10px; display:flex; align-items:center; justify-content:center; flex-shrink:0; }
.compteur .ic svg { width:22px; height:22px; }
.compteur .n { font-size:1.25rem; font-weight:800; color:#fff; line-height:1.1; }
.compteur .l { font-size:.78rem; color:var(--texte-doux); }
.compteur.p { background:rgba(99,84,255,.18); border-color:rgba(154,144,255,.40); }
.compteur.p .ic { background:rgba(99,84,255,.40); color:#d9d5ff; }
.compteur.a { background:rgba(214,40,57,.16); border-color:rgba(214,40,57,.40); }
.compteur.a .ic { background:rgba(214,40,57,.32); color:#ffb3bb; }
.compteur.t { background:rgba(242,140,27,.16); border-color:rgba(242,140,27,.40); }
.compteur.t .ic { background:rgba(242,140,27,.32); color:#ffc87a; }

/* ---------- lignes de présence ---------- */
.liste { max-height: 250px; overflow-y: auto; }
.ligne { display:flex; justify-content:space-between; align-items:center; padding:.45rem 0;
         border-bottom:1px solid rgba(255,255,255,.08); font-size:.93rem; }
.ligne:last-child { border-bottom:none; }
.ligne .nom { font-weight:600; color:#fff; }
.ligne .heure { color: var(--texte-doux); margin-right:.6rem; font-variant-numeric: tabular-nums; }
.badge { font-size:.72rem; padding:.12rem .6rem; border-radius:999px; font-weight:600; }
.badge.auto { background:rgba(99,84,255,.35); color:#dcd8ff; }
.badge.manuel { background:rgba(242,140,27,.25); color:#ffc87a; }
.pastille { display:inline-block; padding:.28rem .75rem; margin:.18rem .25rem .18rem 0; border-radius:999px;
            background:rgba(214,40,57,.18); color:#ffb3bb; border:1px solid rgba(214,40,57,.45); font-size:.88rem; }

/* ---------- zone caméra ---------- */
.cam { background:
         radial-gradient(circle at 50% 0%, rgba(99,84,255,.30) 0, rgba(99,84,255,0) 60%),
         repeating-linear-gradient(45deg,#0c182b,#0c182b 12px,#102039 12px,#102039 24px);
       border:2px solid var(--violet); border-radius:16px; height:340px; display:flex; flex-direction:column;
       align-items:center; justify-content:center; color:#cbd5e1; text-align:center; padding:1rem;
       box-shadow: 0 8px 28px rgba(99,84,255,.30); }
.cam .i { font-size:3rem; }

.nom-present { background:rgba(46,158,91,.14); border:1px solid rgba(46,158,91,.45); border-left:5px solid var(--vert);
               border-radius:14px; padding:.9rem 1.2rem; margin:.8rem 0; text-align:center; }
.nom-present .petit { color: var(--texte-doux); font-size:.85rem; }
.nom-present .grand { color:#7be0a8; font-size:1.6rem; font-weight:700; }

/* ---------- tableau ---------- */
table.t { width:100%; border-collapse:separate; border-spacing:0; font-size:.92rem; background:var(--verre);
          border-radius:12px; overflow:hidden; border:1px solid var(--bord); box-shadow:0 6px 20px rgba(0,0,0,.18); }
table.t th { background: rgba(99,84,255,.55); color:#fff; text-align:left; padding:.6rem .8rem; font-weight:600; }
table.t td { padding:.55rem .8rem; border-bottom:1px solid rgba(255,255,255,.08); color:var(--texte); }
table.t tr:nth-child(even) td { background:rgba(255,255,255,.04); }
table.t tr:last-child td { border-bottom:none; }

/* ---------- messages (succès / erreur / avertissement / info) ---------- */
.alerte { display:flex; align-items:center; gap:.6rem; padding:.55rem .85rem; border-radius:10px; border:1px solid;
          margin:.3rem 0 .5rem 0; font-size:.8rem; font-weight:500; line-height:1.3; }
.alerte .ico { width:20px; height:20px; border-radius:50%; flex-shrink:0; display:flex; align-items:center;
               justify-content:center; font-weight:800; font-size:.7rem; color:#fff; }
.alerte .txt { color:#fff; font-size:.8rem; }
.alerte.succes { background:rgba(46,158,91,.18); border-color:rgba(46,158,91,.55); }
.alerte.succes .ico { background:#2e9e5b; }
.alerte.erreur { background:rgba(214,40,57,.20); border-color:rgba(214,40,57,.60); }
.alerte.erreur .ico { background:#d62839; }
.alerte.avertissement { background:rgba(242,140,27,.20); border-color:rgba(242,140,27,.60); }
.alerte.avertissement .ico { background:#f28c1b; }
.alerte.info { background:rgba(99,84,255,.22); border-color:rgba(154,144,255,.55); }
.alerte.info .ico { background:#6354ff; }

.mini { text-align:center; color:var(--texte-doux); font-size:.85rem; margin-top:.6rem; }
.mini b { color:#fff; font-size:1rem; }

/* ---------- liste déroulante (page Historique) ---------- */
[data-baseweb="select"] > div { background: rgba(255,255,255,.08) !important; border:1px solid var(--bord) !important; }
[data-baseweb="select"] * { color:#fff !important; }
[data-baseweb="select"] svg { fill:#fff !important; }
[data-baseweb="popover"] ul, [data-baseweb="popover"] [role="listbox"] { background:#1b2f50 !important; }
[data-baseweb="popover"] li, [data-baseweb="popover"] li * { color:#fff !important; background:transparent !important; }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] { background:rgba(99,84,255,.40) !important; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ moteur
@st.cache_resource(show_spinner="Chargement des modèles (MTCNN, FaceNet, anti-spoofing)…")
def charger_moteur():
    import pipeline                                    # charge les modèles une seule fois
    from reconnaissance import NOMS_ETUDIANTS, SEUIL_DEFAUT
    from vivacite import SEUIL_VIVACITE
    return pipeline, dict(NOMS_ETUDIANTS), SEUIL_DEFAUT, SEUIL_VIVACITE


# ------------------------------------------------------------------ caméra en direct (détection automatique)
@st.cache_resource
def detecteur_visages():
    """Détecteur OpenCV léger, utilisé UNIQUEMENT pour savoir si quelqu'un est devant la caméra.
    La vraie détection / reconnaissance reste celle de l'équipe (pipeline.controler_presence)."""
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def trouver_visages(bgr):
    """Retourne la liste des visages (x, y, largeur, hauteur) vus par la caméra."""
    detecteur = detecteur_visages()
    if detecteur.empty():                    # cascade introuvable : on utilise le MTCNN de l'équipe (plus lent)
        from PIL import Image
        boites, _ = pipeline.mtcnn.detect(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        return [] if boites is None else [(int(x1), int(y1), int(x2 - x1), int(y2 - y1)) for x1, y1, x2, y2 in boites]
    h, w = bgr.shape[:2]
    echelle = LARGEUR_DETECTION / w
    petit = cv2.resize(bgr, (LARGEUR_DETECTION, max(1, int(h * echelle))))
    gris = cv2.cvtColor(petit, cv2.COLOR_BGR2GRAY)
    boites = detecteur.detectMultiScale(gris, scaleFactor=1.2, minNeighbors=5, minSize=(40, 40))
    return [(int(x / echelle), int(y / echelle), int(bw / echelle), int(bh / echelle)) for x, y, bw, bh in boites]


def afficher_resultat(zone):
    """Résultat du dernier contrôle, affiché AU-DESSUS de la caméra."""
    dernier = st.session_state.get("dernier")
    with zone.container():
        if not dernier:
            return
        niveau, message, identifiant = dernier
        if identifiant:
            st.markdown(f"<div class='nom-present'><div class='petit'>{esc(message)}</div>"
                        f"<div class='grand'>{esc(etudiants[identifiant].title())}</div></div>",
                        unsafe_allow_html=True)
        else:
            afficher_message(niveau, message)


def activer_live():
    st.session_state["live"] = True
    st.session_state["dernier"] = None


def arreter_live():
    st.session_state["live"] = False


def boucle_live(seance, zone_resultat, zone_image, zone_statut):
    """Caméra ouverte en continu : dès qu'un seul visage reste stable devant la caméra, le contrôle
    complet de l'équipe (anti-spoofing -> vivacité -> reconnaissance) se lance tout seul.
    La boucle s'arrête quand on clique « Arrêter », « Terminer la séance » ou qu'on change de page."""
    api = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(int(camera), api)
    if not cap.isOpened():
        st.session_state["live"] = False
        st.session_state["dernier"] = ("erreur", "Impossible d'ouvrir la webcam (modifiez CAMERA_INDEX en haut de app.py).", None)
        st.rerun()
    declencheur = DeclencheurAuto(IMAGES_STABLES, PAUSE_APRES_CONTROLE, IMAGES_SANS_VISAGE)
    message_actuel = None
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                st.session_state["live"] = False
                st.session_state["dernier"] = ("erreur", "Erreur de lecture de la webcam.", None)
                st.rerun()
            boites = trouver_visages(bgr)
            affichage = bgr.copy()
            for x, y, w, h in boites:
                cv2.rectangle(affichage, (x, y), (x + w, y + h), (255, 84, 99), 3)     # violet du thème (BGR)
            zone_image.image(affichage, channels="BGR", output_format="JPEG", use_container_width=True)

            if len(boites) > 1:
                voulu = ("avertissement", "Un seul visage à la fois, s'il vous plaît.")
            elif len(boites) == 1 and declencheur.arme:
                voulu = ("info", "Visage détecté : restez face à la caméra…")
            else:
                voulu = None
            if voulu != message_actuel:               # on ne redessine le message que s'il change
                message_actuel = voulu
                if voulu:
                    alerte(voulu[0], voulu[1], zone_statut)
                else:
                    zone_statut.empty()

            if declencheur.mettre_a_jour(len(boites)):
                alerte("info", "Bougez légèrement la tête…", zone_statut)
                frames = pipeline.capturer_images(cap)                  # 3 images, comme pipeline.py
                if frames is None:
                    st.session_state["live"] = False
                    st.session_state["dernier"] = ("erreur", "Erreur de lecture de la webcam.", None)
                    st.rerun()
                alerte("info", "Analyse en cours…", zone_statut)
                sortie = pipeline.controler_presence(frames)
                niveau, message, identifiant, _ = seance.traiter_resultat(sortie)
                st.session_state["dernier"] = (niveau, message, identifiant)
                declencheur.controle_termine(reconnu=identifiant is not None)
                message_actuel = None
                zone_statut.empty()
                afficher_resultat(zone_resultat)
            time.sleep(0.02)
    finally:
        cap.release()                                  # la caméra est toujours libérée


# ------------------------------------------------------------------ petits composants HTML
def esc(x):
    return html.escape(str(x))


def alerte(niveau, message, zone=st):
    """Message coloré lisible sur le thème sombre. niveau : succes | erreur | avertissement | info."""
    icones = {"succes": "✓", "erreur": "✕", "avertissement": "!", "info": "i"}
    zone.markdown(f"<div class='alerte {niveau}'><span class='ico'>{icones[niveau]}</span>"
                  f"<span class='txt'>{esc(message)}</span></div>", unsafe_allow_html=True)


def afficher_message(niveau, message):
    alerte(niveau, message)


@st.cache_data(show_spinner=False)
def logo_sans_fond(chemin, _modif):
    """Logo prêt pour le thème sombre : fond blanc supprimé, encre bleu marine/noire passée en blanc
    (les couleurs vives du logo, orange et rouge, sont conservées). Le fichier d'origine n'est pas modifié."""
    from PIL import Image
    a = np.array(Image.open(chemin).convert("RGBA")).astype(np.float32)
    rgb, alpha = a[..., :3], a[..., 3]
    clair = (rgb.min(axis=2) > 225) | (alpha < 10)
    _, lab = cv2.connectedComponents(clair.astype(np.uint8), connectivity=4)
    bord = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    fond = np.isin(lab, bord[bord != 0])          # fond = zones claires reliées au bord de l'image
    halo = cv2.dilate(fond.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool) & ~fond
    af = np.clip((255 - rgb.min(axis=2)) / 85.0, 0.0, 1.0)      # bords lissés
    af = np.where(halo, af, np.where(fond, 0.0, 1.0)) * (alpha / 255.0)
    base = np.where(halo[..., None], (rgb - 255 * (1 - af[..., None])) / np.maximum(af[..., None], 1e-3), rgb)
    base = np.clip(base, 0, 255)
    sombre = (base.max(axis=2) < 150) & (base[..., 2] >= base[..., 0] - 10)
    base[sombre] = 255
    return Image.fromarray(np.dstack([base, af * 255]).astype(np.uint8), "RGBA")


def afficher_logos(largeur=80):
    """Affiche les logos de interface/assets (petits) suivis du texte « Contrôle d'assiduité », à gauche."""
    cols = st.columns([1] * len(LOGOS) + [max(10 - len(LOGOS), 1)], vertical_alignment="center")
    for col, chemin in zip(cols, LOGOS):
        col.image(logo_sans_fond(str(chemin), chemin.stat().st_mtime), width=largeur, output_format="PNG")
    cols[-1].markdown("<div class='brand'><span class='brand-sub'>École Nationale des Sciences<br>Appliquées de Fès</span></div>",
                      unsafe_allow_html=True)


def entete(titre, sous_titre=""):
    afficher_logos()
    st.markdown(f"<div class='bandeau'><div class='titre'>{esc(titre)}</div>"
                f"<div class='sous-titre'>{esc(sous_titre)}</div></div>", unsafe_allow_html=True)


def compteurs(*items):
    """items : (nombre, libellé, classe css p|a|t)"""
    icones = {
        "p": "<svg viewBox='0 0 24 24' fill='currentColor'><circle cx='12' cy='8' r='3.2'/><circle cx='5' cy='9.5' r='2.3'/>"
             "<circle cx='19' cy='9.5' r='2.3'/><path d='M12 13c-3.3 0-6 1.8-6 4.2V19h12v-1.8C18 14.8 15.3 13 12 13z'/>"
             "<path d='M5 13.2c-2.2.2-4 1.5-4 3.3V18h3.5v-1.2c0-1.3.6-2.4 1.6-3.3-.3-.2-.7-.3-1.1-.3z'/>"
             "<path d='M19 13.2c2.2.2 4 1.5 4 3.3V18h-3.5v-1.2c0-1.3-.6-2.4-1.6-3.3.3-.2.7-.3 1.1-.3z'/></svg>",
        "a": "<svg viewBox='0 0 24 24' fill='currentColor'><circle cx='9' cy='8' r='3.4'/>"
             "<path d='M9 13.5c-3.6 0-6.5 1.9-6.5 4.5V20h13v-2c0-2.6-2.9-4.5-6.5-4.5z'/>"
             "<path d='M17 6.5l4.5 4.5M21.5 6.5L17 11' stroke='currentColor' stroke-width='2' stroke-linecap='round' fill='none'/></svg>",
        "t": "<svg viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.4' stroke-linecap='round'>"
             "<path d='M18 6L6 18'/><circle cx='7.5' cy='7.5' r='2.2'/><circle cx='16.5' cy='16.5' r='2.2'/></svg>",
    }
    for col, (n, libelle, cls) in zip(st.columns(len(items)), items):
        col.markdown(f"<div class='compteur {cls}'><div class='ic'>{icones[cls]}</div>"
                     f"<div><div class='n'>{n}</div><div class='l'>{esc(libelle)}</div></div></div>",
                     unsafe_allow_html=True)


def carte_presents(seance, etudiants):
    lignes = ""
    for i in seance.identifiants_presents():
        p = seance.presences[i]
        manuel = p["statut"] == STATUT_MANUEL
        lignes += (f"<div class='ligne'><span class='nom'>{esc(etudiants[i].title())}</span>"
                   f"<span><span class='heure'>{esc(p['heure'])}</span>"
                   f"<span class='badge {'manuel' if manuel else 'auto'}'>{'Manuel' if manuel else 'Auto'}</span></span></div>")
    corps = f"<div class='liste'>{lignes}</div>" if lignes else "<span class='vide'>Personne pour l'instant.</span>"
    st.markdown(f"<div class='carte'><h4>Présents</h4>{corps}</div>", unsafe_allow_html=True)


def carte_absents(seance, etudiants):
    ids = seance.identifiants_absents()
    lignes = "".join(f"<div class='ligne'><span class='nom'>{esc(etudiants[i].title())}</span></div>" for i in ids)
    corps = f"<div class='liste'>{lignes}</div>" if lignes else "<span class='vide'>Aucun absent</span>"
    st.markdown(f"<div class='carte'><h4>Absents</h4>{corps}</div>", unsafe_allow_html=True)


def tableau(entetes, lignes):
    th = "".join(f"<th>{esc(e)}</th>" for e in entetes)
    tr = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in l) + "</tr>" for l in lignes)
    st.markdown(f"<table class='t'><tr>{th}</tr>{tr}</table>", unsafe_allow_html=True)


# ------------------------------------------------------------------ barre latérale
with st.sidebar:
    st.markdown("### ENSA Fès")
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    zone_fin = st.container()          # bouton « Terminer la séance » (rempli plus bas)
camera = CAMERA_INDEX

try:
    pipeline, etudiants, seuil, seuil_viv = charger_moteur()
except Exception as e:                                  # modèles / dépendances absents
    alerte("erreur", f"Impossible de charger le moteur de reconnaissance : {e}")
    st.stop()

biblio_ok = pipeline.bibliotheque_disponible()

if not biblio_ok:
    with st.sidebar:
        alerte("erreur", "Bibliothèque d'embeddings introuvable. Lancez python bibliotheque.py.")

seance = st.session_state.get("seance")
terminee = st.session_state.get("terminee")

with zone_fin:
    if st.button("■ Terminer la séance", type="primary", use_container_width=True,
                 disabled=seance is None):
        seance.sauvegarder()
        st.session_state["terminee"] = seance
        st.session_state["fin"] = seance._maintenant()
        st.session_state["seance"] = None
        st.session_state["dernier"] = None
        st.session_state["live"] = False
        st.rerun()


# ------------------------------------------------------------------ page : historique
def page_historique():
    entete("Historique des séances", "Séances enregistrées dans interface/sorties")
    fichiers = sorted(DOSSIER_SORTIE.glob("presences_*.csv"), reverse=True)
    if not fichiers:
        alerte("info", "Aucune séance enregistrée pour le moment.")
        return

    def lire(chemin):
        with open(chemin, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f, delimiter=";"))

    resume, lectures = [], {}
    for f in fichiers:
        lignes = lire(f)
        lectures[f.name] = lignes
        nb_p = sum(1 for l in lignes if l["statut"] != "ABSENT")
        nb_a = len(lignes) - nb_p
        date, _, hms = f.stem.replace("presences_", "").partition("_")
        heure = f"{hms[0:2]}:{hms[2:4]}" if len(hms) >= 4 else ""
        taux = round(100 * nb_p / len(lignes)) if lignes else 0
        resume.append((date, heure, nb_p, nb_a, f"{taux} %"))
    tableau(["Date", "Début", "Présents", "Absents", "Taux de présence"], resume)

    st.write("")
    noms = [f.name for f in fichiers]
    choix = st.selectbox("Voir le détail d'une séance", noms,
                         format_func=lambda n: f"{n.replace('presences_', '').replace('.csv', '')}")
    detail = [(etudiants.get(l["identifiant"], l["identifiant"]).title(), l["statut"].replace("_", " ").title(),
               l["heure"]) for l in lectures[choix]]
    tableau(["Étudiant", "Statut", "Heure"], detail)
    st.write("")
    st.download_button("Télécharger ce CSV", data=(DOSSIER_SORTIE / choix).read_bytes(),
                       file_name=choix, mime="text/csv")


# ------------------------------------------------------------------ état 1 : accueil (AssiTrack)
SVG_VISAGE = """
<svg viewBox="0 0 200 200" xmlns="http://www.w3.org/2000/svg">
  <circle cx="100" cy="100" r="96" fill="#6354ff" fill-opacity=".20"/>
  <circle cx="100" cy="100" r="76" fill="#6354ff" fill-opacity=".32"/>
  <g fill="none" stroke="#ffffff" stroke-width="5" stroke-linecap="round">
    <path d="M52 76V58a6 6 0 0 1 6-6h18"/><path d="M148 76V58a6 6 0 0 0-6-6h-18"/>
    <path d="M52 124v18a6 6 0 0 0 6 6h18"/><path d="M148 124v18a6 6 0 0 1-6 6h-18"/>
  </g>
  <path d="M60 148c4-22 22-30 40-30s36 8 40 30z" fill="#6354ff"/>
  <ellipse cx="100" cy="92" rx="26" ry="30" fill="#f6c9a8"/>
  <path d="M74 88c0-22 12-32 26-32s26 10 26 32c-6-10-14-14-26-14s-20 4-26 14z" fill="#14263f"/>
  <g fill="#fff" opacity=".85"><circle cx="90" cy="88" r="1.8"/><circle cx="110" cy="88" r="1.8"/>
    <circle cx="100" cy="100" r="1.8"/><circle cx="92" cy="110" r="1.8"/><circle cx="108" cy="110" r="1.8"/></g>
</svg>"""


def vue_accueil():
    afficher_logos()
    st.markdown("<hr class='sep'>", unsafe_allow_html=True)

    st.markdown(f"""<div class='hero2'>{SVG_VISAGE}
        <h1>Contrôle d'assiduité </h1>
        </div>""", unsafe_allow_html=True)
    st.write("")
    _, centre, _ = st.columns([1, 1.2, 1])
    with centre:
        if st.button("Scanner mon visage", type="primary", use_container_width=True,
                     disabled=not biblio_ok):
            st.session_state["seance"] = SeanceAssiduite(etudiants, DOSSIER_SORTIE)
            st.session_state["terminee"] = None
            st.session_state["dernier"] = None
            st.session_state["live"] = False
            st.rerun()

    st.markdown("<div class='pied'><div class='trait'></div>ENSA Fès</div>",
                unsafe_allow_html=True)


# ------------------------------------------------------------------ état 2 : séance active
def vue_active(seance):
    entete("Séance en cours", f"Début : {seance.debut:%d/%m/%Y à %H:%M}")
    _, centre, _ = st.columns([1, 3, 1])
    live = st.session_state.get("live", False)

    with centre:
        zone_resultat = st.empty()
        afficher_resultat(zone_resultat)
        zone_image = st.empty()
        zone_statut = st.empty()
        if not live:
            zone_image.markdown(
                f"<div class='cam'><div>Caméra {int(camera)} prête</div>"
                "<div style='opacity:.7;font-size:.9rem;margin-top:.3rem'>"
                "Cliquez sur « Activer la caméra » : les étudiants sont détectés automatiquement</div></div>",
                unsafe_allow_html=True)
        if live:
            st.button("■ Arrêter la caméra", use_container_width=True, on_click=arreter_live)
        else:
            st.button("▶ Activer la caméra (détection automatique)", type="primary",
                      use_container_width=True, on_click=activer_live)
        if live:
            boucle_live(seance, zone_resultat, zone_image, zone_statut)


# ------------------------------------------------------------------ état 3 : séance terminée
def vue_terminee(seance):
    entete("Séance terminée", f"{seance.debut:%d/%m/%Y} · {seance.debut:%H:%M} → {st.session_state.get('fin', seance.debut):%H:%M}")
    nb_p, nb_a = len(seance.identifiants_presents()), len(seance.identifiants_absents())
    total = max(nb_p + nb_a, 1)
    compteurs((nb_p, "Présents", "p"), (nb_a, "Absents", "a"), (f"{round(100 * nb_p / total)} %", "Taux de présence", "t"))
    st.write("")
    g, d = st.columns(2, gap="large")
    with g:
        carte_presents(seance, etudiants)
    with d:
        carte_absents(seance, etudiants)

    b1, b2, _ = st.columns([1, 1, 1])
    with b1:
        st.download_button("Télécharger le CSV", data=seance.csv_texte().encode("utf-8-sig"),
                           file_name=seance.chemin_csv.name, mime="text/csv",
                           type="primary", use_container_width=True)
    with b2:
        if st.button("Nouvelle séance", use_container_width=True):
            st.session_state["terminee"] = None
            st.rerun()


# ------------------------------------------------------------------ routage
if page == "Historique des séances":
    st.session_state["live"] = False
    page_historique()
elif seance is not None:
    vue_active(seance)
elif terminee is not None:
    vue_terminee(terminee)
else:
    vue_accueil()