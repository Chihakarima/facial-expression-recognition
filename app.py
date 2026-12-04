"""Interface Streamlit : reconnaissance d'expressions faciales (HOG + LBP + 68 points + CLIP + SVM)."""
from pathlib import Path

import cv2
import dlib
import joblib
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from clip_features import charger_clip, clip_embeddings
from features import full_features

ICI = Path(__file__).parent
@st.cache_resource
def charger():
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(ICI / "shape_predictor_68_face_landmarks.dat"))
    return detector, predictor, joblib.load(ICI / "modele_emotions.joblib")


def recadrer(gray, detector):
    """Renvoie le visage en 48x48, comme les images CK+, ou None si aucun visage n'est trouvé."""
    echelle = min(1.0, 800 / max(gray.shape))
    petit = cv2.resize(gray, None, fx=echelle, fy=echelle)
    faces = detector(petit, 1)
    if len(faces) == 0:
        return None
    r = max(faces, key=lambda f: f.width() * f.height())
    x1, y1 = max(r.left(), 0), max(r.top(), 0)
    x2, y2 = min(r.right(), petit.shape[1]), min(r.bottom(), petit.shape[0])
    return cv2.resize(petit[y1:y2, x1:x2], (48, 48), interpolation=cv2.INTER_AREA)


TEXTES = {"anger": "Colère", "contempt": "Mépris", "disgust": "Dégoût", "fear": "Peur",
          "happy": "Joie", "sadness": "Tristesse", "surprise": "Surprise"}
ACCENT = "#2457D6"

CSS = """
<style>
.block-container {max-width: 1150px; padding-top: 2rem; padding-bottom: 2rem;}
.entete {background: #0F1E3D; color: white; border-radius: 12px; padding: 1.5rem 1.8rem; margin-bottom: 1.2rem;}
.entete h1 {color: white; font-size: 1.7rem; font-weight: 650; margin: 0; padding: 0;}
.entete p {margin: .35rem 0 .8rem; color: #C5D0E6;}
.puce {display: inline-block; border: 1px solid #3A4D78; border-radius: 6px; padding: .1rem .6rem;
       margin-right: .4rem; font-size: .78rem; color: #DCE4F5;}
.etiquette {font-size: .75rem; letter-spacing: .08em; text-transform: uppercase; color: #667085; font-weight: 600;}
.prediction {font-size: 2.4rem; font-weight: 700; color: #0F1E3D; margin: .1rem 0 1rem;}
.ligne {display: grid; grid-template-columns: 6.5rem 1fr; align-items: center; gap: .8rem; margin: .45rem 0;
        font-size: .9rem; color: #475467;}
.piste {background: #E9EDF5; border-radius: 4px; height: .55rem; overflow: hidden;}
.barre {background: #A9B8DA; height: 100%; border-radius: 4px;}
.ligne.choisi {color: #0F1E3D; font-weight: 650;}
.ligne.choisi .barre {background: #2457D6;}
.pied {color: #667085; font-size: .8rem; border-top: 1px solid #E4E7EC; padding-top: .8rem; margin-top: 1.5rem;}
</style>
"""


@st.cache_resource(show_spinner="Chargement de CLIP…")
def charger_avec_clip():
    clip, proc = charger_clip()
    return clip, proc, joblib.load(ICI / "modele_clip.joblib")


st.set_page_config(page_title="Reconnaissance d’expressions faciales", page_icon="🔎", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
detector, predictor, paquet = charger()

with st.sidebar:
    st.markdown("### Configuration")
    avec_clip = st.toggle("Utiliser CLIP", value=True)
    if avec_clip:
        clip, proc, paquet = charger_avec_clip()
    st.divider()
    st.markdown("### Performances")
    a, b = st.columns(2)
    a.metric("Accuracy", f"{paquet['accuracy']:.1%}")
    b.metric("Macro-F1", f"{paquet['macro_f1']:.3f}")
    st.caption("Jeu de test CK+ : personnes absentes de l’entraînement.")
    st.divider()
    st.markdown("### Classes reconnues")
    st.caption(" · ".join(TEXTES[k] for k in paquet["classes"]))

puces = ["HOG", "LBP", "68 points Dlib"] + (["CLIP"] if avec_clip else []) + ["SVM linéaire"]
st.markdown('<div class="entete"><h1>Reconnaissance d’expressions faciales</h1>'
            '<p>Analyse d’un visage à partir d’une photo ou de la caméra, parmi 7 émotions.</p>'
            + "".join(f'<span class="puce">{t}</span>' for t in puces) + "</div>", unsafe_allow_html=True)

gauche, droite = st.columns([1, 1], gap="large")

with gauche, st.container(border=True):
    st.markdown('<div class="etiquette">1. Image à analyser</div>', unsafe_allow_html=True)
    source = st.radio("Source", ["Importer une photo", "Utiliser la caméra"], horizontal=True,
                      label_visibility="collapsed")
    fichier, deja = None, False
    if source == "Importer une photo":
        fichier = st.file_uploader("Visage de face, bien éclairé", type=["png", "jpg", "jpeg", "bmp"])
        deja = st.checkbox("L’image est déjà un visage recadré (format CK+)")
        if fichier:
            st.image(ImageOps.exif_transpose(Image.open(fichier)), width=360)
    elif st.toggle("Activer la caméra"):  # la caméra ne s’allume que sur demande
        fichier = st.camera_input("Prenez une photo de face")

with droite, st.container(border=True):
    st.markdown('<div class="etiquette">2. Résultat</div>', unsafe_allow_html=True)
    visage = None
    if fichier:
        gray = np.asarray(ImageOps.exif_transpose(Image.open(fichier)).convert("L"))
        visage = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA) if deja else recadrer(gray, detector)

    if not fichier:
        st.info("Ajoutez une image pour lancer l’analyse.")
    elif visage is None:
        st.warning("Aucun visage détecté. Utilisez une photo de face, bien éclairée.")
    else:
        x, points = full_features(visage, detector, predictor)
        if avec_clip:
            x = np.hstack([x, clip_embeddings([Image.fromarray(visage)], clip, proc)[0]])
        modele = paquet["model"]
        scores = modele.decision_function(x[None])[0]
        choix = int(modele.predict(x[None])[0])
        # Barres : classement relatif des scores du SVM (ce ne sont pas des probabilités).
        ordre = [choix] + [i for i in np.argsort(scores)[::-1] if i != choix]
        bas, haut = scores.min(), scores.max()
        lignes = ""
        for i in ordre:
            largeur = 100 * (scores[i] - bas) / (haut - bas + 1e-9)
            style = "ligne choisi" if i == choix else "ligne"
            lignes += (f'<div class="{style}"><span>{TEXTES[paquet["classes"][i]]}</span>'
                       f'<div class="piste"><div class="barre" style="width:{max(largeur, 3):.0f}%"></div></div></div>')
        st.markdown(f'<div class="prediction">{TEXTES[paquet["classes"][choix]]}</div>{lignes}',
                    unsafe_allow_html=True)
        st.caption("Classement relatif des scores du modèle, et non des probabilités.")

if visage is not None:
    with st.container(border=True):
        st.markdown('<div class="etiquette">3. Détail de l’analyse</div>', unsafe_allow_html=True)
        base = cv2.cvtColor(cv2.resize(visage, (384, 384), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2RGB)
        marque = base.copy()
        for px, py in points * 8:
            cv2.circle(marque, (int(px), int(py)), 3, (36, 87, 214), -1)
        _, c1, c2, _ = st.columns([1, 2, 2, 1])
        c1.image(base, caption="Visage détecté et normalisé", width="stretch")
        c2.image(marque, caption="68 points de repère", width="stretch")

st.markdown('<div class="pied">Démonstration académique. Modèle entraîné sur des expressions posées (CK+), '
            'sans classe « neutre » : il peut se tromper. Les images ne sont pas enregistrées.</div>',
            unsafe_allow_html=True)
