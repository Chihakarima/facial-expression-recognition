# Reconnaissance des expressions faciales (7 émotions)

Application Streamlit qui reconnaît l'émotion d'un visage (photo ou caméra) :
colère, mépris, dégoût, peur, joie, tristesse, surprise.

## Méthode

- Descripteurs HOG et LBP
- 36 caractéristiques géométriques calculées à partir de 68 points du visage (Dlib)
- Embeddings CLIP (`openai/clip-vit-base-patch32`, non ré-entraîné), activables dans l'application
- Fusion pondérée des caractéristiques et SVM linéaire

## Résultats

Jeu de données CK+. Le découpage est fait par personne : les 408 images de test
viennent de personnes absentes de l'entraînement.

| Modèle | F1 de validation | Accuracy test | Macro-F1 test |
|---|---|---|---|
| Sans CLIP | 0,906 | 90,7 % | 0,799 |
| Avec CLIP | 0,928 | 91,2 % | 0,820 |

Le gain de CLIP sur le test est faible (environ 2 images sur 408).

## Installation et lancement

    pip install -r requirements.txt
    python train.py        # modèle sans CLIP + modèle Dlib
    python train_clip.py   # modèle avec CLIP
    streamlit run app.py

Au premier lancement, le jeu de données CK+ (Kaggle `shawon10/ckplus`), le modèle Dlib
et CLIP sont téléchargés automatiquement. Ils ne sont pas inclus dans ce dépôt.

## Limites

CK+ contient des expressions posées, de face, en laboratoire. Sur des photos ordinaires,
l'application peut se tromper. Mépris et tristesse restent difficiles.
