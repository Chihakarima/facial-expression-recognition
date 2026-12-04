"""Entraîne le modèle sans CLIP (fusion précoce pondérée, w=10, C=0.001) et l'enregistre."""
import bz2
import urllib.request
from pathlib import Path

import dlib
import joblib
import kagglehub
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from features import BlockWeight, full_features

ICI = Path(__file__).parent
DAT = ICI / "shape_predictor_68_face_landmarks.dat"
if not DAT.exists():
    archive = ICI / (DAT.name + ".bz2")
    if not archive.exists():
        print("Téléchargement du modèle Dlib (68 points)...")
        urllib.request.urlretrieve("http://dlib.net/files/" + archive.name, archive)
    DAT.write_bytes(bz2.decompress(archive.read_bytes()))

root = Path(kagglehub.dataset_download("shawon10/ckplus"))
files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}]
emotions = np.array([p.parent.name for p in files])
subjects = np.array([p.stem.split("_")[0] for p in files])
print("Images :", len(files), "| sujets :", len(set(subjects)))

detector, predictor = dlib.get_frontal_face_detector(), dlib.shape_predictor(str(DAT))
X = np.stack([full_features(np.asarray(Image.open(p).convert("L")), detector, predictor)[0] for p in files])
encoder = LabelEncoder()
y = encoder.fit_transform(emotions)

tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(X, y, groups=subjects))
assert not set(subjects[tr]) & set(subjects[te])

n_hog_lbp = X.shape[1] - 36
model = Pipeline([("sc", StandardScaler()), ("bw", BlockWeight(start=n_hog_lbp, w=10)),
                  ("clf", SVC(kernel="linear", C=0.001, class_weight="balanced"))])
model.fit(X[tr], y[tr])
pred = model.predict(X[te])
acc, f1 = accuracy_score(y[te], pred), f1_score(y[te], pred, average="macro")
print(f"Train {len(tr)} | test {len(te)} | accuracy test {acc:.3f} | macro-F1 test {f1:.3f}")
joblib.dump({"model": model, "classes": list(encoder.classes_), "accuracy": acc, "macro_f1": f1},
            ICI / "modele_emotions.joblib")
print("Modèle enregistré.")
