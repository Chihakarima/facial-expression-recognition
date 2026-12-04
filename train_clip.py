"""Compare la fusion sans CLIP et avec CLIP (même découpage, choix sur la validation)."""
from pathlib import Path

import dlib
import joblib
import kagglehub
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from clip_features import BlocksWeight, charger_clip, clip_embeddings
from features import BlockWeight, full_features


def main():
    ici = Path(__file__).parent
    root = Path(kagglehub.dataset_download("shawon10/ckplus"))
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}]
    subjects = np.array([p.stem.split("_")[0] for p in files])
    encoder = LabelEncoder()
    y = encoder.fit_transform([p.parent.name for p in files])

    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(ici / "shape_predictor_68_face_landmarks.dat"))
    base = np.stack([full_features(np.asarray(Image.open(p).convert("L")), detector, predictor)[0] for p in files])
    clip, proc = charger_clip()
    emb = clip_embeddings([Image.open(p) for p in files], clip, proc)
    tout = np.hstack([base, emb])

    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(base, y, groups=subjects))
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    n_a = base.shape[1] - 36

    def chercher(nom, pipe, grille, X):
        gs = GridSearchCV(pipe, grille, scoring="f1_macro", cv=cv, n_jobs=4)
        gs.fit(X[tr], y[tr], groups=subjects[tr])
        pred = gs.predict(X[te])
        res = {"model": gs.best_estimator_, "classes": list(encoder.classes_), "cv_f1": gs.best_score_,
               "accuracy": accuracy_score(y[te], pred), "macro_f1": f1_score(y[te], pred, average="macro")}
        print(f"{nom:12s} | validation F1 {res['cv_f1']:.3f} | test accuracy {res['accuracy']:.3f} "
              f"| test macro-F1 {res['macro_f1']:.3f} | {gs.best_params_}", flush=True)
        return res

    lin = lambda w: Pipeline([("sc", StandardScaler()), ("bw", w),
                              ("clf", SVC(kernel="linear", class_weight="balanced"))])
    sans = chercher("Sans CLIP", lin(BlockWeight(start=n_a)),
                    {"bw__w": [1, 3, 10], "clf__C": [0.001, 0.01, 0.1, 1]}, base)
    avec = chercher("Avec CLIP", lin(BlocksWeight(n_a=n_a, n_b=36)),
                    {"bw__w_lm": [1, 3, 10, 30], "bw__w_clip": [0.3, 1, 3, 10],
                     "clf__C": [0.0001, 0.001, 0.01, 0.1]}, tout)
    joblib.dump(avec, ici / "modele_clip.joblib")
    joblib.dump(sans["cv_f1"], ici / "cv_sans_clip.joblib")


if __name__ == "__main__":
    main()
