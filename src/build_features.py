"""
Build the feature table. TF-IDF is fitted on TRAIN texts only (no leakage).
Run: python -m src.build_features
Output: data/processed/features.csv  (+ models/tfidf.joblib)

Columns:  pair_id, split, category | 13 MODEL FEATURES | c_* rubric components of the PARSED
          pair (used only by the hand-formula baseline and the cap rule layer, never as model
          inputs) | label, score (ground truth)
"""
import argparse
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.features import featurize_full, FEATURE_NAMES
from src.text_utils import strip_identity

REF = (2026, 11)   # fixed reference date so synthetic data is parsed reproducibly
COMP_COLS = ["mand", "pref", "exp", "edu", "all_mentioned", "edu_ok"]


def run(inp, out, version="v2"):
    df = pd.read_csv(inp)
    ident = df.resume_text.map(strip_identity)            # no names/e-mail/phone in the similarity
    tf = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2),
                         min_df=2, sublinear_tf=True)
    train = df[df.split == "train"]
    tf.fit(pd.concat([ident[df.split == "train"], train.jd_text]))   # TRAIN ONLY
    R, J = tf.transform(ident), tf.transform(df.jd_text)
    sims = R.multiply(J).sum(axis=1).A1                             # rows are L2-normalised
    feats, comps = [], []
    for r, s in zip(df.itertuples(), sims):
        f, c, analysis = featurize_full(r.resume_text, r.jd_text, s, version, REF)
        feats.append(f)
        d = {"c_" + k: c[k] for k in COMP_COLS}
        sk = analysis[0]["skills"]
        d["d_n_skills"] = float(len(sk))                                  # DIAGNOSTICS only, not model features
        d["d_evidence_ratio"] = (sum(e != "listed" for e in sk.values()) / len(sk)) if sk else 0.0
        comps.append(d)
    X = pd.DataFrame(feats, columns=FEATURE_NAMES)
    X = pd.concat([X, pd.DataFrame(comps)], axis=1)
    X.insert(0, "pair_id", df.pair_id.values)
    X.insert(1, "split", df.split.values)
    X.insert(2, "category", df.category.values)
    X["label"] = df.label.values
    X["score"] = df.score.values
    X.to_csv(out, index=False)
    joblib.dump(tf, "models/tfidf.joblib")
    return X


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/synthetic/pairs.csv")
    ap.add_argument("--out", default="data/processed/features.csv")
    ap.add_argument("--version", default="v2")
    a = ap.parse_args()
    X = run(a.inp, a.out, a.version)
    print(f"wrote {X.shape} -> {a.out}")
