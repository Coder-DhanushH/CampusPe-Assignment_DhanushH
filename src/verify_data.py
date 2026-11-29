"""
Sanity checks on the generated dataset. Run: python -m src.verify_data
Fails loudly (assert) if the split design is broken.
"""
import pandas as pd

df = pd.read_csv("data/synthetic/pairs.csv")

# 1. No JD in more than one split (leakage guard)
jd_splits = df.groupby("jd_id")["split"].nunique()
assert (jd_splits == 1).all(), "LEAK: a JD appears in several splits"

# 2. Unseen categories never appear in train/val
unseen = df[df.category.isin(["mobile", "cybersecurity"])]
assert (unseen.split == "test_unseen").all(), "LEAK: unseen category outside test_unseen"

# 3. Test uses style C only; train/val never see it
assert set(df[df.split.str.startswith("test")].resume_style) == {"C"}
assert not df[df.split.isin(["train", "val"])].resume_style.eq("C").any()

# 4. No duplicate resumes across splits
dups = df.groupby("resume_text")["split"].nunique()
assert (dups == 1).all(), "LEAK: identical resume text in several splits"

# 5. Score and label NEVER contradict (label comes only from the rounded score)
from src.rubric import label_from_score
assert (df.score.map(label_from_score) == df.label).all(), "score/label contradiction"
assert df.score.between(0, 100).all()

# 6. Suitable rows really satisfy every Suitable gate
suit = df[df.label == 2]
assert suit.all_mentioned.all(), "Suitable row with a mandatory skill not mentioned"
assert suit.edu_ok.all(), "Suitable row with required education not confirmed"
assert (suit.exp_score >= 0.7).all() and (suit.mand_cov >= 0.7).all()

# 7. A category with no requirements scores 1.0
jd_no_pref = df[df.preferred == "[]"]
assert len(jd_no_pref) > 0 and (jd_no_pref.pref_cov == 1.0).all(), "empty preferred must score 1.0"
no_exp = df[df.min_years == 0]
assert (no_exp.exp_score == 1.0).all(), "no experience required must score 1.0 (even if unknown)"
no_edu = df[df.edu_req.isna()]
assert (no_edu.edu_score == 1.0).all(), "no degree required must score 1.0"

print("ALL CHECKS PASSED\n")
print("Pairs per split:\n", df.groupby("split").size().to_string(), "\n")
print("Distinct JDs per split:\n", df.groupby("split").jd_id.nunique().to_string(), "\n")
print("Label share by split:\n", pd.crosstab(df.split, df.label_name, normalize="index").round(2), "\n")
print("Hidden-info rates: exp_known=False %.1f%%, edu_known=False %.1f%%" %
      (100 * (~df.exp_known).mean(), 100 * (~df.edu_known).mean()))
