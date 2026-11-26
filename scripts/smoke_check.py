"""Smoke-check trusted checkpoints on 1,024 synthetic input rows; no metrics are estimated."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib, torch, xgboost
from threadpoolctl import threadpool_limits

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
from paydev import FEATURES, DTYPES, data_path
from paydev.neural import FraudMLP, predict_scores

path=data_path(root)
if not path.is_file(): raise FileNotFoundError("PaySim CSV is missing; see data/README.md.")
data=pd.read_csv(path,usecols=FEATURES+["isFraud"],dtype=DTYPES,nrows=1024)
inputs=data[FEATURES]
files=["logistic_regression_baseline.joblib","decision_tree_baseline.joblib",
       "weighted_logistic_regression.joblib","gaussian_naive_bayes.joblib",
       "random_forest_baseline.joblib","xgboost_baseline.joblib","xgboost_verified_refit.joblib","knn_baseline.joblib"]
for filename in files:
    checkpoint=joblib.load(root/"models"/filename)
    with threadpool_limits(limits=2): score=checkpoint["pipeline"].predict_proba(inputs)[:,1]
    if score.shape!=(len(data),) or not np.isfinite(score).all() or ((score<0)|(score>1)).any():
        raise AssertionError(f"Invalid predictions: {filename}")
    print("OK:",filename)
ann_pre=joblib.load(root/"models/ann_preprocessor.joblib")
weights=torch.load(root/"models/ann_baseline.pt",map_location="cpu",weights_only=True)
model=FraudMLP(weights["input_features"]); model.load_state_dict(weights["state_dict"])
torch.set_num_threads(2)
ann_score=predict_scores(model,np.asarray(ann_pre.transform(inputs),dtype=np.float32))
assert ann_score.shape==(len(data),) and np.isfinite(ann_score).all()
print("OK: PyTorch ANN")
boost=joblib.load(root/"models/xgboost_baseline.joblib")["pipeline"]
native=xgboost.XGBClassifier(); native.load_model(root/"models/xgboost_baseline.ubj")
with threadpool_limits(limits=2):
    a=boost.predict_proba(inputs)[:,1]
    b=native.predict_proba(boost.named_steps["preprocess"].transform(inputs))[:,1]
np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-7)
print("OK: native and rebuilt XGBoost predictions agree")
for name in ["full_features","without_step","without_balances","chronological"]:
    preprocess=joblib.load(root/"models/robustness"/(name+"_preprocessor.joblib"))
    classifier=xgboost.XGBClassifier(); classifier.load_model(root/"models/robustness"/(name+".ubj"))
    features=list(preprocess.feature_names_in_)
    with threadpool_limits(limits=2): score=classifier.predict_proba(preprocess.transform(data[features]))[:,1]
    assert score.shape==(len(data),) and np.isfinite(score).all()
    if name == "full_features":
        refit=joblib.load(root/"models/xgboost_verified_refit.joblib")["pipeline"]
        with threadpool_limits(limits=2): packaged=refit.predict_proba(inputs)[:,1]
        np.testing.assert_allclose(packaged,score,rtol=1e-6,atol=1e-7)
    print("OK: robustness",name)
print("All checkpoint smoke checks passed; this is not a performance evaluation.")
