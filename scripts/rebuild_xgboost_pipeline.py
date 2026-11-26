"""Package the documented full-feature XGBoost refit with its preprocessor."""
from pathlib import Path
import json, os, sys
import numpy as np
import pandas as pd
import sklearn, xgboost, joblib
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
from paydev import FEATURES, NUMERIC, CATEGORICAL, SEED, SPLIT, load_dataset, stratified_splits
summary=json.loads((root/"results/metrics/09_experiment_summary.json").read_text(encoding="utf-8"))
if summary["selected_model"] != "XGBoost":
    raise ValueError("The recorded selection is not XGBoost; review before rebuilding.")
df,data_hash=load_dataset(root)
if data_hash != summary["dataset_sha256"]: raise ValueError("Dataset fingerprint differs from final evaluation.")
y=df["isFraud"].to_numpy(copy=True)
train_ids,val_ids,_=stratified_splits(y)
details=json.loads((root/"results/metrics/10_robustness_details.json").read_text(encoding="utf-8"))
if details["dataset_sha256"] != data_hash or details["seed"] != SEED or details["full_features"] != FEATURES:
    raise ValueError("Refit metadata does not match this dataset or configuration.")
preprocess=joblib.load(root/"models/robustness/full_features_preprocessor.joblib")
classifier=xgboost.XGBClassifier()
classifier.load_model(root/"models/robustness/full_features.ubj")
if classifier.n_features_in_ != len(preprocess.get_feature_names_out()): raise ValueError("Native booster feature count differs.")
pipeline=Pipeline([("preprocess",preprocess),("classifier",classifier)])
with threadpool_limits(limits=2): score=pipeline.predict_proba(df.iloc[val_ids][FEATURES])[:,1]
ap=float(average_precision_score(y[val_ids],score))
expected=float(pd.read_csv(root/"results/metrics/09_validation_all_models.csv",index_col="model").loc["XGBoost","average_precision"])
if abs(ap-expected)>1e-6: raise ValueError(f"Native booster validation AP changed: {ap} vs {expected}; refusing to overwrite.")
checkpoint={"pipeline":pipeline,"model_name":"XGBoost","threshold":summary["selected_threshold"],
 "threshold_selection":"max F1 on validation","features":FEATURES,"seed":SEED,"split":SPLIT,
 "dataset_sha256":data_hash,"validation_average_precision":ap,
 "validation_roc_auc":float(roc_auc_score(y[val_ids],score)),
 "python_version":sys.version.split()[0],"numpy_version":np.__version__,"pandas_version":pd.__version__,
 "sklearn_version":sklearn.__version__,"xgboost_version":xgboost.__version__,
 "provenance_note":"Packaged from notebook 10 full-feature refit and its matching preprocessor."}
target=root/"models/xgboost_verified_refit.joblib"
tmp=root/"models/xgboost_verified_refit.rebuild.tmp"
try:
    joblib.dump(checkpoint,tmp,compress=3)
    restored=joblib.load(tmp)
    with threadpool_limits(limits=2): check=restored["pipeline"].predict_proba(df.iloc[val_ids[:128]][FEATURES])[:,1]
    np.testing.assert_allclose(check,score[:128],rtol=1e-6,atol=1e-7)
    os.replace(tmp,target)
finally:
    if tmp.exists(): tmp.unlink()
print(f"Rebuilt {target.relative_to(root)}; validation AP {ap:.6f}; predictions verified.")
