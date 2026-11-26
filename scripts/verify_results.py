"""Check consistency of saved metrics and predeclared selection; no model is retrained."""
from pathlib import Path
import csv,json,math
root=Path(__file__).resolve().parents[1]
metrics=root/"results/metrics"
def read_csv(name):
    with (metrics/name).open(encoding="utf-8",newline="") as f: return list(csv.DictReader(f))
def check_row(r):
    tp,fp,fn,tn=(int(r[k]) for k in ("tp","fp","fn","tn"))
    precision=tp/(tp+fp) if tp+fp else 0
    recall=tp/(tp+fn) if tp+fn else 0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0
    assert math.isclose(float(r["precision"]),precision,abs_tol=1e-10)
    assert math.isclose(float(r["recall"]),recall,abs_tol=1e-10)
    assert math.isclose(float(r["f1"]),f1,abs_tol=1e-10)
    assert 0<=float(r["average_precision"])<=1 and 0<=float(r["roc_auc"])<=1
    return tp+fp+fn+tn
validation=read_csv("09_validation_all_models.csv")
assert len(validation)==7 and len({r["model"] for r in validation})==7
for r in validation: assert check_row(r)==954393
summary=json.loads((metrics/"09_experiment_summary.json").read_text(encoding="utf-8"))
selected=max(validation,key=lambda r:float(r["average_precision"]))
assert selected["model"]==summary["selected_model"]
assert math.isclose(float(selected["threshold"]),float(summary["selected_threshold"]),abs_tol=1e-10)
test=read_csv("09_reserved_test_selected_model.csv")
assert len(test)==1 and test[0]["model"]==selected["model"]
assert math.isclose(float(test[0]["threshold"]),float(selected["threshold"]),abs_tol=1e-10)
assert check_row(test[0])==int(test[0]["rows"])==954393
chrono=read_csv("10_chronological_results.csv")
assert len(chrono)==2
for r in chrono: assert check_row(r)==int(r["transactions"])
assert math.isclose(float(chrono[0]["threshold"]),float(chrono[1]["threshold"]),abs_tol=1e-10)
print("Verified seven validation rows, model selection, reserved-test counts and chronological metrics.")
