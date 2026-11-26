"""Record Git history and hashes for the current local experiment artifacts."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, platform, subprocess, sys
root=Path(__file__).resolve().parents[1]
destination=root/"reproducibility"
destination.mkdir(exist_ok=True)
git_prefix=["git","-c",f"safe.directory={root.as_posix()}"]
def git(*args):
    return subprocess.check_output(git_prefix+list(args),cwd=root,text=True,encoding="utf-8").strip()
history=git("log","--all","--date=iso-strict","--pretty=format:%H | %aI | %an | %s")
(destination/"commit_history.txt").write_text("Snapshot: "+datetime.now(timezone.utc).isoformat()+"\n"+history+"\n",encoding="utf-8")
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest()
files=[root/"data/raw/PS_20174392719_1491204439457_log.csv"]
files += [p for p in (root/"models").rglob("*") if p.is_file() and p.name != ".gitkeep"]
files += [p for p in (root/"results/metrics").glob("09_*") if p.is_file()]
files += [p for p in (root/"results/metrics").glob("10_*") if p.is_file()]
manifest={"generated_utc":datetime.now(timezone.utc).isoformat(),"git_head":git("rev-parse","HEAD"),
          "git_status_porcelain":git("status","--porcelain"),"python":sys.version.split()[0],"platform":platform.platform(),
          "file_sha256":{p.relative_to(root).as_posix():sha(p) for p in sorted(set(files)) if p.is_file()}}
(destination/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
print("Wrote reproducibility/commit_history.txt and reproducibility/manifest.json")
