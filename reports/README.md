# CVPR-format project report

`financial_fraud_report.pdf` is the eight-page team report. Its editable LaTeX source and the figures used in the PDF are in `cvpr2026/`. The report uses the official CVPR 2026 author-kit style file from [cvpr-org/author-kit](https://github.com/cvpr-org/author-kit), tag `CVPR2026-v1(latex)`.

To rebuild the PDF, use a LaTeX installation with the packages required by `cvpr.sty`, or use Tectonic. From `reports/cvpr2026/`:

```powershell
tectonic financial_fraud_report.tex
```

The report documents repository history through commit `39a3f97bf1057d010f94297db96b35a19cb8da81`; a later commit containing the report is naturally not in that snapshot. For current full hashes and timestamps, run `git log --all --date=iso-strict` from the project root.

The report documents an exploratory random-test evaluation. Full independent retraining on another computer has not been completed.
