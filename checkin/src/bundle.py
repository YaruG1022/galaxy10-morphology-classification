"""Zip the check-in deliverables into $PROJ/checkin_bundle.zip."""
import zipfile

from common import PROJ

items = ["midpoint_summary.md", "figures", "results/metrics_val.csv", "results/per_class_val.csv", "results/logs",
         "data/processed/dup_report.json",
         # extras (small): duplicate-check evidence, H1 table, split table, progress log
         "results/dedup_check", "results/h1_early_look_val.csv", "data/processed/split_counts.csv", "PROGRESS.md"]
out = PROJ / "checkin_bundle.zip"
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for it in items:
        p = PROJ / it
        files = sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p]
        for f in files:
            z.write(f, f.relative_to(PROJ))
            n += 1
print(out, f"({n} files, {out.stat().st_size / 1e6:.2f} MB)")
