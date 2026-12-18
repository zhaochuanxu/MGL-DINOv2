# Relationship to the derived data package

The code repository and the derived data-only package are separate deliverables:

* **Code repository** (`mgl-dinov2`, this directory): scripts, split manifests,
  audit tables, 15 `test_preds.npz` files, per-run metrics/metadata/logs,
  aggregate statistics and figure-generation code.
* **Data package** (`mgl-dinov2-data`): the derived tables from the Minet v2
  audit, without code, without images and without model weights.  It contains
  `train.csv`, `val.csv`, `test.csv`, the pHash group table, near-duplicate and
  cross-class tables, the pHash and MD5 audit summaries, and the frozen feature
  group-similarity summaries.

Both packages use the same relative image paths rooted at the project root:
`data/raw/minet_v2/Minet 5640 Images/<class>/<file>`.  The original images are
available from Kaggle under CC BY 4.0:

<https://www.kaggle.com/datasets/youcefattallah97/minerals-identification-classification>

The data package adds files that are not duplicated in the code repository:
`md5_cross_class_files.csv`, `md5_cross_class_summary.json` and
`md5_full_corpus_audit.json`.  The code repository adds files that are not in
the data package: model predictions, metrics, logs, statistics, figure code and
training/evaluation code.

The package manifest (`MANIFEST.csv` in the data package) lists every payload
file with its size in bytes and SHA-256 digest.  No Minet v2 image files,
resized caches, feature tensors or checkpoints are included.  The JSON files
copied from the audit retain their original provenance strings (for example
`experiments/data_audit/...`); these are relative source identifiers, not
absolute paths.
