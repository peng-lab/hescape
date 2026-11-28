"""Compares the test Recall@5 of spatialbatch sweeps with the published HESCAPE results.

Each sweep job writes ``<results_dir>/<job_id>/test_results.json`` (see ``train.py``). The published numbers are read
from the full results table in ``hescape_results.md``.

Usage:
    python experiments/hescape_pretrain/compare_results.py \
        --results-dir ../results/human_multi_tissue_panel/multi_tissue_v2 \
        --out ../results/human_multi_tissue_panel/comparison
"""

import argparse
import json
import re
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import zarr

METRICS = {"I2G": "test/image_to_gene_R@5", "G2I": "test/gene_to_image_R@5"}
SPLITS = ("train", "val", "test")
# encoder names of the published table -> hescape config names; the table's "optimus" is h0-mini, the five image
# encoders of the published sweeps (holy_grail_*.yaml) are h0-mini, gigapath, conch, ctranspath and uni
TABLE_NAMES = {"optimus": "h0-mini", "mlp": "generic", "scfoundation": "scFoundation"}
TABLE = Path(__file__).resolve().parents[2] / "hescape_results.md"


def read_published(panel: str) -> dict[tuple[str, str], dict[str, float]]:
    """
    Reads the published test Recall@5 of a panel from ``hescape_results.md``.

    Args:
        panel (str): Panel column prefix of the table, e.g. "Multi-Tissue".

    Returns
    -------
    dict
        ``{(img_enc_name, gene_enc_name): {"I2G": float, "G2I": float}}``, missing (OOM) runs are left out.
    """
    rows = [line for line in TABLE.read_text().splitlines() if line.startswith("|")]
    header = [cell.strip() for cell in rows[0].strip("|").split("|")]
    columns = {key: header.index(f"{panel} {key}") for key in METRICS}

    published = {}
    for row in rows[2:]:
        cells = [re.sub(r"[*_]", "", cell).strip() for cell in row.strip("|").split("|")]
        gene, img = cells[0].split("-", 1)
        if any(cells[i] in ("—", "-", "") for i in columns.values()):
            continue
        published[(TABLE_NAMES.get(img, img), TABLE_NAMES.get(gene, gene))] = {
            key: float(cells[i]) for key, i in columns.items()
        }
    return published


def read_samples(collection: dict) -> list[dict]:
    """
    Counts the spots of every sample in the train / val / test collections of a sweep.

    Args:
        collection (dict): ``collection`` entry of a ``test_results.json``, with the ``train``, ``val`` and ``test``
            zarr paths.

    Returns
    -------
    list[dict]
        One row per split and sample: ``{source, split, sample_id, spots}``.
    """
    rows = []
    for split in SPLITS:
        group = zarr.open_group(collection[split], mode="r")
        counts = {}
        for key in group.keys():
            for sample, n in ad.io.read_elem(group[key]["obs"])["sample_id"].value_counts().items():
                counts[sample] = counts.get(sample, 0) + int(n)
        rows += [
            {"source": collection["name"], "split": split, "sample_id": s, "spots": n}
            for s, n in sorted(counts.items())
        ]
    return rows


def read_published_split(split_dir: Path) -> list[dict]:
    """Reads the samples of the published train / val / test lists: ``{source, split, sample_id, organ, ...}``."""
    rows = []
    for split in SPLITS:
        table = pd.read_csv(split_dir / f"{split}.csv")
        for _, r in table.iterrows():
            rows.append(
                {
                    "source": "published split",
                    "split": split,
                    "sample_id": r["id"],
                    "dataset_title": r["dataset_title"],
                    "organ": r["organ"],
                    "disease_state": r["disease_state"],
                }
            )
    return rows


def read_runs(results_dir: Path) -> list[dict]:
    """Reads the test results of a sweep, keeping the latest run of each (image, gene, seed) combination."""
    runs = {}
    for path in sorted(results_dir.glob("*/test_results.json"), key=lambda p: p.stat().st_mtime):
        run = json.loads(path.read_text())
        run["path"] = str(path)
        # last logged training step: below max_steps when early stopping ended the run; a test-only run
        # (ckpt_path set) reports the training steps of the run that saved its checkpoint
        run_dir = Path(run["ckpt_path"]).parents[1] if run.get("ckpt_path") else path.parent
        logs = list(run_dir.glob("csv_logger/*/metrics.csv"))
        run["steps"] = int(pd.read_csv(logs[0])["step"].max()) if logs else None
        runs[(run["img_enc_name"], run["gene_enc_name"], run["seed"])] = run
    return list(runs.values())


def summarize(runs: list[dict], published: dict) -> list[dict]:
    """Aggregates the runs over seeds per encoder pair, next to the published value."""
    pairs = sorted({(run["img_enc_name"], run["gene_enc_name"]) for run in runs})
    rows = []
    for img, gene in pairs:
        pair_runs = sorted(
            (r for r in runs if (r["img_enc_name"], r["gene_enc_name"]) == (img, gene)), key=lambda r: r["seed"]
        )
        row = {"img_enc_name": img, "gene_enc_name": gene, "n_seeds": len(pair_runs), "runs": []}
        for run in pair_runs:
            row["runs"].append(
                {
                    "seed": run["seed"],
                    "job_id": run["job_id"],
                    "steps": run["steps"],
                    **{k: run["test"][m] for k, m in METRICS.items()},
                }
            )
        for key in METRICS:
            values = np.array([r[key] for r in row["runs"]])
            row[key] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else None,
                "published": published.get((img, gene), {}).get(key),
            }
        rows.append(row)
    return rows


def to_markdown(collections: list[dict]) -> str:
    lines = [
        "| Collection | Image | Gene | Seeds | I2G R@5 (mean ± sd) | I2G published | G2I R@5 (mean ± sd) | G2I published |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for collection in collections:
        for row in collection["rows"]:
            cells = [collection["name"], row["img_enc_name"], row["gene_enc_name"], str(row["n_seeds"])]
            for key in METRICS:
                std = row[key]["std"]
                cells.append(f"{row[key]['mean']:.3f}" + (f" ± {std:.3f}" if std is not None else ""))
                published = row[key]["published"]
                cells.append("—" if published is None else f"{published:.3f}")
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, nargs="+", required=True, help="output dir of a collection")
    parser.add_argument("--panel", default="Multi-Tissue", help="panel column of hescape_results.md")
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=TABLE.parent / "data" / "human-multi-tissue-panel",
        help="directory with the published train.csv / val.csv / test.csv of the panel",
    )
    parser.add_argument("--out", type=Path, required=True, help="directory for comparison.json / comparison.md")
    args = parser.parse_args()

    published = read_published(args.panel)
    collections = []
    for results_dir in args.results_dir:
        runs = read_runs(results_dir)
        assert runs, f"no test_results.json under {results_dir}"
        collections.append(
            {
                "name": runs[0]["collection"]["name"],
                "collection": runs[0]["collection"],
                "results_dir": str(results_dir.resolve()),
                "git_commits": sorted({run["git_commit"] for run in runs}),
                "rows": summarize(runs, published),
            }
        )

    args.out.mkdir(parents=True, exist_ok=True)
    comparison = {"panel": args.panel, "metrics": METRICS, "published_source": str(TABLE), "collections": collections}
    (args.out / "comparison.json").write_text(json.dumps(comparison, indent=2))
    (args.out / "comparison.md").write_text(to_markdown(collections))

    # flat tables with the code and inputs that made them, for the comparison page
    meta = [
        {"label": "compare_results.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
        {"label": "Command", "value": " ".join(sys.argv), "type": "code", "lang": "bash"},
        {"label": "Input", "value": ", ".join(c["results_dir"] for c in collections)},
        {"label": "Commits", "value": ", ".join(sorted({sha for c in collections for sha in c["git_commits"]}))},
    ]
    run_rows = [
        {
            "collection": c["name"],
            "pair": f"{row['img_enc_name']} + {row['gene_enc_name']}",
            "img_enc_name": row["img_enc_name"],
            "gene_enc_name": row["gene_enc_name"],
            **run,
        }
        for c in collections
        for row in c["rows"]
        for run in row["runs"]
    ]
    pairs = sorted({(r["img_enc_name"], r["gene_enc_name"]) for r in run_rows})
    published_rows = [
        {"pair": f"{img} + {gene}", "img_enc_name": img, "gene_enc_name": gene, **published[(img, gene)]}
        for img, gene in pairs
        if (img, gene) in published
    ]
    published_meta = [{"label": "Table", "value": f"{TABLE.name}, columns '{args.panel} I2G' and '{args.panel} G2I'"}]
    (args.out / "runs.json").write_text(json.dumps({"rows": run_rows, "meta": meta}, indent=2))
    (args.out / "published.json").write_text(json.dumps({"rows": published_rows, "meta": meta[:2] + published_meta}))
    sample_rows = read_published_split(args.split_dir)
    for c in collections:
        sample_rows += read_samples(c["collection"])
    split_meta = [{"label": "Published split", "value": str(args.split_dir)}]
    (args.out / "samples.json").write_text(json.dumps({"rows": sample_rows, "meta": meta[:2] + split_meta}, indent=2))
    print(to_markdown(collections))


if __name__ == "__main__":
    main()
