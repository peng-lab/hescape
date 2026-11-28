#!/bin/bash
# Sweep of holy_grail_multi_tissue_spatialbatch.yaml (h0-mini, uni x nicheformer, drvi x 3 seeds) on a spatialbatch
# collection, one 4-GPU job per combination on JURECA. Run from the repository root; hydra waits for the jobs.
#
#   bash experiments/hescape_pretrain/holy_grail_multi_tissue_spatialbatch.bash [collection] [hydra overrides...]
#
# collection names a file of experiments/configs/datamodule/collection (default: multi_tissue_v2). Results land in
# results/human_multi_tissue_panel/<collection name>/<job id>/test_results.json, compare them with compare_results.py.

source .venv/bin/activate

COLLECTION=${1:-multi_tissue_v2}
shift

uv run experiments/hescape_pretrain/train.py \
--config-name holy_grail_multi_tissue_spatialbatch.yaml \
datamodule/collection="${COLLECTION}" \
"$@" \
--multirun
