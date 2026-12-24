#!/usr/bin/env bash
# Deploy the app to Vercel production. Run from the repo root.
# The dataset files go into the deployment, so the app starts without downloading them from the Hub.
set -euo pipefail

DATASET="Hermesione/reviewere-dataset"
FILES=(businesses.parquet reviews.parquet translations.parquet translations_ar.parquet mock_inspections.json)

rm -rf vercel_data
hf download "$DATASET" "${FILES[@]}" --repo-type dataset --local-dir vercel_data --quiet
vercel deploy --prod --yes
