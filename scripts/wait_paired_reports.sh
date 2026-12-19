#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
for root in "$1" "$2"; do
  until [[ -s "$root.exit" ]]; do sleep 20; done
  if [[ $(cat "$root.exit") != 0 ]]; then echo "Failed run $root" >&2; exit 1; fi
done
/root/miniconda3/bin/python scripts/merge_paired_reports.py "$1" "$2"
