set -eu
cd "$(dirname "$0")"
source env.sh
python -u run.py
python stats.py
python compare.py
