"""Join the core and controls CSVs only for matching completed model pairs."""
import csv
import json
import sys
from pathlib import Path


def merge(core, controls):
    for kind in ('gru', 'gpm'):
        a, b = [json.loads((p/kind/'completed.json').read_text()) for p in (core, controls)]
        if (a['kind'] != kind or b['kind'] != kind or a['sha256'] != b['sha256']
                or a['limit'] or b['limit'] or set(a['stages']) != {'val','tracking','full'}
                or set(b['stages']) != {'interventions','ridge'}):
            raise ValueError(f'Incompatible results for {kind}')
    reports = []
    for directory in (core, controls):
        with (directory/'comparison.csv').open(newline='') as f:
            reports.append(list(csv.reader(f)))
    if reports[0][0] != reports[1][0]:
        raise ValueError('Column mismatch')
    rows = reports[0] + reports[1][1:]
    if len(set(row[0] for row in rows)) != len(rows):
        raise ValueError('Duplicate metric')
    dest = core/'comparison_all.csv'
    tmp = dest.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        csv.writer(f).writerows(rows)
    tmp.replace(dest)
    print(dest)


if __name__ == '__main__':
    merge(*map(Path, sys.argv[1:]))
