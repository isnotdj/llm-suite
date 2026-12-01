"""Convert the pinned public C-Eval Parquet snapshot to OpenCompass CSV input."""
import argparse
import csv
from pathlib import Path
import tempfile

import pyarrow.parquet as parquet


def convert(snapshot, destination):
    if destination.exists():
        raise FileExistsError(f'Choose a new output directory: {destination}')
    subjects = sorted(p.parent.name for p in snapshot.glob('*/test-00000-of-00001.parquet'))
    if len(subjects) != 52:
        raise ValueError(f'Expected 52 C-Eval subjects, found {len(subjects)}')
    counts = {}
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        output = Path(scratch) / 'ceval-exam'
        for split in ('dev', 'val', 'test'):
            (output / split).mkdir(parents=True)
            count = 0
            for subject in subjects:
                table = parquet.read_table(snapshot / subject / f'{split}-00000-of-00001.parquet')
                rows = table.to_pylist()
                if not rows or any(row.get('answer') not in ('A', 'B', 'C', 'D') for row in rows):
                    raise ValueError(f'{subject}/{split}: missing or invalid official answer')
                with (output / split / f'{subject}_{split}.csv').open('w', encoding='utf-8', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=table.column_names)
                    writer.writeheader()
                    writer.writerows(rows)
                count += len(rows)
            counts[split] = count
        if counts != {'dev': 260, 'val': 1346, 'test': 12342}:
            raise ValueError(f'Unexpected C-Eval split sizes: {counts}')
        output.rename(destination)
    print(counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    convert(args.snapshot, args.destination)
