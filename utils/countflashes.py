"""
Count flashes (rows) per species from firefly CSV files.
Filename format: xyztkj_0521uf.csv — last two chars before .csv = species code.
Usage: python count_flashes.py /path/to/csv/directory
"""

import os
import sys
import csv
from collections import defaultdict
from pathlib import Path


def count_flashes(directory):
    species_data = defaultdict(lambda: {"files": 0, "flashes": 0, "per_file": []})

    csv_files = sorted(Path(directory).glob("*.csv"))
    if not csv_files:
        print(f"No CSV files found in {directory}")
        return

    for filepath in csv_files:
        species = filepath.stem[-2:]  # last 2 chars before .csv
        try:
            with open(filepath, "r") as f:
                reader = csv.reader(f)
                header = next(reader, None)  # skip header row
                row_count = sum(1 for _ in reader)
            species_data[species]["files"] += 1
            species_data[species]["flashes"] += row_count
            species_data[species]["per_file"].append((filepath.name, row_count))
        except Exception as e:
            print(f"  Error reading {filepath.name}: {e}")

    # Print summary
    print(f"\n{'Species':<10} {'Files':<8} {'Total Flashes':<16} {'Avg/File':<10}")
    print(f"{'-'*44}")

    grand_total = 0
    for species in sorted(species_data):
        d = species_data[species]
        avg = d["flashes"] / d["files"] if d["files"] else 0
        print(f"{species:<10} {d['files']:<8} {d['flashes']:<16,} {avg:<10,.0f}")
        grand_total += d["flashes"]

    print(f"{'-'*44}")
    print(f"{'TOTAL':<10} {sum(d['files'] for d in species_data.values()):<8} {grand_total:<16,}")


if __name__ == "__main__":
    directory = sys.argv[1] if len(sys.argv) > 1 else "."
    count_flashes(directory)