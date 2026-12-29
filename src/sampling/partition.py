"""Fixed partition of the census ads into reserved, test and construction parts.

Everything that builds a component of the system (dictionary entries, training examples
of the context tagger, lists of terms) may only use ads of the construction part, and
every check that needs unseen ads uses the test part. The partition is what guarantees
that no ad of the gold standard ever helped to build what the gold standard evaluates.

* ``reserved``: the ad is, or once was, in a sample given to human annotators (the gold
  standard of 500 ads and earlier pilot samples). It never enters anything that builds
  the system.
* ``test``: 20% of the other ads, drawn by the hash of the ad identifier.
* ``construction``: the remaining 80%.

The draw is a hash (SHA-256 of ``"<seed>:<vacancy_id>"``), so it does not depend on the
order of the file nor on which ads exist: an ad collected later always falls in the same
part.

Reserved identifiers are read from files given by the caller, never from a hard-coded
location. The default is the gold standard shipped in the repository
(``data/gold/gold_standard_500.csv``). The ads of the earlier pilot samples are not in
that file; to reproduce the partition used in the paper exactly, pass their identifiers
with ``--extra-reserved`` (a CSV with a ``vacancy_id`` column, not shipped). Without the
extra file those few ads are assigned to test or construction by the hash, and every
other ad keeps the same part.

Backs: paper Section 3.3 (the 500 gold ads are reserved) and the robustness tests of
Section 5, which draw their ads from the test part.

Inputs:  ``--census``  CSV of the census with a ``vacancy_id`` column (not shipped);
         ``--reserved`` and ``--extra-reserved`` as described above.
Output:  prints the number of census ads in each part.
Run:     ``python src/sampling/partition.py --census data/census/ads.csv``
Paid model API: not used.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths  # noqa: E402

# The partition has its own seed, fixed when the first component was built. It is not the
# seed of the resampling procedures (paths.SEED) and must never change.
PARTITION_SEED = 20261117
TEST_FRACTION = 0.20

RESERVED = "reserved"
TEST = "test"
CONSTRUCTION = "construction"


def load_reserved(*files):
    """Read the identifiers of reserved ads from one or more CSV files.

    Each file must have a ``vacancy_id`` column. ``None`` entries are skipped, so an
    optional extra file can be passed straight from the command line.
    """
    identifiers = set()
    for file in files:
        if file is None:
            continue
        file = Path(file)
        if not file.exists():
            raise FileNotFoundError(f"File of reserved ads not found: {file}")
        column = pd.read_csv(file, dtype=str, usecols=["vacancy_id"], encoding="utf-8-sig")["vacancy_id"]
        identifiers |= set(column.dropna())
    return frozenset(identifiers)


def part(vacancy_id, reserved):
    """Part of one ad: ``reserved``, ``test`` or ``construction``."""
    vacancy_id = str(vacancy_id)
    if vacancy_id in reserved:
        return RESERVED
    digest = hashlib.sha256(f"{PARTITION_SEED}:{vacancy_id}".encode()).hexdigest()
    # The first 32 bits of the digest, scaled to [0, 1].
    position = int(digest[:8], 16) / 0xFFFFFFFF
    if position < TEST_FRACTION:
        return TEST
    return CONSTRUCTION


def mark(frame, reserved, column="vacancy_id"):
    """Series with the part of each row of ``frame``."""
    cache = {}

    def cached_part(vacancy_id):
        if vacancy_id not in cache:
            cache[vacancy_id] = part(vacancy_id, reserved)
        return cache[vacancy_id]

    return frame[column].map(cached_part)


def only(frame, reserved, *parts, column="vacancy_id"):
    """Rows of ``frame`` whose ad is in one of the given parts."""
    return frame[mark(frame, reserved, column).isin(parts)]


def add_arguments(parser):
    """Add the two options that define the reserved set to a script's argument parser."""
    parser.add_argument("--reserved", type=Path, default=paths.DATA / "occupation" / "reserved_ids.csv",
                        help="CSV with the vacancy_id of the reserved ads (default: the 2,718 reserved identifiers, which include the gold standard)")
    parser.add_argument("--extra-reserved", type=Path, default=None,
                        help="optional CSV with the vacancy_id of further reserved ads (not shipped)")


def reserved_from_arguments(arguments):
    """Reserved set defined by the options added with ``add_arguments``."""
    return load_reserved(arguments.reserved, arguments.extra_reserved)


def main():
    parser = argparse.ArgumentParser(description="Size of each part of the fixed partition in the census.")
    parser.add_argument("--census", type=Path, default=paths.CENSUS_ADS,
                        help="CSV of the census with a vacancy_id column (not shipped)")
    add_arguments(parser)
    arguments = parser.parse_args()
    if not arguments.census.exists():
        raise SystemExit(f"Census file not found: {arguments.census}. It is not shipped; see the README.")

    reserved = reserved_from_arguments(arguments)
    census = pd.read_csv(arguments.census, usecols=["vacancy_id"], dtype=str).drop_duplicates()
    counts = mark(census, reserved).value_counts()
    print(f"census ads: {len(census):,}")
    for name in (RESERVED, TEST, CONSTRUCTION):
        print(f"  {name:13s}{int(counts.get(name, 0)):>9,}")
    print(f"reserved identifiers given: {len(reserved):,}")


if __name__ == "__main__":
    main()
