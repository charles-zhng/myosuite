"""Regenerate ``myosuite/core/fullbody_v2/data/trunk_muscle_paths.json``.

Usage: ``python scripts/fullbody_v2/trunk_muscle_paths.py [--n-random N]``
"""

from __future__ import annotations

import argparse

from myosuite.core.fullbody_v2 import trunk_muscles


def main() -> None:
    """Derive the table from the default build and write it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-random", type=int, default=2000)
    args = parser.parse_args()
    table = trunk_muscles.derive_table(n_random=args.n_random)
    trunk_muscles.write_table(table)
    print(
        f"wrote {trunk_muscles.TABLE_FILE}: {len(table['new_sites'])} new sites, "
        f"{len(table['moved_sites'])} moved, {len(table['muscles'])} muscles"
    )
    print("erector shift [m]:", table["erector_shift_m"])


if __name__ == "__main__":
    main()
