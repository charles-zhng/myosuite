"""Regenerate ``myosuite/core/fullbody_v2/data/back_muscle_area.json``.

Usage: ``python scripts/fullbody_v2/back_muscle_area.py``
"""

from __future__ import annotations

import argparse

from myosuite.core.fullbody_v2 import back_muscle_area


def main() -> None:
    """Derive the table from the default body and the scans and write it."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    table = back_muscle_area.derive_table()
    back_muscle_area.write_table(table)
    print(f"wrote {back_muscle_area.TABLE_FILE}")
    print("force per area [N/cm2]:", table["force_per_area_n_cm2"])
    print("group factors:", table["groups"])


if __name__ == "__main__":
    main()
