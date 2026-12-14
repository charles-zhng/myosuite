"""Regenerate ``myosuite/core/fullbody_v2/data/thoracic_erector_paths.json``.

Usage: ``python scripts/fullbody_v2/thoracic_erector_paths.py``
"""

from __future__ import annotations

import argparse

from myosuite.core.fullbody_v2 import thoracic_erectors


def main() -> None:
    """Derive the table from the rigid thoracic build and write it."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    table = thoracic_erectors.derive_table()
    thoracic_erectors.write_table(table)
    print(
        f"wrote {thoracic_erectors.TABLE_FILE}: {len(table['new_sites'])} new sites, "
        f"{len(table['moved_sites'])} moved, {len(table['paths'])} paths"
    )
    for lv, v in table["levels"].items():
        print(lv, {k: round(x, 5) for k, x in v.items()})


if __name__ == "__main__":
    main()
