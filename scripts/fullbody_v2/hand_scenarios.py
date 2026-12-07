#!/usr/bin/env python
"""Hand scenarios (fist, pinch, grip, floor) and grip / key-pinch strength, CPU MuJoCo.

Runs :func:`myosuite.biomechanics.hand_strength.run_scenario` for the fingers
build with the P2.9 hand pass (``fix_hands``) and without it, and writes one
JSON with buffer peaks, hand-hand penetration and forces against Mathiowetz et
al. (1985).

Example::

    python scripts/fullbody_v2/hand_scenarios.py --out $OUT/hand_scenarios.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from myosuite.biomechanics import hand_strength as hs
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig

CONFIGS = {
    "fixed": FullbodyV2SpecConfig(enable_fingers=True),
    "base_hand": FullbodyV2SpecConfig(enable_fingers=True, fix_hands=False),
}


def _one(job: tuple[str, str, float]) -> dict:
    name, scenario, duration = job
    try:
        r = hs.run_scenario(CONFIGS[name], scenario, duration=duration)
    except Exception as err:  # noqa: BLE001 - recorded, the other runs go on
        return {"config": name, "scenario": scenario, "error": repr(err)[:500]}
    return {"config": name, **dataclasses.asdict(r)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--duration", type=float, default=1.0)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(argv)
    jobs = [(c, s, a.duration) for c in CONFIGS for s in hs.SCENARIOS]
    with ProcessPoolExecutor(a.procs) as pool:
        rows = list(pool.map(_one, jobs))
    norms = {
        "grip_norm_n": hs.GRIP_NORM_N,
        "grip_norm_sd_n": hs.GRIP_NORM_SD_N,
        "key_pinch_norm_n": hs.KEY_PINCH_NORM_N,
        "key_pinch_norm_sd_n": hs.KEY_PINCH_NORM_SD_N,
        "source": "Mathiowetz et al. 1985, Arch Phys Med Rehabil 66:69, Tables 2 and 4, "
        "men 20-24, right hand",
    }
    for r in rows:
        if "error" in r:
            continue
        if r["scenario"] == "grip":
            r["ratio_to_norm"] = r["force"] / hs.GRIP_NORM_N
        if r["scenario"] == "key_pinch":
            r["ratio_to_norm"] = r["force"] / hs.KEY_PINCH_NORM_N
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"norms": norms, "runs": rows}, indent=1))
    for r in rows:
        if "error" in r:
            print(r["config"], r["scenario"], "ERROR", r["error"])
            continue
        print(
            f"{r['config']:10s} {r['scenario']:6s} con {r['max_contacts']:4d} "
            f"efc {r['max_constraints']:4d} hand {r['max_hand_contacts']:3d} "
            f"selfpen {1e3 * r['max_self_penetration']:6.2f} mm "
            f"posepen {1e3 * r['pose_self_penetration']:6.2f} mm "
            f"objpen {1e3 * r['max_object_penetration']:6.2f} mm "
            f"force {r['force']:8.2f} N {r['force_per_side']} "
            f"halves {r['grip_halves_per_side']} ratio {r.get('ratio_to_norm', '')} "
            f"finite {r['finite']} overflow {r['overflow']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
