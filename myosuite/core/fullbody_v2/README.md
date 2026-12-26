# myofullbody_v2 reference data

The default body and the neck (`enable_neck`) build from the repository alone. The default
(since 2026-12-13) has elastic-tendon leg muscles (`enable_elastic_muscles`), the
`ref_male_pcsa` strength calibration (`strength_calibration`; `ref_male_calf_elastic` before
2026-12-14), the measured toe
dorsiflexion limit (`fix_toe_range`) and the plantar-fascia windlass pulley
(`fix_windlass_pulley`), and since 2026-12-22 the midfoot joint (`enable_midfoot`), the heel
pad (`enable_heel_pad`), the measured stretch curve of the hip extensors
(`fix_hip_extensor_passive`) and the measured trunk centres of mass (`fix_trunk_com`);
`FullbodyV2SpecConfig.rigid()` (model `myofullbody_v2_rigid`) is the
default before that: rigid tendons, no calibration, myo_sim's toe range, no pulley. The tests, the OpenSim comparison suite
(`scripts/verify_fullbody_biomech.py`), the strength calibration
(`scripts/fullbody_v2/make_strength_variants.py`, `calibrate_strength.py`) and the
evaluation (`scripts/eval_fullbody_v2_biomech.py`) need reference data that is not
distributed with the repository: the OpenSim source models, the tables derived from them,
and gait, strength and joint-load data.

## Release checks against human measurements

```bash
python scripts/fullbody_v2/release_checks.py --out OUT [--body NAME] [--set FIELD=JSON ...]
```

runs the tests that compare a body with human data on that body and on the original one
(`myofullbody_v2_native`), and writes `OUT/release_checks.md` and `.json`: pass, fail and
absent per region, the checks independent of the data the body was built from, what only the
original passes, and a verdict per release gate (`not computed` where no check exists). The
tests hold the references and limits; `release_checks.csv` only lists them, so a new check
is a test plus one line there. Accepted errors go into `ACCEPTED` in the script. It needs
the reference data below, two cores and about 12 GB, and exits with 1 unless every gate passes.

## Stepping the elastic body without an environment

`make_env` and the mjlab reset event put the elastic muscles' fibres at static equilibrium.
With a raw `MjModel`, compile with `elastic_muscle.compile_spec`, hold a
`CpuElasticRuntime`, set the pose and run `mj_forward` *before* `CpuElasticRuntime.reset`:

```python
from myosuite.physics import elastic_muscle as em

model = em.compile_spec(spec)
rt = em.CpuElasticRuntime.acquire(model)
data = mujoco.MjData(model)
data.qpos[:] = qpos  # project the joint couplings first
mujoco.mj_forward(model, data)  # actuator_length of this pose
rt.reset(model, data)  # equilibrium fibre lengths, then mj_forward
```

`reset` reads `data.actuator_length`, which a fresh `MjData` holds as zeros. Without the
first `mj_forward` every fibre starts at its minimum length with its tendon stretched (up
to 21 F_max): on the pinned default body that is 111.6 rad/s at both ankles in the first
step, against 3.3 rad/s after a proper reset. The same holds on mujoco-warp: run
`mujoco_warp.forward` before `elastic_muscle_warp.initialize_fiber_lengths`.

## Pointing at the data

Set `MYOSUITE_BIOMECH_REFS` to the reference-data folder. Without it, MyoSuite looks for a
folder `biomech_refs` next to the repository root. `myosuite.core.fullbody_v2.reference_data`
resolves the folder; a missing file raises `MissingReferenceDataError`, which names the file,
the variable and this note. Tests that need the data carry the `biomech_refs` marker and are
skipped, with the variable named in the reason, when it is absent.

```bash
export MYOSUITE_BIOMECH_REFS=/path/to/biomech_refs
pytest myosuite/tests/test_fullbody_v2_*.py
```

Expected layout (paths relative to `$MYOSUITE_BIOMECH_REFS`; `manifest.json` lists every file
with its source, licence and sha256, and `python3 -I validate_manifest.py` checks them):

| Path | Contents |
|---|---|
| `manifest.json`, `validate_manifest.py` | Index and checker |
| `opensim_models/<model>/` | Source `.osim` files (table below) |
| `opensim_models/derived/<model id>/` | Tables OpenSim computes from each model: `muscle_params.csv`, `path_points.csv`, `moment_arms.csv`, `isometric_muscle_force.csv`, `poses.json`, `coordinate_map_myo_sim.json`, Millard curve samples, `joint_reaction/` |
| `opensim_models/myo_sim_muscle_names.json` | myo_sim muscle names per component |
| `myosuite_fullbody_v2/` | Tables extracted for the tests (see "Data files") |
| `joint_strength/`, `joint_loads/`, `passive/`, `gait/`, `tendon/`, `pads/` | Literature tables and datasets used by calibration and evaluation |
| `clips/` | Reference clips fitted to the `myofullbody_v2` bodies, the set training uses: per body family (`myofullbody_v2-5c12d6cdd05920de`, the rigid default's kinematics, and `myofullbody_v2_native`) 8 Camargo 2021 walking clips and 16 KIT locomotion clips, with the root fitted to the stance-foot contacts. Every clip under this folder whose fit matches a body is trained on. The default body's toe range and toe axis, midfoot joint, thoracic spine, carpal rows, forefoot contacts and clavicle length give it another kinematic fingerprint (`a65195c2b04a06ec`), which none of these clips carries: it needs refitted clips |
| `clips_speed_sweep/` | 11 more Camargo treadmill speeds per family (0.5-1.85 m/s), same fit; not trained on unless selected |
| `clips_uncorrected/` | The clips installed before the stance-contact refit, kept to reproduce earlier results; select a set by passing it as the clip root or by pointing `MYOSUITE_BIOMECH_REFS` at an overlay whose `clips` links to it (each set's `README.md`) |

## Source models

| Model id | Model | Citation | Download | Licence (manifest) | Licence text staged |
|---|---|---|---|---|---|
| `rajagopal2016` | `Rajagopal2016.osim` (opensim-models @ d9b05d47) | Rajagopal A, Dembia CL, DeMers MS, Delp DD, Hicks JL, Delp SL (2016) IEEE Trans Biomed Eng 63(10):2068-2079, doi:10.1109/TBME.2016.2586891 | https://github.com/opensim-org/opensim-models (`Models/Rajagopal/`); original release https://simtk.org/projects/full_body | MIT (SimTK full_body project licence, Copyright (c) 2015 Stanford University) | None. Neither the opensim-models copy (`README.txt`, no LICENSE file in that repository) nor the SimTK archive (`FullBodyModel-4.0.zip`) contains a licence text; the SimTK project page names an "MIT Use Agreement" without its text |
| `mortensen2018_neck` | `HYOID_1.2_ScaledStrenght_UpdatedInertia.osim` | Mortensen JD, Vasavada AN, Merryweather AS (2018) PLoS ONE 13(6):e0199912, doi:10.1371/journal.pone.0199912 | https://simtk.org/projects/neckdynamics; staged copy from https://github.com/MyoHub/myoconverter @ cadf3805 (`models/osim/Neck6D/`) | MIT | `opensim_models/neck_mortensen2018_hyoid/license` (reproduced below) |
| `mobl_arms` | `MOBL_ARMS_fixed_41.osim` (MoBL-ARMS, OpenSim 4.1 release) | Saul KR et al. (2015) Comput Methods Biomech Biomed Engin 18(13):1445-1458, doi:10.1080/10255842.2014.916698; Holzbaur KRS, Murray WM, Delp SL (2005) Ann Biomed Eng 33(6):829-840; McFarland DC et al. (2019) J Biomech Eng 141(5):051006 | https://simtk.org/frs/?group_id=657 (`MobL_ARMS_OpenSim41_unimanual_tutorial.zip`) | BSD-3-Clause, non-commercial use only, citation required | None |
| `second_hand` | `2nd_Hand_Model_Mass.osim` | SimTK project `hand_muscle`; the model files name no publication | https://simtk.org/projects/hand_muscle | Unknown | None |
| `christophy2012_lumbar_c210` | `Lumbar_C_210.osim` | Christophy M, Faruk Senan NA, Lotz JC, O'Reilly OM (2012) Biomech Model Mechanobiol 11(1-2):19-34, doi:10.1007/s10237-011-0290-6 | https://simtk.org/frs/?group_id=567 (`Lumbar_C_210.osim`) | MIT (Copyright (c) 2010 University of California at Berkeley) | None |

## Data files

`reference_data.DATA_FILE_LOCATIONS` records where each table extracted from an OpenSim
model lives; moving one is a change of its entry plus moving the file. "Build" names the
pass that reads a file when the model is built.

| File | Where | Derived from | Read by |
|---|---|---|---|
| `opensim_muscle_params_rajagopal2016.csv` | package | `rajagopal2016` | build: elastic muscles (default-on); tests |
| `neck_skeleton.json`, `neck_muscles.csv`, `neck_path_points.csv` | package | `mortensen2018_neck` | build: neck (opt-in); `strength_variants.strength_group`; tests |
| `opensim_muscle_params_mobl_arms.csv` | external | `mobl_arms` | tests and `opensim_params.load_muscle_params` (all sources) |
| `opensim_muscle_params_second_hand.csv` | external | `second_hand` | as above |
| `opensim_muscle_params_christophy2012_lumbar_c210.csv` | external | `christophy2012_lumbar_c210` | as above |
| `wrapping_rajagopal_refs.json`, `wrapping_rajagopal_knee_pose.json` | external | `rajagopal2016` (OpenSim 4.5.2 sweeps) | tests |
| `muscle_params_native.csv`, `muscle_params_curves.json` | package | fitted by `muscle_params.regenerate_tables` from `mobl_arms`, `second_hand` and `christophy2012_lumbar_c210` | build: native muscle parameters (default-on) |
| `opensim_sources.json` | package | model names, citations, myo_sim muscle names | build: native muscle parameters (default-on), elastic muscles |
| `ligaments.json` | package | literature; the seven knee strands are placed from Lenhart et al. 2015 (opensim-jam `lenhart2015.osim`) | build: ligaments (default-on) |
| `spine_params.json` | package | literature; level rhythm and wrap values from `Lumbar_C_210.osim` | build: flexible spine (opt-in) |
| `scapula_params.json`, `midfoot_params.json`, `flex_pads_params.json` | package | literature and this project's fits | build: midfoot (default-on), scapula glide, flex pads (opt-in) |
| `slow_twitch_fractions.csv` | package | Uchida et al. 2016 compilation | build: elastic muscles (default-on, through `load_muscle_params`); tests |
| `strength_variants.json` | package | fitted by `scripts/fullbody_v2/make_strength_variants.py` | build: strength calibration (default-on, `strength_calibration`); `strength_variants.strength_variant` |
| `wrapping_mujoco3_lengths.json` | package | myo_sim on MuJoCo 3.11 | tests |

## Regenerating the tables

The derived OpenSim tables are written in an OpenSim 4.5 environment (not the project venv):

```bash
python scripts/fullbody_v2/opensim_reference_tables.py --osim <model>.osim \
    --model-id <model id> --out-dir "$MYOSUITE_BIOMECH_REFS/opensim_models/derived"
```

The v2 tables are then rewritten from them, each to its location in `DATA_FILE_LOCATIONS`
(the inputs' sha256 are checked against `manifest.json`):

```bash
python -c "
from myosuite.core.fullbody_v2.data import neck_params, opensim_params
from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
for s in ('rajagopal2016', 'mobl_arms', 'second_hand', 'christophy2012_lumbar_c210'):
    opensim_params.regenerate_tables(biomech_refs_root(), source=s)
neck_params.regenerate_neck_tables()
"
python -c "
from myosuite.core.fullbody_v2 import muscle_params
from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
muscle_params.regenerate_tables(biomech_refs_root())
"
```

After rewriting an external table, update its `sha256` and `size_bytes` in `manifest.json`.
The two `wrapping_rajagopal_*.json` files have no generator in the repository: each records
the OpenSim 4.5.2 settings it was computed with.

## Third-party notices

### MoBL-ARMS upper-limb model: non-commercial use only

The arm muscles of `myofullbody_v2` come from the MoBL-ARMS Dynamic Upper Limb model
(https://simtk.org/projects/upexdyn), through `myo_sim` and through
`muscle_params_native.csv` and `muscle_params_curves.json`, whose arm rows are fitted to it.
Both files are read when the default body is built. The SimTK project page licenses MoBL-ARMS
under BSD-3-Clause terms for **non-commercial use only**, asks for citation, and requires a
separate licence for commercial use. The download holds no licence file, so its text is not
reproduced here.

Treat every body built by this package, and files derived from one, as limited to
non-commercial use, although the code is Apache-2.0. Cite the arm model as "modified from Saul
et al. (2015) as described by McFarland et al. (2019)" (references in the table above).

### 2nd Hand model: licence not known

The rows of the small finger muscles in the same two files are fitted to the 2nd Hand model
(`second_hand`; the arm model does not contain these muscles). Its
archive holds no licence and none was found when it was obtained. Check the licence before
redistributing the body.

### Mortensen et al. (2018) head and neck model

`neck_skeleton.json`, `neck_muscles.csv` and `neck_path_points.csv` are derived from
`HYOID_1.2_ScaledStrenght_UpdatedInertia.osim`, "Musculoskeletal Model of Head and Neck
Suitable for Dynamic Simulations" by Jonathan Mortensen (University of Utah, Department of
Mechanical Engineering), described in Mortensen JD, Vasavada AN, Merryweather AS (2018) "The
inclusion of hyoid muscles improve moment generating capacity and dynamic simulations in
musculoskeletal models of the head and neck", PLoS ONE 13(6):e0199912,
doi:10.1371/journal.pone.0199912. Downloaded from https://simtk.org/projects/neckdynamics
(the copy used is the one in https://github.com/MyoHub/myoconverter at commit cadf3805,
`models/osim/Neck6D/`). Its licence file reads:

> MIT Use Agreement
>
> Copyright (c) 2018 Permission is hereby granted, free of charge, to any person obtaining a
> copy of this software and associated documentation files (the "Software"), to deal in the
> Software without restriction, including without limitation the rights to use, copy, modify,
> merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
> persons to whom the Software is furnished to do so, subject to the following conditions: The
> above copyright notice and this permission notice shall be included in all copies or
> substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
> ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
> COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
> CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE
> OR OTHER DEALINGS IN THE SOFTWARE.

### Rajagopal et al. (2016) full-body model

`opensim_muscle_params_rajagopal2016.csv` is derived from `Rajagopal2016.osim`
(opensim-models @ d9b05d47), Rajagopal A, Dembia CL, DeMers MS, Delp DD, Hicks JL, Delp SL
(2016) "Full-body musculoskeletal model for muscle-driven simulation of human gait", IEEE Trans
Biomed Eng 63(10):2068-2079, doi:10.1109/TBME.2016.2586891. The SimTK project
(https://simtk.org/projects/full_body) lists an "MIT Use Agreement"; its text and copyright
line have not been located, so this notice is incomplete.
