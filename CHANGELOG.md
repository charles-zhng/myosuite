# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

Changes since **v3.1.0** (2026-11-11).

### Added

* **Back-muscle sizes from MRI of young adults for `myofullbody_v2` (`fix_back_muscle_area`, default off, needs `enable_thoracic_spine` and the `ref_male_pcsa` calibration).** Measured as volume per vertebra height, the erector spinae and multifidus have 4-10 cm2 per side from T8 to L4 against 13-28 cm2 in young adults (Marras et al. 2001; McGill et al. 1993; Pai et al. 2021). The `back_muscle_area` pass fits one area factor per muscle group to the scans, lets single fascicles deviate as little as brings every vertebra inside their range, and gives all back muscles one force per area that keeps the trunk extension strength: 36.8 instead of 97.4 N/cm2. Paths and fibre lengths are unchanged. The whole erector spinae then has 550 ml per side against 572 +- 99 ml (Riem et al. 2026, held out; 114 ml before). In a trunk lean of 40 deg the lumbar erectors work at 18 % instead of 29 % of maximum, but the standing L4-L5 load rises from 829 to 1060 N, above the measured 445-1000 N, the load at 40 deg stays at 1.5 times standing (at least 2 measured), and the passive back-muscle moment in full flexion rises from 159 to 262 N m. `scripts/fullbody_v2/back_muscle_area.py` rewrites the table.
* **Measured damping of the real shoulder rotation for `myofullbody_v2` (`fix_shoulder_damping`, needs `segment_passive_params`, default off).** `elv_angle` keeps an unsourced 1.05 N m s/rad, which resists a swing across the plane of elevation with 1.05 / sin²(elevation): 35 N m s/rad at 10 deg, against 0.4 for the relaxed hanging arm (Minetti et al. 2020, 12 men) and 0.46-0.61 for the relaxed abducted arm (Lipps et al. 2020, 11 people). The `shoulder_damping` pass replaces the damping of `elv_angle`, `shoulder_elv` and `shoulder_rot` by nine damping-only tendons per arm, which give 0.4 N m s/rad for a swing in any direction and 0.33 for axial rotation in every posture, on CPU and MuJoCo Warp. The body gets 18 more tendons; joints, actuators and observations are unchanged.
* **Tendon stretch of the vasti from ultrasound for `myofullbody_v2` (`fix_vasti_tendon_strain`, needs `enable_elastic_muscles`, default off).** The vastus lateralis tendon stretches 7.6 mm from rest to full activation, against 23.7 mm (Kubo et al. 2013, 100 men), 27 mm (Stafilidis et al. 2005, 12) and 19.6 mm (Sasajima et al. 2026, 15) by ultrasound. The `vasti_tendon` pass sets the tendon strain at peak force of the three vasti to 0.132 instead of 0.049, which gives the studies' weighted mean, 23.5 mm. No torque was used to set it.
* **Quadriceps tendon over the trochlear cartilage for `myofullbody_v2` (`fix_quadriceps_tendon_path`, default off).** The cylinder the quadriceps tendons wrap in deep flexion follows the bone. The `quadriceps_path` pass adds the measured cartilage (2.60 mm) and half the tendon (5.77 mm thick) to its 25 mm radius. It raises the quadriceps moment arm from about 75 deg of knee flexion, and also the passive knee extension moment, so it is separate from `fix_vasti_tendon_strain`.
* **Release checks of `myofullbody_v2` bodies (`scripts/fullbody_v2/release_checks.py`).** Runs the tests that compare a body with human measurements on that body and on the original one, and reports pass, fail and absent per region, regressions against the original, and a verdict per release gate. Harbo 2012's isometric strengths, whose joint angles the paper does not state, are reported and decide no check. Knee extension is judged at 30-90 deg of true knee flexion against men whose knee angle was measured during the effort (Lanza et al. 2017 and 2019, Kooistra et al. 2007, Bakenecker et al. 2020, Tsaopoulos et al. 2011; mean +- 2 SD), in place of the angle bands of a pooled norm at dynamometer angles. No body changes.
* **Walking without motion data: presets `fullbody_v2_motion_free` and `fullbody_v2_motion_free_metabolic` of `myoFullBodyDirectionalV2-v0` (CPU and mjlab).** The body walks straight ahead at 1.25 m/s, rewarded for the velocity of its centre of mass (flat within 0.15 m/s of the command), staying up and low muscle effort (the tracking task's activation or metabolic cost), and charged for joint-limit torque in N m (`reward.limit_torque`, the measure of `myosuite.terms.joint_limits`; it excludes the priced `effort.limit_torque`); a fall or turning more than 60 deg away ends the episode. Episodes start in the standing pose with small joint noise and a start speed between rest and the command, and the excitations carry motor noise of the size of isometric force variability. No term, start pose or observation comes from recorded motion. New config fields, all neutral by default: `reward.speed_of`, `reward.speed_tolerance`, `reward.alive`, `reward.limit_torque`, `failure.min_facing`, `reset.pose_noise`, `reset.num_poses`, `reset.initial_speed`, `motor_noise`; new terms in `myosuite.terms.locomotion`. The default preset's rewards, observations and dynamics are unchanged; every `DirectionalTaskCfg.fingerprint()` changes, because the config has new fields.
* **Off-policy trainer `training/td3`.** FastTD3 (large batches, distributional twin critic) for registered mjlab tasks. The reuse of each transition is a config value, so the updates per vectorised step follow from the number of envs. Runs resume after a preemption. The PPO comparison on the four benchmark tasks has not been run. `scripts/slurm/fullbody_v2/motion_free_td3.sh` trains the preset above.
* **Scoring a walk without a reference clip.** `scripts/record_motion_free.py` records CPU episodes of a policy and `scripts/score_motion_free.py` compares them with cohort data (joint angles, moments and powers, ground forces, stance, step length and frequency, centre of pressure, EMG shape, net metabolic power) under pass rules fixed in the script. The rollout functions of `scripts/eval_fullbody_v2_biomech.py` accept a task without a reference motion, and on a midfoot body the foot force behind the gait events now includes the forefoot.
* **Iliocostalis and spinalis thoracis for `myofullbody_v2` (`enable_iliocostalis_spinalis`, default off, needs `enable_thoracic_spine`).** Christophy 2012's torso lacks the two erectors that stay in the thorax. The `iliocostalis_spinalis` pass adds three fascicles of each per side (`ICT_R3_R9_r` ... `SPT_T5_T12_l`, 12 actuators), rib to rib and spinous process to spinous process on the model's own bones, with fibre lengths and cross-sections of a dissected man (Bayoglu et al. 2017) multiplied by 1.74, the living over his transversospinalis area at T7-T11: 0.99 and 1.23 cm2 per side. Moment arms are not fitted (2.6-3.0 and 3.8-5.0 cm). Paraspinal area at T8 and T9 rises from 5.3 and 6.2 to 7.6 and 8.3 cm2 per side (about 13 measured), standing L4-L5 compression falls from 829 to 700 N (in vivo 445-1000 N), and its ratio at 40 deg of trunk lean rises from 1.36 to 1.69 (at least 2 measured, still too low). Lumbar strength, neutral stiffness, the specific tensions refitted with the option and all other actuators are unchanged.
* **Trunk slices' centres of mass at their measured distance from the spine for `myofullbody_v2` (`fix_trunk_com`, needs `enable_thoracic_spine`; on in the default since 2026-12-22, see Changed).** The thoracic bodies keep the fore-aft line of myo_sim's one-piece torso, so the centre of mass of the T1-T10 slices lies 34-55 mm in front of the vertebral body, against 8-45 mm by CT (Pearsall et al. 1996, 4 adults) and -14 to 37 mm by biplanar radiographs (Fasser et al. 2021, 145 adults; both read off its Figure 3B, `myosuite.biomechanics.trunk_com_refs`). The `trunk_com` pass moves the T1-L5 centres of mass to the mean of the two. The gravity moment on the total thoracic angle in the standing pose falls from 10.4 to 8.4 N m. Masses, inertias about the centre of mass, joints, muscles and the kinematics are unchanged.
* **Hip capsule limits in combined positions for `myofullbody_v2` (`fix_hip_capsule`, default off).** The four straight capsule strands per hip, placed at estimated attachments, never reach 5 N m of internal-rotation resistance and leave the flexed hip almost free to rotate inward: at hip and knee 90 deg all passive structures together give 2.2 N m at the 40 deg joint limit, while the capsule of cadaver hips gives 5 N m at 21 deg (van Arkel et al. 2015, 8 hips) and passive rotation ends at 18-20 deg (Palit et al. 2024, 9 hips). The option replaces them by nine pull-only fixed tendons per hip (`lig_hip_envelope_*`), cubic in the overshoot, fitted to van Arkel's rotation at 5 N m in 28 combinations of flexion and ab/adduction and to the ab/adduction limits. The extension element `enable_hip_capsule` is unchanged. Changes the passive hip moment, so trained policies are tied to the body they were trained on.
* **Passive stretch curve of the hip extensors for `myofullbody_v2` (`fix_hip_extensor_passive`, needs `enable_elastic_muscles`; on in the default since 2026-12-22, see Changed).** The hamstrings and gluteus maximus carry OpenSim's default passive curve (peak isometric force at a fibre strain of 0.7) and give 54 N m of passive hip extension moment at hip 60, knee 15 deg against 9 N m measured (Silder et al. 2007; Riener & Edrich 1999). The option widens the curve to a strain of 1.40, one value for all of them, fitted to Silder's hip moment. Held out: the straight leg raise goes from 1.49 to 0.49 N m/deg over 20-50 deg and from 104 to 34 N m at 79 deg (Marshall & Siegler 2014, 45 men: 0.47 +- 0.15 and 43.6 +- 23.6). The moment at hip 45-60, knee 15 deg stays 2-4 times too large (strict xfail). Active curves, paths, fibre and tendon lengths and peak forces are unchanged.
* **Joint-limit torque cost for the motion-tracking task (in the v2 task's default preset since 2026-12-22, see Changed).** `EffortCfg.limit_torque` charges the torque that joint limits carry, as moments on anatomical angles (a spinal level's torque counts with its share of the region's total angle), on the CPU env (`effort_limit_torque`) and as the mjlab term `mdp.limit_torque`; both call `myosuite.terms.joint_limits.joint_limit_torque`. Each joint's price is the marginal mean squared activation of supplying the moment with muscles where the strongest one is fully active (`activation_prices`, computed from the body), so at the activation cost's weight, hanging on a limit never costs less than holding the joint. New preset `fullbody_v2_activation_limit`: `fullbody_v2_activation` with that cost at the same weight. `training/supermimic` predicts the cost with the world model, next to the foot touch, and differentiates it. Defaults, existing presets (fingerprints unchanged), observations, actions and checkpoints are unchanged.
* **Training on the midfoot body with the heel pad.** `training/supermimic` gets the body `myofullbody_v2_midfoot_heel_pad` (`enable_midfoot` and `enable_heel_pad`). The heel pad changes contact parameters only, so the body takes the midfoot body's clips and subject records, has its observation and action sizes, and its `biomech_args` carry the pad to the biomechanics evaluation and the joint-kinetics scoring.
* **Heel-pad compliance for `myofullbody_v2` (`enable_heel_pad`; on in the default since 2026-12-22, see Changed).** The calcaneal sole capsules `foot_col1/3_{r,l}` get a fitted `solimp` (d0 0.102, width 25.0 mm) and a 6.7 mm margin, so the heel compresses 7.7 mm at standing load and 10.4 mm at 1.1 BW (measured 7.8 mm, Matsumoto 2025; 10.3 and 10.8 mm, Wearing 2014 and Teng 2022) instead of 1.8 and 2.5 mm, and the calcaneus sits 16.9 mm above the floor at first contact (16.9 +- 2.3 mm measured). Contact parameters only: the kinematic fingerprint, the clips and the default body are unchanged. Without `enable_midfoot` the capsules' front ends under the metatarsal bases take the same law.
* **Training and clip fitting on the midfoot body (`enable_midfoot`; on in the default since 2026-12-22, see Changed).** Subject-scaled bodies can be derived on the midfoot body (`subject_body(..., base=FullbodyV2SpecConfig(enable_midfoot=True))`); the forefoot, its contact capsules and the toes scale with the foot, and a record derived on the rigid foot is refused there. The touch observation and the `contact` reward of the motion-tracking task include the forefoot (`MimicModelCfg.foot_bodies` heel, forefoot and toe per foot: 6 touch values instead of 4) on that body only; `policy_dims` / `observation_dims` take the number of touch bodies. `training/supermimic` gets the body `myofullbody_v2_midfoot`. Static standing (`standing_energetics`) treats the midfoot joints as compliant (linearised passive moment, re-solved posture) and lets the heel, forefoot and toe pad bear load. The van der Zee marker fit (`scripts/mimic/retarget_vdz_markers.py`) puts the fifth-metatarsal marker and sole point on the forefoot and sets each frame's midfoot angle from the belt load on that foot, its centre of pressure and the fitted toe angle (`arch_state` at the quasi-static equilibrium, unloaded in swing), because the foot markers do not determine it. The Koelewijn marker fit (`retarget_koelewijn_markers.py`) does the same in single support. `trajectory_contacts.foot_bodies` gives a body's foot bodies. The default body's observations, actions, rewards and fingerprint are unchanged.
* **Midfoot arch-rise element for `myofullbody_v2` (`enable_midfoot`; on in the default since 2026-12-22, see Changed).** The Chopart hinge's linear 22.73 N m/rad spring is replaced by a pull-only fixed tendon `lig_midfoot_dorsal_{r,l}` that is slack for the first 4.6 deg of arch rise and then stiffens with a cubic term of 25767 N m/rad^3, both fitted to the unloaded passive toe moment (Wisdish et al. 2025) through the windlass; the plantar ligament `lig_midfoot_plantar_{r,l}` now carries the whole flattening stiffness, 353.91 N m/rad (Welte et al. 2018, toes plantarflexed). The unloaded toe moment at 10 / 20 / 30 / 40 / 50 deg goes from 0.19 / 0.35 / 0.46 / 0.59 / 0.75 N m to 0.02 / 0.05 / 0.14 / 0.54 / 1.20 N m (measured 0.00 / 0.04 / 0.25 / 0.55 / 1.11) and lies inside the curve shifted by one slack-angle SD at every stored angle of the measured curves; the loaded arch is unchanged. `arch_state` now returns the first equilibrium from the neutral arch, so the springs' slack range resolves to its end nearest neutral. The default body, its fingerprint and the parity baselines are unchanged.
* **Midfoot arch calibrated to in-vivo arch and toe measurements for `myofullbody_v2` (`enable_midfoot`; on in the default since 2026-12-22, see Changed).** The Chopart hinge's 140.6 N m/rad spring matched a cadaver foot stiffness (Ker et al. 1987, 481 N/mm, read through Venkadesan et al. 2017) with navicular drop as the displacement, which is not what Ker measured; it let the arch angle open 6.6 deg from relaxed to 1 BW with the toes plantarflexed (Welte et al. 2018, 9 adults: 2.85 +- 0.75 deg), gave an unloaded passive toe moment of 0.81 / 1.46 / 1.90 / 2.30 / 2.82 N m at 10-50 deg (Wisdish et al. 2025: 0.00 / 0.04 / 0.25 / 0.55 / 1.11 N m) and loaded the fascia past its mean failure load (Kitaoka et al. 1994, 1189 N) at 2.5 BW with the toes up. The spring now has two parts, both fitted: 22.7 N m/rad in both directions (to Wisdish's unloaded curve, through the windlass) and a pull-only plantar ligament `lig_midfoot_plantar_{r,l}` (fixed tendon on the midfoot angle) adding 331.2 N m/rad while the arch flattens (to Welte's toes-plantarflexed trials). Result: toe moment 0.19 / 0.34 / 0.46 / 0.58 / 0.75 N m, arch opening 2.85 deg (plantarflexed) and 2.73 deg (dorsiflexed toes, held out; measured 2.55 +- 0.9), fascia 675-1118 N at 2.5 BW. `ArchState.mla_angle` gives Welte's arch angle; `test_fullbody_v2_midfoot_arch.py` checks these. The fascia is unchanged. The default body, its fingerprint and the parity baselines are unchanged; `fix_toe_passive_moment` remains the rigid-arch alternative and is still refused with `enable_midfoot`.
* **Passive toe moment of the unloaded foot at its measured value for `myofullbody_v2` (`fix_toe_passive_moment`, default off).** Without the midfoot joint the plantar-fascia strand `lig_PF_{r,l}` acts on the toe hinge alone, taut at 0 deg with the isolated aponeurosis' stiffness, so the relaxed, unloaded toes resist dorsiflexion with 2.5 / 4.6 / 6.1 / 7.4 / 9.1 N m at 10-50 deg (ankle neutral) against 0.0 / 0.03 / 0.17 / 0.54 / 1.08 N m measured for hallux plus lesser toes (Wisdish et al. 2025, J Exp Biol 228:jeb249816; the hallux alone agrees with Henry et al. 2020 and Heng et al. 2016), more than the long toe extensors can overcome at 20 deg. The new `toe_passive` pass refits the strand after scaling: slack to the measured 16.2 deg slack angle, then a polynomial through the measured moment minus the body's other passive moment (values in `data/toe_passive_params.json`), giving 0.03 / 0.10 / 0.27 / 0.59 / 1.15 N m. Only the two fascia strands change; the kinematic fingerprint is unchanged, so clips stay valid. Policies trained without it see a different toe joint.
* **Swing-foot ground contacts as a realism measure.** `rollout_record.swing_contacts` reports, per foot, the swing phases (toe off to the next heel strike), how many hold a contact (vertical ground force over 5 % BW), each contact's peak (BW), duration and time in the swing, and the share of swing time with any force over `SWING_FLOOR_BW` (0.01 BW; a simulated foot off the ground carries exactly zero force). `eval_fullbody_v2_biomech.py` writes it per backend (`swing_contacts`, JSON and Markdown), and `score_joint_kinetics.py` adds contacts per swing, the median peak and the force share per foot to each run's headline (`swing_contacts_<side>:`) and a group table.
* **Scoring a rollout against its van der Zee 2022 clip's own trial in `scripts/score_joint_kinetics.py`.** A rollout whose clip is a van der Zee marker fit (refit metadata `dataset: vanderzee2022`) is now scored against that trial (`vdz_trial`, the whole trial's right strides of the authors' Visual3D export, `vanderzee2022.export_cycles`) instead of the default Camargo AB06 trial, with the same moment, power and clip-phase measures and the population sets. It also gets `vdz_trial_signals`: per foot and axis the r, R² and RMSE of the ground force against the trial's belts (cycle means, and per sample on the trial's clock), the single-support centre of pressure ahead of the ankle through stance against the belts', and the stance fraction; and `vdz_clip_check`, the mid-stance plate check of the clip. Camargo runs are scored as before.
* **Reference-clip plate check in `scripts/score_joint_kinetics.py`.** Each run of a Camargo clip gets `camargo_clip_consistent` (next to `camargo_trial_valid_target`) and `camargo_clip_check`: over 25-60 % of stance, in single support, the centre of pressure and ankle moment the clip's motion implies on the rollout's body against the trial's plate (relative to the posed talus) and inverse dynamics (`clip_consistency.midstance_plate_check`). A clip is flagged when either differs by more than two between-subject SDs of the van der Zee 2022 measurement at 1.25 m/s (23 mm, 0.155 N m/kg; `vanderzee2022.midstance_spread`); flagged groups are listed in `inconsistent_clip_groups` and marked ‡ in the Markdown table. No score value changes. All three AB07 treadmill clips are flagged (implied centre of pressure 51-62 mm behind the plate's; `test_camargo_clip_plates.py`, strict xfail).
* **Medial gastrocnemius tendon slack from its in-vivo slack angle for `myofullbody_v2` (`fix_calf_slack`, default off).** On the default body the relaxed medial gastrocnemius reaches its slack length at -6.8 deg of ankle angle with the knee at 20 deg and at -16.3 deg with the knee extended, and bears 1 % of its peak force only from -1.3 deg at 20 deg knee flexion, against -10.96 +/- 3.48 deg measured there (Wang et al. 2021, 10 adults) and -20.7 +/- 6.7 / -22.1 +/- 7.4 deg by elastography with the knee extended (Hirata et al. 2015, 9 adults; Miyamoto et al. 2018, 20 men). The `calf_slack` pass re-solves the tendon slack length of both medial gastrocnemii so that the slack length falls at Wang's mean (390.58 -> 387.75 mm); the knee-extended slack angle then is -20.0 deg and the 1 % onset at 20 deg knee flexion -5.0 deg. Paths, optimal fibre lengths, peak forces, curves and the other muscles are unchanged, and so is the kinematic fingerprint; lateral gastrocnemius and soleus already lie in the measured ranges. Measured with the option on: plantarflexion peak 225.9 N m at knee 0 deg (225.0) and 175.5 N m at 90 deg (171.1), median model over the Anderson 2007 norms 1.89 (1.85, already outside the band), MVC tendon strain of the medial gastrocnemius 4.8 % (4.7 %), median RMS error against Silder 2007's passive ankle curves 2.98 N m (2.86); refitting `ref_male_pcsa` on it would move the leg specific tension from 28.38 to 28.27 N/cm2, so the record is not refitted. Hoang et al. 2007's slack length a quarter up the length range stays a strict xfail on both bodies: on the model's path it would put the knee-extended slack angle beyond -60 deg.
* **Thoracic transversospinalis for `myofullbody_v2` (`enable_thoracic_extensors`, needs `enable_thoracic_spine`; on in the default since 2026-12-16, see Changed).** The `thoracic_extensors` pass adds semispinalis thoracis, the thoracic multifidus and the rotatores, which Christophy 2012's torso lacks, as one 3-segment fascicle per insertion vertebra T1-T11 per side (`TS_T1_T4_r` ... `TS_T11_L2_l`, 22 actuators). Each runs through a site per vertebra at the measured transversospinalis centroid (4.2-4.8 cm behind the vertebral body; Anderson 2012, 100 adults, QCT; Pai 2021, MRI), and every fascicle has the PCSA that gives the measured 2.2-3.1 cm2 per side at each slice, its peak force the trunk specific tension times that area under `ref_male_pcsa`. With the option the default's quiet-standing L4-L5 compression falls from 1585 N to 820 N (in vivo 445-1000 N); trunk extension strength rises 0.4 % at L5-S1 (4.6 % in the strength-calibration protocol), other trunk strengths by under 1.5 %, and neutral passive stiffness is unchanged. Other actuators are unchanged.
* **Measured intervertebral moment-rotation curves for `myofullbody_v2` (`fix_spine_passive`; on in the default since 2026-12-16, see Changed).** The `spine_passive` pass sets the polynomial spring of every articulated level hinge (lumbar, thoracic and, with `enable_neck`, cervical) to Zhang et al. (2020)'s meta-regressed cadaver curve for its joint and axis (45 studies, about 1648 joints), replacing the Yamamoto 1989 lumbar springs, the thoracic pass's lumped Liebsch 2017 stiffness and the neck source's linear bushings. The thoracic levels with ribs on the sternum are scaled per axis (x2.02 FE, x2.09 LB, x1.67 AR) so the coupled thoracic column keeps Liebsch's intact T1-T12 range at +-2 N m. `spine_passive_preload` adds Zhang's compression term with a constant preload of that multiple of the weight above each level (default 0, the pure-moment test). Ranges, couplings, damping and actuators are unchanged.
* **Toe (MTP) axis through the metatarsal head centres for `myofullbody_v2` (`fix_toe_axis`; on in the default since 2026-12-16, see Changed).** myo_sim's toe hinge lies 21.3 mm from the centre of the first metatarsal head (radius 10.3 mm; 16.7 mm distal and 5.8 mm low) and 9.5 mm from the fifth, outside both heads, while the first MTP's centre of rotation lies inside the head (Shereff et al. 1986; biplanar videoradiography of walking, Welte et al. 2023). With the heel up 55-62 deg and the toes at the 41 deg walking peak, the offset puts the toe tips 12-14 mm into the floor. The pass puts the hinge on the line through the sphere-fitted centres of the first and fifth metatarsal heads of the foot mesh (in the sagittal-transverse plane: 24.8 instead of 35.5 deg from mediolateral, 23.6 mm above the sole); the toes body, its geoms, insertion sites and masses stay. The tendon and fascia path sites next to the joint (`edl`, `ehl`, `fhl`, `fdl`, `lig_PF`) move with the hinge by the rigid motion that takes myo_sim's axis onto the new one, so every toe moment-arm curve is myo_sim's (fascia 8.4-6.6 mm over 30 to -70 deg, inside the 5.9-9.2 mm metatarsal-head radii; `edl` -3.6 to -7.2 mm, an extensor over the whole range); the fascia stays taut at neutral (slack 196.9 -> 178.8 mm). With `fix_forefoot_contacts` the sole capsules end where the plantar plate begins (19 mm plate, Johnston 1994 / Deland 1995, from the phalanx base one head radius in front of the axis: 8.7 mm medial, 9.7 mm lateral behind it), so the sole under the heads is the toes' metatarsal-head capsule only. Replaying the van der Zee clips at the same joint angles raises the late-stance toes by 13.5 mm (median); midstance foot height is unchanged. `myosuite/tests/test_fullbody_v2_foot_bones.py` checks the axis; the foot contact, windlass, toe-muscle and quiet-stance tests have cases with the option. With the heel raised 5 deg the shortened sole capsules are 0.77-0.86 mm above the floor, within the contact tests' 1 mm, 9.6-10.7 mm behind the axis (criterion 3 mm): a strict expected failure. The joint is part of the kinematic fingerprint, so clips must be refitted for a body with this option.
* **Measured optimal fibre lengths of subscapularis and supraspinatus for `myofullbody_v2` (`fix_shoulder_fibre_lengths`; on in the default since 2026-12-16, see Changed).** MoBL-ARMS gives 87.3 and 68.2 mm; Vila-Dieguez et al. 2026 (12 donors, normalised to 2.7 um) give 63.6 and 56.5 mm and Zhang et al. 2024 (20 adults, in vivo DTI) 61.8 and 59.8 mm. The `shoulder_fibres` pass sets the normalised cadaver values on both sides and re-solves tendon slack so the neutral fibre length is kept; paths, length ranges and peak forces are unchanged, and `ref_male_pcsa` raises their cross-sections by 1.37x and 1.21x. Teres major and the other shoulder muscles are not changed (single or disagreeing measurements; `upper_limb_refs.SHOULDER_FIBRE_REFS`).
* **Clavicles at the measured adult male length for `myofullbody_v2` (`fix_clavicle_length`; on in the default since 2026-12-14, see Changed).** myo_sim's clavicle (MoBL-ARMS) is 131.2 mm end to end against 156 +- 9 mm by CT in 50 men of mean stature 171 cm (Yang et al. 2017) and 161 +- 11 mm on radiographs (McGraw et al. 2009), which holds the shoulder girdle medial: the scapular landmark centroid lies 102.8 mm lateral of the sternal notch against 138.5 +- 11.0 mm in 200 standing shoulders (upright CT, Matsumura et al. 2020). The pass scales both clavicles along their long axis to 155.0 mm (the CT mean at the model's 1.70 m), moving scapula and arm 24 mm laterally as one (scapula centroid 130.0 mm; biacromial breadth 342 -> 391 mm); clavicle retraction and elevation stay in the measured ranges (25.1 -> 21.3 and 14.3 -> 12.4 deg). Muscles whose neutral path length changes keep their optimal fibre length and their neutral fibre length (tendon slack shifted). Glenohumeral cadaver-protocol moment arms of the deltoid, latissimus and teres major are unchanged to 0.1 mm. Default body: flexion 70.9 -> 69.5 N m (Aronis, 69.6 +- 12.4), adduction 94.1 -> 93.5 (92.6 +- 11.2), abduction 69.7 -> 72.6 (Holzbaur, 73.5) and 62.0 -> 59.5 (Harbo, 64.9); glenohumeral load at 90 deg flexion with 2 kg 161.6 -> 158.9 %BW, at 90 deg abduction unloaded 102.9 -> 98.4 %BW. The uncalibrated elastic body changes by at most 2.3 N m. `myosuite.biomechanics.shoulder_girdle_refs` measures the girdle on bone-mesh landmarks against these studies (`test_fullbody_v2_shoulder_girdle.py`). Clavicle mass grows with its volume (+0.03 kg each). The kinematic fingerprint changes, so clips must be refitted for a body with this option.
* **Metabolic effort cost, correlated motor noise and target noise for the motion-tracking task (all opt-in).** `EffortCfg.metabolic` charges the muscles' Umberger (2010) metabolic power per body mass (`myosuite.terms.metabolic_effort`: the state of `metabolics.mujoco_muscle_inputs` from batched NumPy or torch arrays, elastic muscles included, differentiable), on the CPU env and as the mjlab term `mdp.metabolic_power`; new preset `fullbody_v2_metabolic` (that cost plus a small mean squared activation, no wasted torque). `MotorNoiseCfg.correlation_s` makes the signal-dependent noise an Ornstein-Uhlenbeck process at the control step, reset from its stationary distribution with `np_random` on the CPU, and `MotorNoiseCfg.isometric_force_cv()` sizes it to measured isometric force variability (`myosuite/tests/test_motor_noise_isometric.py`); `MimicTaskCfg.noise.motor` applies it on both backends. `MimicTaskCfg.noise.target` (`TargetNoiseCfg`) trains on perturbed copies of every clip: smooth joint and root-rotation drift below 2 Hz with the root moved to keep the lower foot in place (in double support both stance feet slide, see the `TargetNoiseCfg` docstring), every reference quantity computed from the perturbed trajectory. `training/supermimic` differentiates the cost, applies the motor noise in collection and imagination (`--env.motor-noise`, `--env.target-noise`, `--env.metabolic`) and evaluates without noise unless `--motor-noise` is given. Defaults, existing presets (fingerprints unchanged), observations, actions and registered envs are unchanged.

* **Wrist tendons on a proximal carpal row for `myofullbody_v2` (`fix_wrist_wraps`, default off; on with `fix_wrist_range`).** myo_sim lumps the radiocarpal and midcarpal joints into one, so FCR, FCU, ECRL and ECRB cross the wrist as one segment that comes into line with the flexion axis: FCR's moment arm falls from 18.5 mm at neutral to -11.2 mm at 75 deg of flexion, ECRL's reaches +3.0 mm at 73 deg of extension. A light body on each lunate turns with half the flexion (Wolfe et al. 2000; Kaufmann et al. 2006; MoBL-ARMS) and carries their via points, and a cylinder of 5.6 mm radius holds ECU off the dorsal carpus. From 73 deg of extension to 75 deg of flexion the five moment arms now stay within 2 SD of Garland et al. 2018 (10 cadaver wrists) or 3 mm of Brand & Hollister's and Loren et al.'s neutral values. Neutral path lengths, optimal fibre and tendon slack lengths and peak forces are kept. `fix_wrist_range` now also sets the flexion range to 75 deg flexion and 73 deg extension (the means of two goniometric norms, previously 45 deg each way).
* **Articulated thoracic spine for `myofullbody_v2` (`enable_thoracic_spine`, default off, needs `fix_lumbar_range`).** The `thoracic_spine` pass cuts myo_sim's rigid `torso` into twelve vertebral bodies (`thoracic12` ... `thoracic2`, and `torso` as T1 with the head and shoulder girdle) chained on `lumbar1`, with FE, LB and AR hinges at each level `T1_T2` ... `T12_L1` about its disc centre. One coordinate per axis (the `T7_T8` hinges); the other levels follow by joint equalities with in vivo segmental shares (FE: Morita 2014 and Madinei 2019; LB: Fujimori 2014; AR: Fujimori 2012). The total thoracic range is pooled in vivo data (flexion 20.8, extension 11.7, lateral bending 21.1 and axial rotation 27.6 deg to each side; Narimani 2018, Hajibozorgi 2016, Madinei 2019, Fujimori 2012/2014), and the stiffness on the total angle is the rib-cage-intact value of Liebsch 2017. The torso's mass, centre of mass and inertia are split by trunk-slice masses (Bruno 2015). Vertebra and rib meshes, sites and wrap geoms go to their vertebra or rib; the rib cage collision proxies stay on T1. Every site, geom and body keeps its world pose at `qpos0`, and tendon lengths and the lumbar moment arms are unchanged. Thorax-to-pelvis passive stiffness at +-1 N m falls into Watt 2022's pooled in vivo intervals on both reference bodies (elastic: FE 0.43, LB 0.28, AR 0.22 N m/deg; it was 0.81, 1.18 and 1.25). Standing balance does not yet hold with it: no muscle has a real extensor moment arm about T1-T6, so static optimisation saturates the erector slips and the standing L4-L5 load rises from 582 to 1999 N. `myosuite/tests/test_fullbody_v2_thoracic_spine.py` records this as strict expected failures. `hold_thorax_orientation` (`--trunk-fill`) shares the trunk angle between the lumbar and thoracic coordinates in the ratio of their measured ranges (`unmeasured_joints.trunk_rhythm`); bodies without the option fill as before. The default body, registered envs and existing clips are unchanged. The joints are part of the kinematic fingerprint, so clips must be refitted for a body with this option.
* **Implied clip kinetics and opt-in fills for unmeasured joints in the OpenSim-IK clip fitting.** `myosuite.biomechanics.clip_consistency` gives the ground wrench, centre of pressure and single-support joint moments that a clip's motion implies on a body (`clip_consistency` summarises late single support). `myosuite.biomechanics.unmeasured_joints` holds the thorax at its cycle-mean world orientation through the lumbar joints (`hold_thorax_orientation`, any of pitch, list, rotation) and swings shoulders and elbows at the pattern of Hejrati et al. 2016 (`hejrati2016_arm_swing`, `apply_arm_swing`). `scripts/mimic/retarget_opensim_ik.py` takes `--trunk-fill`, `--arm-swing` and `--standing-toes` (all off by default; with them off every existing Camargo clip refits bit-identically). The fills refuse joints the source measured and are recorded under `unmeasured_fills` in the clip metadata. `--standing-toes` holds both stance feet's toes at their standing pitch: without it the right foot's target is its toe pitch in the clip's last frame (a right heel strike), which bends the right toes about 19 deg more than the left in every stance of the installed and toe-corrected clips. `myosuite/tests/test_camargo_clip_kinetics.py` checks the AB06 1.25 m/s clip's implied late-stance knee and ankle moments against the walking populations. Installed clips, registered envs and presets are unchanged.
* **Toe dorsiflexion limit for `myofullbody_v2` (`fix_toe_range`, default off).** Widens the `mtp_angle_{r,l}` dorsiflexion limit from myo_sim's -30 deg to -72 deg, the mean passive first-MTP dorsiflexion of four studies (57-82 deg; World J Orthop 2025, 16:102506, Table 1). Walking uses 40 +- 5.5 deg (Williams et al. 2023) and up to 54 deg at MTP1 at push-off (Caravaggi et al. 2009), so the old limit was reached in every stance. The plantar limit (+30 deg) and everything else are unchanged. The joint range is part of the kinematic fingerprint, so clips must be refitted for a body with this option.
* **Plantar-fascia windlass pulley for `myofullbody_v2` (`fix_windlass_pulley`, default off).** The fascia tendon `lig_PF_{r,l}` now wraps a non-colliding, massless cylinder of the mean metatarsal-head radius (7.4 mm; Caravaggi et al. 2009) on the toe-joint axis. Its moment arm about the MTP stays 6.6-6.7 mm up to 75 deg dorsiflexion instead of falling from 8.7 to 2.4 mm, so the passive windlass moment keeps rising with toe dorsiflexion. With the toes straight the fascia length and moment arm are unchanged. Works with and without `enable_midfoot`.
* **Metatarsal-head contact for `myofullbody_v2` (`fix_forefoot_contacts`, default off).** myo_sim's sole capsules end 18 mm (lateral) to 26 mm (medial) behind the toe (MTP) axis, so once the heel rises over flat toes the metatarsal segment leaves the floor and the toes carry the whole forefoot load through the toe joint (at least the load times 10 mm of MTP moment). The option adds one massless capsule per foot on the segment that carries the metatarsal heads (`foot_mth_{r,l}`; the forefoot with `enable_midfoot`), concentric with the MTP axis, with the axis' height above the sole plane (18 mm) as radius and spanning the sole capsules' width; it takes their contact parameters. Its lower edge lies on the sole plane, so the standing pose, masses, joints and toe range are unchanged; with the heel raised 5-30 deg over flat toes it stays on the floor under the axis. The foot collision geoms are part of the kinematic fingerprint, so clips must be refitted (or re-stamped) for a body with this option.
* **Long toe flexors sized by cross-section for `myofullbody_v2` (`fix_toe_flexor_strength`, default off).** Sets the peak force of `fhl_{r,l}` and `fdl_{r,l}` to the same side's triceps-surae peak force times their measured cross-section ratio to the triceps (mean of MRI and cadaver values, Handsfield et al. 2014 Table S1: 0.083 and 0.044), as the last pass. On the calf body it raises them by x1.30 and x1.48 (517 and 275 N), the isometric toe-flexion moment by about 35 % (still below dynamometry: the model has no plantar intrinsic toe flexors), plantarflexion strength by under 1 % and inversion strength at neutral by 4.6 %.
* **Deep lateral hip rotators for `myofullbody_v2` (`enable_deep_hip_rotators`, default off).** Adds `obtint_{r,l}` (obturator internus lumped with both gemelli, which share its conjoint tendon; turns at the lesser sciatic notch) and `obtext_{r,l}` (obturator externus, wrapped below and behind the femoral head), attached at points of the model's own pelvis mesh and at Philippon et al. 2014's footprint offsets from the piriformis insertion. Peak force is Handsfield et al. 2014's volume over Parvaresh et al. 2019's fibre length times the specific tension the body's gluteals and piriformis imply; tendon slack puts the fibre at Parvaresh's sarcomere length in Ward et al. 2009's cadaver posture. Uncalibrated elastic body: obturator internus rotation moment arm -6.6 mm at 90 deg flexion (Delp et al. 1999: -7 +/- 4), volume shares 0.61 % and 0.76 % (Riem 2026 / Handsfield 2014: 0.55-0.62 % and 0.65-0.77 %), sitting external-rotation strength 29.5 -> 39.2 N m (Goncalves et al. 2021, scaled: 60.3 N m); no other actuator changes. Quadratus femoris is not added: its measured 6.37 cm fibres do not fit the model's 4.1 cm span. Changes the action and observation sizes when on.
* **Plantar intrinsic foot muscles for `myofullbody_v2` (`enable_foot_intrinsics`, default off).** Adds abductor hallucis, flexor digitorum brevis, abductor digiti minimi, quadratus plantae and flexor hallucis brevis to each foot (`abdhal`, `fdb`, `abddm`, `quadpl`, `fhb`; 10 native muscles, so the action size grows by 10). Cross-section, fibre length and pennation are MRI-based measurements in 26 young men (Kusagawa et al. 2023); peak force is the cross-section times the specific tension the body's own `fhl` and `fdl` imply against their MRI cross-section (54.5 N/cm^2 elastic, 44.3 N/cm^2 rigid); fibres are at optimal length in the neutral pose. Paths follow the anatomical attachments, wrap over the metatarsal heads at their measured radii, and with `enable_midfoot` the four muscles from the calcaneus span the arch (moment arms 23-36 mm). Adductor hallucis, the lumbricals, interossei and flexor digiti minimi brevis are left out (their actions need joints the model lacks, or their architecture was not read). On the calf body the isometric toe-flexion moment at MTP 0 deg rises from 1.3-2.4 to 7.3-8.4 N m (dynamometry: at least 6.3 +- 2.6 N m, Goldmann & Brueggemann 2012). Strength variants scale them with the leg region.
* **Gastrocnemius over the femoral condyles for `myofullbody_v2` (`fix_gastrocnemius_condyles`, default off).** Rajagopal 2016 puts both gastrocnemius origins inside the distal femur and myo_sim drops the wrap that routes them out, so near extension the medial head runs through the medial condyle and its knee flexion moment arm is 10.3 mm at 0 deg and 14.7 mm at 10 deg, below Buford et al. 1997, Spoor & van Leeuwen 1992 and Wretenberg et al. 1996 (18.5-42 mm). Each head now wraps a cylinder on its femur, coaxial with the knee axis, of the mean posterior-condyle radius of the femur mesh in its plane (15.4 mm medial, 14.5 mm lateral), in place of Rajagopal's shank cylinder (MuJoCo chains geom wraps only with parallel axes). The arms become 19.8/20.4 mm (medial) and 19.2/19.8 mm (lateral) at 0/10 deg; the Achilles arms change by at most 2.4 mm. The tendon slack lengths are re-solved so the fibre length at Arnold et al. 2010's slack posture (knee extended, ankle 20 deg plantarflexed) is unchanged (8.1 and 6.0 mm shorter); peak forces are unchanged. Knee flexion strength near extension rises by about 20 %; plantarflexion strength of the calf body changes by under 3 %. The unscaled reference that the elastic pass derives its parameters from is built without the option.
* **`fix_gastrocnemius_condyles` is idempotent and symmetric.** A second run leaves heads already on the condyle cylinders unchanged; the slack shift of each mirrored pair is computed on the right side and applied to both; the elastic-muscle and leg-architecture passes add the shift back when re-run on an edited spec (`knee_geometry.slack_offsets`). `wrapping.rewrite_tendon_paths` keeps each re-created tendon's `info`, where the scapula glide pass stores its rhythm slope (re-running that pass after the knee pass raised `IndexError`).
* **Trunk muscle paths at their imaged distance from the lumbar spine for `myofullbody_v2` (`fix_trunk_muscle_paths`, default off).** The `trunk_muscles` pass bowstrings the rectus abdominis with one via site per lumbar level 10.28 cm in front of the joint (McGill 1988; Kumar 1988) and mirrors its attachments to their own side (myo_sim attaches `rect_abd_r` left of the midline). It moves the erector spinae and multifidus fascicles (`IL_*`, `LTp*`, `MF_*`) back so that the peak-force-weighted flexion arm of the group at each lumbar level is Jorgensen 2003's MRI value for men (L4-L5 5.98 against 5.90 +/- 0.44 cm, before 4.45). At L4-L5 the rectus arm goes from 5.73 to 9.88 cm. Tendon lengths are solved so that fibres sit at the measured cadaver sarcomere length in the neutral spine, and the oblique fibre lengths are Brown 2011's. Peak forces are unchanged. Sites, paths and parameters are in `data/trunk_muscle_paths.json` (`scripts/fullbody_v2/trunk_muscle_paths.py`).
* **Thoracic erector paths at their imaged distance behind the thoracic discs for `myofullbody_v2` (`fix_thoracic_erector_paths`, default off, needs `enable_thoracic_spine`).** With the articulated thoracic spine, Christophy's iliocostalis and longissimus paths (`IL_*`, `LTp*`) run as chords across the kyphosis, with extension arms of 2.4-2.6 cm about T7/T8-T10/T11. The `thoracic_erectors` pass moves their interior thoracic path sites and adds via sites on the vertebrae they cross, so that the peak-force-weighted arm of the group equals the measured erector distance behind the vertebral bodies at T4/T5-T11/T12 (Anderson 2012, QCT of 100 adults, at the male mean for T6-T12; Pai 2021 and McGill 1993, MRI, at T4-T5): 4.69, 4.89, 5.09 and 5.23 cm at T7/T8-T10/T11. The chest wrap of the upper longissimus slips is dropped where a via replaces it. Each fascicle's fibre length at neutral is kept (the tendon takes the change of path length); peak forces and actuators are unchanged; the left sites mirror the right ones. T1/T2-T3/T4 keep their source paths: no measurement covers T1-T3. Standing L4-L5 compression falls from 1999 to 1225 N (elastic) and from 1898 to 854 N (default) against 445-1000 N; the rest is the upper thoracic extension moment, which the long erectors carry and the obliques cancel at the lumbar spine (with ideal local extensors at T1/T2-T3/T4 it is 580 and 659 N). `myosuite/tests/test_fullbody_v2_thoracic_erectors.py` records the open standing and flexed/standing checks as strict expected failures. Sites and paths are in `data/thoracic_erector_paths.json` (`scripts/fullbody_v2/thoracic_erector_paths.py`).
* **Per-stride ankle A2 in `scripts/score_joint_kinetics.py`.** Next to the A2 peak of the mean power curve, the scorer reports the mean and SD of each stride's own A2 peak for the model (`ankle_A2_per_stride_w_kg`, `..._sd_w_kg`, also at the clip phase) and for each reference (`ankle_A2`). The mean-curve value is lower when strides differ in timing.
* **de Leva leg inertia for `myofullbody_v2` (`enable_leg_inertia`, default off).** The `leg_inertia` pass gives each thigh and shank de Leva's (1996, males) mass fraction, centre of mass and radii of gyration at the body's own joint-centre lengths, rescales each foot to 1.37 % of body mass and takes the difference from the trunk, so the total mass is unchanged. The default legs follow no published anthropometry (thigh 10.0 % of body mass at 0.484 of its length against 14.16 % at 0.4095; shank radius of gyration 0.356 of its length against 0.251; trunk 51.9 % against 43.5 %). Joints, geometry and muscles are untouched, so clips stay valid; the default body and its name are unchanged. With the option the AB06 1.25 m/s clip's terminal-swing demand drops slightly (inverse dynamics, 87-100 % of the cycle: hip -0.268 to -0.210 N m/kg, knee 0.202 to 0.168); `myosuite/tests/test_fullbody_v2_leg_inertia.py` holds the default's deviations as strict expected failures.
* **Subject-scaled `myofullbody_v2` bodies (`myosuite.core.fullbody_v2.subject_bodies`).** `subject_body(SubjectData(...))` gives one isotropic factor per segment, the subject's total mass and a peak-force factor (subject mass / 84.3 kg; `strength=False` turns it off) from the first available of a scaled OpenSim model (joint-centre lengths read from the file, OpenSim 3 or 4; `myosuite.core.segment_lengths`), given segment lengths, or height and mass; thigh and shank share the hip-to-ankle ratio, and a measured length more than 15 % from the subject's size ratio is rejected (listed in the record) in favour of the size ratio; muscles whose operating range fails `check_scaled_model` get a refitted `lengthrange`. New default-off `FullbodyV2SpecConfig` fields `total_mass`, `length_refit` and `strength_scale`; every existing body builds bit-identically and keeps its name. A JSON record (`write_record` / `load_record`) applies to any base body of the same geometry (`SubjectBody.config`), reference-person strength variants included. Readers `subject_data` for Camargo 2021, Scherpereel 2023 and Gait120, new `myosuite.integrations.dimitrov2023`; `scripts/fullbody_v2/make_subject_body.py`; `--subject RECORD` in `scripts/mimic/retarget_opensim_ik.py` and `retarget_amass.py`; `--env.subject` in `training/supermimic` (`SUBJECT=` in `supermimic_train_eval.sh`). Scaled tracking bodies now start at the root height `scale_spec` sets (lowest point at its unscaled height) instead of the unscaled 1.0 m; unscaled bodies are unchanged.
* **Task preset `fullbody_v2_contact` of the motion-tracking task, and a contact-timing measure.** `fullbody_v2` plus a reward component `contact` (`myosuite.terms.mimic_track.REWARDS`, weight 0.3, kernel 2): each foot loaded (`tanh(F / 50 N)` of its heel and toe touch forces) when the clip's gait events put it in stance, unloaded in swing. The events are the clip's measured heel strikes and toe-offs (`gait_events_s` of the refit metadata: the belt force for the Camargo clips); the reference frames carry them as the new `TrackRef.foot_contact` (-1 for a clip without events, which then scores the component 1). `training/supermimic` (`--env.preset fullbody_v2_contact`) scores it on the world model's touch forces and records the preset in checkpoints. `myosuite.biomechanics.contact_timing` measures the leading foot's heel strike and force onset, the trailing toe-off and terminal double support per trailing-foot cycle from vertical ground forces, and `camargo2021.belt_contact_timing` gives the subject's from the belts. Observations, actions, the other presets and registered envs are unchanged; the motion cache schema moves to 3, so cached motion libraries are rebuilt once.
* **Task preset `fullbody_v2_activation` of the motion-tracking task.** `fullbody_v2` with the wasted-torque weight at 0: the activation penalty only, to test whether the co-contraction penalty silences antagonists. Observations, actions and the failure rule are `fullbody_v2`'s; `training/supermimic` (`--env.preset fullbody_v2_activation`) records it in checkpoints and the biomechanics evaluation loads it. Registered envs and the existing presets are unchanged.
* **`training/supermimic` trains under the `fullbody_v2` preset (`--env.preset fullbody_v2`).** The trainer's differentiable reward now includes the preset's effort penalties, the mean squared activation and the wasted muscle torque per body mass, with the env cfg's weights, on every body (an elastic body's forces from its fiber state; `supermimic/effort.py`, `MuscleGeometry.length_velocities`). Before, the runner refused that preset (its effort terms had no analytic implementation). The `supermimic` preset is unchanged.
* **`training/supermimic` on MuJoCo-Warp 4.1 and the `myofullbody_v2` bodies.** `--env.body` selects `myofullbody`, `myofullbody_v2_native`, `myofullbody_v2`, `myofullbody_v2_calibrated` or `myofullbody_v2_elastic` (the compliant muscles' fiber lengths join the method's state, advanced in imagination by the simulator's fiber dynamics in torch), recorded in the checkpoint's task contract; the muscle geometry follows MuJoCo 4.1's side-site wrap rule, the graphed collector reads post-step contacts after `forward` like the env and logs MuJoCo-Warp's overflow flags; `scripts/eval_fullbody_v2_biomech.py --policy-loader supermimic.deploy:biomech_policy` scores a checkpoint, and `scripts/slurm/fullbody_v2/supermimic_train_eval.sh` trains and evaluates one (body, seed).
* **Wide strength variants and two `training/supermimic` bodies on them.** `ref_male_wide_rigid` and `ref_male_wide_elastic` refit the leg of `ref_male_rigid` / `ref_male_elastic` to 176 joint-moment studies (isometric, isokinetic and passive; `scripts/fullbody_v2/strength_wide_fit.py`): group strength multipliers, tendon slack shifts, shortening-speed factors and, for elastic muscles, passive-curve shifts, applied by the new default-off `FullbodyV2SpecConfig` fields `tendon_slack_shifts`, `max_velocity_factors` and `passive_strain_shifts` (`myosuite.core.muscle_strength.adjust_muscle_mechanics_spec`). The bodies `myofullbody_v2_wide` and `myofullbody_v2_wide_elastic` train on them. The new config fields enter the body-config hash, so every body built with non-default options (including `myofullbody_v2_calibrated` and `myofullbody_v2_elastic`) gets a new `myofullbody_v2@<hash>` name and checkpoints recorded under the old names no longer load.
* **Calf strength variant `ref_male_calf_elastic` and the `training/supermimic` body `myofullbody_v2_calf_elastic`.** `ref_male_wide_elastic` with only the soleus and gastrocnemius peak forces refitted (`scripts/fullbody_v2/calf_strength_fit.py`; x1.34 and x1.27, new per-muscle `muscle_multipliers` record entry) so the median model / measured plantarflexion peak of 27 young-male isometric curves is 1 with the knee extended (11 curves) and flexed at 60 deg or more (12). Flexed / extended ratios within Kawakami 1998, Miyamoto 2003 and Maganaris 2003 match within 0.06; the body reaches the measured AB06 push-off power (5.12 vs 3.93 W/kg) and peak moment under an EMG-shaped drive; its medial gastrocnemius fascicles in walking (35-55 mm) lie within Hamard 2021's subjects. There is no rigid calf variant: with a rigid tendon no strength and slack choice meets both knee angles while keeping the fibres above 0.5 optimal lengths. A strict expected failure records that the calibrated and wide bodies' triceps fibres go below that floor. Existing variants and bodies are unchanged.
* **Two more `training/supermimic` comparison bodies.** `myofullbody_v2_calibrated_elastic` is v2 with elastic leg muscles and the `ref_male_elastic` strength variant; `myofullbody_v2_native_calibrated` is the unmodified body (every pass off) with the new `ref_male_native_rigid` variant, fitted with the same targets and settings to the unmodified muscle parameters, as the control that separates strength calibration from v2's other changes. A strength variant records the muscle parameters it was fitted on (`base_config["passes"]`: `"v2"` or `"native"`); `strength_variant` builds that base by default and rejects a body with the other `enable_muscle_params`. `scripts/fullbody_v2/make_strength_variants.py --base native --merge` fits the unmodified body and adds the variants to the existing file, and `--validate` now validates the variants of `--out`.
* **`myoFullBodyDirectionalV2-v0`: directional walking on `myofullbody_v2` (CPU and mjlab), no reference clip.** Walk at a commanded planar velocity (world heading uniform in `[-pi, pi]`, speed in `[0.8, 1.4]` m/s, drawn at reset and optionally every `command.resample_s`), starting in the standing default pose facing the command. Runs on the bodies of `myoMimicFullbodyV2-v0` (`model="myofullbody_v2"` / `"myofullbody_v2_native"`, or `task_kwargs={"body": cfg}`) with its body-state observations (1079) plus the command (2), its effort and co-contraction penalties, physics options, Warp buffers and elastic-muscle handling. Reward per `ref_dt = 10 ms`: `0.1 * exp(-|v_cmd - v_root|^2) + 0.02 * upright` minus the penalties; a fall (root below 0.6 of its standing height or tilted past 60 deg) terminates; episodes last 10 s. The legacy `myoFullBodyDirectional-v0` is unchanged.
* **`myoMimicFullbodyV2-v0`: motion tracking on `myofullbody_v2` (CPU and mjlab).** The `myoMimic-v0` task on a body built by `myosuite.core.fullbody_v2` from a `FullbodyV2SpecConfig` (`task_kwargs={"body": cfg}`); `model="myofullbody_v2_native"` is the same body with every pass off, the matched baseline. Control step 10 ms (decimation 5 of the 2 ms `discrete` step); the twin takes `njmax`/`nconmax` from the body config and its solver options from the compiled body, and installs elastic muscles when the config has them. Preset `fullbody_v2` adds muscle-effort (mean squared activation) and co-contraction (wasted torque, `myosuite.terms.cocontraction`) penalties, identical for every body (`EffortCfg`; off in `myoMimic-v0`, whose observations, rewards and config fingerprint are unchanged). Clips of the family record model `myofullbody_v2`; the kinematic fingerprint decides which body they fit, so `v2 core` and native need their own fits.
* **Selectable muscle action transform (`action_transform`) with an opt-in `buchanan_excitation` (`myosuite.terms.base_action`):** `make_env(env_id, action_transform="buchanan")` takes a name (`"sigmoid"`, `"linear"`, `"buchanan"`) or a callable `fn(action, xp) -> excitation`, for example `functools.partial(buchanan_excitation, shape_A=-1.5)`. The Buchanan transform maps muscle actions in `[0, 1]` to excitations with the exponential twitch saturation `u(e) = (exp(A * e) - 1) / (exp(A) - 1)` (`A = -2.0` by default; Buchanan et al. 2004; Lloyd & Besier 2003): an action of `0` is exact rest and `1` exact full excitation. Every transform other than the sigmoid makes the muscle part of `action_space` `[0, 1]`; `resolve_action_transform` rejects an unknown name or a callable with non-finite or out-of-range output when the env is built. The mjlab twins of CPU envs read the kwarg from the CPU registration or from `make_env(..., backend="mjlab", action_transform=...)` (`MyoActionCfg(action_transform=...)`); the table tennis task takes `TableTennisCfg(action_transform=...)` and the mimic tasks `action_mode=<transform>`. The switch needs `normalize_act=True` and raises on envs without a selectable transform. Defaults are unchanged (sigmoid on `[-1, 1]`, linear `[0, 1]` for the walk envs), so existing checkpoints and baselines are unaffected; checkpoints trained with a non-default transform record `action_mapping` (`{"transform": "buchanan", "shape_A": -2.0}`) in their contract when it is written from the env (`write_manifest(env=...)`) and are checked with `check_contract(..., env_kwargs=...)`. `muscle_saturation_bounds` takes `action_transform=` next to `sigmoid=`. Also adds `inverse_buchanan_excitation`.
* **Subject-specific muscle strength facade (`myosuite.core.muscle_strength`):** delegates native active/passive muscle force scaling (`scale_muscle_strength`, `scale_muscle_strength_spec`) and isometric maximal voluntary torque probing & bounded strength calibration (`MaxTorqueMeasurement`, `StrengthCalibration`, `strength_factor_from_body_mass`, `max_torque_terms`, `calibrate_muscle_strength`) lazily to `myo_sim.physics.muscle_strength` (`MyoHub/myo_sim#186`, `MyoHub/myo_sim#195`), while keeping legacy gain-only sarcopenia (`apply_sarcopenia_to_model`) available without `myo_sim.physics.muscle_strength` ([#649]).
* **Inverse kinematics and marker retargeting:** `myosuite.physics.inverse_kinematics.solve_ik(model, targets)` (implemented in `myosuite.biomechanics.inverse_kinematics`) returns the `qpos` that places one or more sites at target positions and/or `wxyz` orientations on any `MjModel`. It iterates the differential IK of [mink](https://github.com/kevinzakka/mink), now a core dependency: each step is a quadratic program on MuJoCo's analytic Jacobians, applied with `mj_integratePos` (ball and free joints included). Hinge and slide joints stay within `jnt_range` and equality-coupled joints stay tied; a joint that follows another through a joint equality is set by its coupling, not its range, since MyoLeg's knee couplings leave their followers' ranges. `joints=` restricts which joints move, and unreachable targets raise `IKError` (`strict=False` returns the closest pose). It replaces `qpos_from_site_pose`, which still works but emits a `DeprecationWarning`. `myosuite.core.retargeting.retarget(model, markers)` fits a `.trc` or `.c3d` file (`.c3d` needs the new `capture` extra, `ezc3d`) or marker arrays frame by frame and returns a `MotionClip`; its new `metadata` field holds the per-frame marker error and sole height. Markers named like sites need no map, NaN samples are skipped, and a free-root clip is shifted so its sole touches the ground. Tutorial 3.2 uses `solve_ik` and shows mink's realtime IK, using mink's `daqp` QP backend alongside the MyoChallenge 2025 IK demos. New tutorial 3.7 retargets a two-link arm.
* Configurable preprocessing workers and an opt-in validated NumPy disk cache for
  `myoMimic-v0` reference motions (`motion.workers`, `motion.cache_dir`), shared by
  CPU and mjlab. Cache keys track source contents, compiled models and preprocessing
  versions; execution settings leave task fingerprints unchanged ([#672]).
* **Computed muscle control** (`myosuite.biomechanics.computed_muscle_control`): `computed_muscle_control(model, qpos, qvel, qacc, dt)` (or `ComputedMuscleControl.reset` and `.step` per control step) finds the excitations that make a forward simulation track a motion (Thelen, Anderson & Delp 2003) with `StaticOptimizer` and its per-frame `min_activation`. Every step bounds each actuator by the activations its dynamics can reach, takes velocity-dependent forces (force-velocity, joint damping) at the velocity that delivers the desired acceleration over MuJoCo's Euler steps, inverts MuJoCo's own activation dynamics exactly (any `dyntype`, `tausmooth` included) and applies the reserves and residuals, as OpenSim does. For standing and walking the simulation has no contacts and the estimated ground reactions (`contact_forces=True`) are applied, as OpenSim applies measured ones. A 37-degree motion that the 2-dof elbow's muscles produced in simulation is tracked within 0.03 deg at 500 Hz control and 0.25 deg at 100 Hz; myoArm reaches at 100 Hz within 2.4 deg (RMS 0.19 deg); MyoLeg stands on its estimated ground reactions within 0.1 mm; retargeted KIT walks on MyoFullBody (354 muscles, 100 Hz, about 25 ms per step) within 1.5 mm at the root and 0.27 deg RMS at the joints (6-8 deg max), with the residuals that static optimization of the same clips already needs ([#644]).
* Measured body/site wrenches and held-mass gravity loads mapped to generalized forces.
* Calibrated metric camera reconstruction with depth lifting, triangulation and rejection diagnostics.
* Native InstantHMR (`MHR70` 70-keypoint, metric camera-space) biomechanical pipeline
  (`myosuite.biomechanics.retarget_instanthmr`, `myosuite.viz.muscle_meshes`) for
  `myofullbody` and `myolegs`: subject anthropometric scaling
  (`estimate_instanthmr_scales`, `scale_model_from_instanthmr`), metric/nominal
  `LandmarkIK` (`InstantHMRSource`, `solve_instanthmr_ik`), 3D deformed muscle mesh and
  activation reconstruction (`reconstruct_muscle_meshes`, `reconstruct_from_instanthmr`,
  glTF 2.0 `.glb` export), `scripts/mimic/retarget_instanthmr.py`, and standalone
  monocular video extractor `tools/instanthmr` ([#749]).
* **Subject body scaling (`make_env(scales=...)` and `scale_model` facade over `myo_sim`):** `myosuite.core.body_scaling.scale_spec` and `scale_model(spec, scales, *, total_mass=None)` delegate OpenSim Scale Tool geometry, muscle-length, and mass scaling to `myo_sim.scaling` (`MyoHub/myo_sim#149`), accepting body factors, OpenSim ScaleSet / `.osim` files, or per-body point correspondences. `make_env("myoLegWalk-v0", scales=..., total_mass=...)` (or `EnvConfig.task_kwargs`) builds the identical subject model on the CPU and on mjlab; other tasks raise `NotImplementedError`, and nominal envs without `scales` do not import `myo_sim.scaling`. `write_manifest` and `check_contract` record `scales`, `total_mass`, deployment model provenance, and a path-free model digest (`strict=True` rejects checkpoints for another body). Skin influences (`myosuite.viz.skin`, `skin_glb`) support segment-local anisotropic scaling, and SMPL retargeting with `gmr_plus` is documented ([#166], [#525]).
* **Co-contraction cost for the MuscleMimic full-body tasks.** `myosuite.terms.cocontraction` scores the joint torque that antagonist muscles cancel, `sum_m |tau_mj| - |sum_m tau_mj|` summed over a joint set (default: hip flexion, hip adduction, knee and ankle of both legs) and divided by body mass, with the effective moment arms of MuJoCo's `actuator_moment` on CPU and mujoco-warp, including tibia/patella and other coupled-joint motion through the shared joint projection. It is opt-in and off by default: `make_env(EnvConfig("myoMimicFullbody-v0", task_kwargs={"wasted_torque": WastedTorqueCfg(weight=0.005)}))` subtracts `weight` per N·m/kg each step and logs `wasted_torque` in `info` (also `myoFullBodyDirectional-v0`). The mjlab full-body Mimic tasks log it as the `wasted_torque` metric and carry a `wasted_torque` reward term of weight 0 (`--env.rewards.wasted-torque.weight=-0.5` is weight 0.005 at `ctrl_dt` 0.01; or `wasted_torque=` in `register_mimic_mjlab_tasks*`). Directional SAR instead treats `WastedTorqueCfg.weight` as reward per second per N m/kg and subtracts `weight * wasted_torque * ctrl_dt`, like its other reward rates. mjlab rejects a positive or nonfinite `wasted_torque` reward weight; the cost magnitude must be finite and nonnegative. Observations, actions, rewards and dynamics of the registered envs are unchanged. Proposed in the analysis of #573 ([#607]).

* **Tutorial 1.3 runs a trained policy in the browser with [mjswan](https://github.com/ttktjmt/mjswan):** it exports the `myoLegDirectionalForward-v0` baseline to ONNX from a pinned Hugging Face revision, checks ONNX/PyTorch action parity on CPU rollouts, maps the plain muscle-excitation action term to mjswan, builds a static MuJoCo WASM + ONNX Runtime Web site and records a deployment manifest with file hashes ([#736]).

### Fixed

* **The van der Zee fits report an honest uncertainty of the pelvic tilt.** `tilt_uncertainty_deg` of `scripts/mimic/retarget_vdz_markers.py` covered only the spread over trials and the depth of the ASIS markers (3.9 deg for p4), not the skin that slides on the thigh in every trial alike. It now adds the difference to a second estimate, the knee's circular path about the hip, less that path's known mean error (13.7 deg), and what remains of its error (7.5 deg). Both numbers come from 24 adults of Schreiber & Moissenet 2019, whose four pelvic markers give the tilt directly; in 23 others the reference lay within two such uncertainties for the knee's path in all. The thigh cluster's own error, measured on 12 people of Scherpereel et al. 2023: bias -12.6 deg (pelvis too posterior), RMS 13.6 deg. This bias did not carry over between that data set and van der Zee's, so it is not subtracted. The fits themselves do not change. Hip-centre records (`p<N>_hip_centres.json`) written before this have no `knee_path` and must be made again.
* **The lowest transversospinalis fascicles of `myofullbody_v2` run through their L1 and L2 sites (since 2026-12-25; changes the default body).** `enable_thoracic_extensors` wrote the path sites of L1 and L2 with the torso's coordinates into `lumbar1` and `lumbar2`, whose origins lie elsewhere, so they sat 8.9 and 6.1 cm from the measured centroid and `TS_T10_L1` and `TS_T11_L2` flexed the T12/L1 disc. Each site is now placed in the frame of its own body. Measured on the default: the group's extension arm at T12/L1 goes from -4.73 to 4.99 cm, that of `TS_T11_L2` at L1/L2 from 2.57 to 5.20 cm; the optimal fibre lengths of the two fascicles from 11.9 and 13.8 to 8.4 and 7.8 cm; standing L4-L5 compression from 880 to 829 N (in vivo 445-1000 N); upright trunk extension strength from 254.3 to 255.4 N m. The other trunk strengths, neutral stiffness, other fascicles, peak forces and the kinematic fingerprint are unchanged, so clips stay valid.
* **A swing foot's one-step ground hit is no longer a heel strike.** `rollout_record.gait_events` required 0.1 s of the opposite state only before a threshold crossing, so a 0.02 s swing-foot hit (0.2-0.6 BW, about 0.12 s after toe off, in the subject-scaled walking rollouts) became a heel strike and cut the gait cycles short (0.78 s instead of 1.08 s), which moved the cycle-mean moments, ground forces, stride time and stance fraction of `score_joint_kinetics.py`. Stance and swing runs shorter than `min_phase_s` are now merged (`trajectory_contacts.clean_runs`, as the belt events of the reference trials) and an event needs `min_phase_s` on both sides; no event is reported within `min_phase_s` of either end of the record. `eval_fullbody_v2_biomech.py` uses the same function instead of its own copy. The van der Zee and Scherpereel readers call it too: on the reference data it drops only events at the very end of a record (one van der Zee trial, two Scherpereel feet).
* **The van der Zee clips' swing toes follow a measured hallux curve.** The dataset has no toe marker, and `retarget_vdz_markers.py` held the MTP at the least dorsiflexion that keeps the toes out of the belt, so the swing toes rested on the belt (whole-foot clearance 0.0 mm over 30-75 % of swing on p4 and p7 T21). `swing_toe_angles` now sets the MTP from toe-off to heel strike, and over the loading response, to the mean hallux-to-forefoot angle of 50 barefoot young women walking overground at 1.24 m/s (Lee et al. 2017, J Foot Ankle Res 10:29, Fig. 3a, read to about 1.5 deg), less its flat-foot mean; each swing starts at the clip's own toe-off angle and reaches the curve where the curve ends its fall from the toe-off peak (80 % of the cycle). The contact rule (`rest_toes`) is unchanged and still applies on top. On the subject-body T21 fits the floor-free toe-tip clearance (`test_vdz_minimum_toe_clearance`) goes from -4.8/-3.2, 5.1/8.7, 6.4/-2.5 and -4.5/-3.0 mm to 2.8/20.1, 4.9/8.5, 5.2/6.9 and 17.5/13.4 mm (p3, p4, p7, p8; left/right); p3 and p4 stay strict expected failures. `on_default_body` uses the same curve; on the default-body T21 clips the early single-support braking force moves from -0.090 to -0.103 BW (p7 left, now inside the belt range), from -0.111 to -0.090 BW (p7 right) and from -0.130/-0.146 to -0.139/-0.157 BW (p4 right/left). The stance slip of the lowest foot point rises by up to 0.013 m/s on the refitted subject-body clips. Camargo and Koelewijn fitters are unchanged. Installed clips change only when refitted.
* **van der Zee 2022 Visual3D moments are used only where they carry the belt force.** `vanderzee2022.carries_ground_reaction` rejects a stance (or cycle) of the authors' export with no single support (a foot on both belts), with the belt's centre of pressure behind the malleoli on average (swapped ankle-marker labels, which Visual3D's model shares: p7 T32 from 28 s on), or whose exported ankle moment does not follow the quasi-static moment of the belt force (slope under 0.5: stances Visual3D computed without the force, moment about 0). `export_cycles` also drops cycles more than 20 % off the trial's median stride time (split or merged by a step onto the other belt). Before, up to half of a trial's export cycles had no push-off moment (p7 T32: 28 of 53; p4 T20: 8 of 50); now none of the 40 preferred-walking trials of p3, p4, p7 and p8 keeps one, with 25-62 cycles kept per trial (`test_vdz_own_trial_scoring.py`). `plate_stance` sets Visual3D's ankle moment to NaN over the rejected stances, so the mid-stance plate check and `midstance_spread` skip them: the between-subject SD of the mid-stance ankle moment at 1.25 m/s is now 0.077 N m/kg (was 0.067), so the plate-check ankle bound is 0.155 N m/kg (was 0.134); the centre-of-pressure bound is unchanged (23.4 mm).
* **The clip fitters set the unmeasured toe (MTP) angle from the toes' contact with the floor.** The Camargo (`scripts/mimic/retarget_opensim_ik.py`), van der Zee (`retarget_vdz_markers.py`) and Koelewijn (`retarget_koelewijn_markers.py`) sources carry no toe angle, and the fitters held the toes at a pitch target through stance: the standing pitch for the left foot, and for the right foot its toes' pitch in the clip's last frame (a heel strike, 16-19 deg toes-up), so the right MTP was dorsiflexed 14-26 deg already in midstance; in late stance the rule kept that pitch while the toe hinge rose by 24 mm, and the toes ended 8-18 mm above the floor at the 72 deg limit. The van der Zee rule then capped the angle at the walking population's peak. `myosuite.core.trajectory_contacts.rest_toes` keeps the source's angle wherever the toes are out of the floor and otherwise dorsiflexes the hinge by the least angle that brings their lowest point onto the floor, never past flat; `fit_root_and_toes` alternates it with the root fit. `_flat_toes`, `push_off_toes`, `clear_swing_toes`, `PUSH_OFF_TOE_DORSIFLEXION_DEG` and `--standing-toes` are removed; the clip metadata reports the toes under `residuals.toes`. On the six Camargo treadmill evaluation trials the stance peak falls from 63-72 deg to 39-50 deg (barefoot walking 40.2 +- 5.5 deg, Williams et al. 2023). The push-off slip of the lowest foot point stays at 0.12-0.27 m/s against the 3.1 % belt-speed variation of an instrumented treadmill (Tielke et al. 2019) and is recorded as a strict expected failure. Installed clips change only when refitted.
* **Motor noise on the mjlab twin now reaches elastic-tendon muscles.** `MyoAction` drew the noise for MuJoCo-dynamics muscles only, so an elastic body's user-dynamics leg muscles were noise-free on mjlab while the CPU env noised them.
* AMASS SMPL+H clips (`scripts/mimic/retarget_amass.py`, `myosuite.biomechanics.retarget_smplh`) record their gait events. The ground step detects each foot's stance from the SMPL+H heel and toe vertices to plant the feet, but wrote no `gait_events_s`, so `TrackRef.foot_contact` was -1 throughout every KIT clip and the `contact` reward was a constant there. `SMPLHSource.finish` now records the stance's heel strikes (first stance frame) and toe-offs (first swing frame) in clip time, with `gait_event_source` (`myosuite.core.trajectory_contacts.stance_events`). The fitted `qpos` is unchanged; clips fitted before must be refitted (or their outputs removed, as the cache check skips them) to gain their events.
* `scripts/mimic/retarget_opensim_ik.py` records the gait events of Camargo level-ground clips. Overground the walkway's treadmill belts carry the feet in parts of the trial, so `gait_events` took the events from the belt force although the clip's walking segment is off the belts, and the clip's `gait_events_s` lists were empty (its stance, and so `TrackRef.foot_contact`, was -1 throughout). `gait_events(trial, time)` now takes the source the clip's stance comes from (`trial_stance`): the belts when they carry the feet within the clip, else the `gcLeft`/`gcRight` columns. Treadmill clips refit bit-identically; the installed level-ground clips must be refitted to gain their events.
* The directional SAR config (`_make_directional_sar_env_cfg`) no longer compiles the body at config time when no compiled model is passed: the forward-velocity reward reads the pelvis axis from the env's model on first use (fixes `test_directional_sar_penalty_is_a_reward_rate`). Registered tasks pass the model and are unchanged.
* Models with elastic muscles: the directional full-body CPU observation, the clip env's observation and the directional SAR activation penalty read the activations only, not the fiber lengths in `data.act`. Native-muscle models are unchanged.
* `myoMimic-v0` clips from `$MYOSUITE_MIMIC_DATASET` fall back like the local cache: without a
  `<model>/<myo_sim version>` folder, the dataset's first `<model>/*` folder whose clips carry the installed body's
  kinematic fingerprint is downloaded (`download_retargeted_clips(..., fingerprint, probe)`), so a myo_sim release
  that leaves the body's kinematics alone keeps the dataset's clips ([#923]).
* `load_rslrl_policy` decides the action head from the checkpoint: with a learned std the actor must output one value
  per action, without one one or two. A policy with twice the env's action count was taken for a mean-and-std head
  and silently cut to its first half; other mismatches failed at the first step. It now raises at load.
* `scripts/eval_mjlab_policy.py --stochastic` on the CPU backend draws the action noise from a generator seeded with
  `--seed` (`RslRlPolicy.seed`), so the run is reproducible; torch's global RNG is left alone.

### Changed

* **Energy scoring uses measured muscle masses (`metabolics.SCORING_ENERGY`).** `mujoco_muscle_inputs`, `metabolic_speed`, `standing_energetics` and the scripts built on them take MRI volumes (legs, arms) and measured cross-sections times fibre length (trunk) instead of peak force over 25 N/cm2, for every body and whatever a policy was trained with. Muscle is 29 % of body mass on `myofullbody_v2` (was 51 %) and 32 % on `myofullbody_v2_native` (was 83 %); MRI of 268 men gives 38.4 +- 5.1 % (Janssen et al. 2000). A muscle without a measurement raises an error, and the leg volumes need the reference data: without them `scripts/eval_fullbody_v2_biomech.py` lists the metabolics as not computable. Energy figures from earlier versions are not comparable. The training cost (`EffortCfg.metabolic_model`) is unchanged. Known error: psoas is counted twice (`test_scoring_muscle_mass.py`).
* **The default `myofullbody_v2` body has the midfoot joint, the heel pad, the measured hip-extensor stretch curve and the measured trunk centres of mass (since 2026-12-22).** `FullbodyV2SpecConfig()` now also turns on `enable_midfoot`, `enable_heel_pad`, `fix_hip_extensor_passive` and `fix_trunk_com`; `FullbodyV2SpecConfig.rigid()` and the native body are unchanged. Measured on the default, before and after: straight leg raise 1.49 and 0.49 N m/deg (0.47 +- 0.15 measured) and 104 and 34 N m at 79 deg (43.6 +- 23.6); arch opening under one body weight 0 and 2.9 deg with the toes plantarflexed (2.85 +- 0.75); heel compression at standing load 1.8 and 7.9 mm (7.8); L4-L5 load in standing 888 and 880 N (445-1000); trunk slices whose centre of mass lies outside imaging 10 and 0. Every strength and moment-arm check that passed still passes. The passive hip extension moment at hip 60, knee 15 deg stays too large (20 against 9 N m, strict xfail). The kinematic fingerprint goes from `e451555c5ceb1ea9` to `a65195c2b04a06ec`, and the observation of `myoMimicFullbodyV2-v0` from 1504 to 1510 and of `myoFullBodyDirectionalV2-v0` from 1229 to 1235 values (forefoot touch, midfoot angles and velocities), so clips must be refitted and policies retrained. A subject record's `base` lists the fields that differ from the default of the code that reads it: derive the records again. Marker fits on this body need work: some van der Zee and Koelewijn trials put the swing toes closer to the belt, or bend them further, than measured (strict xfails).
* **`myoMimicFullbodyV2-v0` charges joint-limit torque by default (since 2026-12-22).** Its registered preset is `fullbody_v2_activation_limit` (squared activation and the torque that joint limits carry) instead of `fullbody_v2`, so the wasted-torque penalty is no longer part of the default. The presets themselves, `myoMimic-v0` and `myoFullBodyDirectionalV2-v0` are unchanged. `training/supermimic` uses the task's own preset when `--env.preset` is not given (`supermimic` for `myofullbody`, as before).
* **`training/supermimic` drops the bodies `myofullbody_v2_midfoot` and `myofullbody_v2_midfoot_heel_pad`.** The midfoot joint and the heel pad are part of `myofullbody_v2`; the old names are not translated.
* **Rollouts recorded before an option became a default are refused.** `score_joint_kinetics.py` and `score_fascicles.py` rebuild a body from the rollout's `body_json`, and would have given it the options its record does not name (`rollout_record.check_body_fields`). Score such a rollout with the code it was recorded with.
* **The default `myofullbody_v2` body has the trunk mass, spine, transversospinalis, toe-axis and shoulder-fibre fixes.** `FullbodyV2SpecConfig()` now also turns on `fix_trunk_mass`, `fix_spine_passive`, `enable_thoracic_extensors`, `fix_toe_axis` and `fix_shoulder_fibre_lengths`; `FullbodyV2SpecConfig.rigid()` turns them off. Measured on the default: pelvis and sacrum 11.0 % of body mass (18.6 % before; 10.7-11.2 % in Pearsall 1996 and de Leva 1996), centre of mass at 55.7 % of stature (54.6 %; 55.9 +/- 0.5 %), standing L4-L5 compression 888 N (1586 N; 445-1000 N), the toe axis 0.3 mm from the first metatarsal head centre (21.3 mm), subscapularis and supraspinatus optimal fibre lengths 63.6 and 56.5 mm (87.3 and 68.2 mm). `ref_male_pcsa` is refitted on this body with the same method and targets: leg 28.38, arm 69.75, trunk 97.38 N/cm2 (28.39, 71.36, 99.03). `fix_trunk_pcsa` stays off: on top of these fixes it raises upright trunk flexion to 230.9 N m against McNeill 1980's 160.7 N m (+/- 25 %) and Sheikhzadeh 2008's 120 +/- 37 N m (147.6 N m without it). The default model goes from 368 to 390 actuators and from 406 to 428 tendons (positions unchanged); `myoMimicFullbodyV2-v0` on the default body goes from 1460 to 1504 observations and from 368 to 390 actions, and `myoFullBodyDirectionalV2-v0` from 1185 to 1229 observations, on CPU and mjlab alike. The kinematic fingerprint changes from `1866f12d83c2e630` to `e451555c5ceb1ea9`. `enable_flexible_spine` now also needs `fix_trunk_mass` and `enable_thoracic_extensors` turned off. Every non-default body is named relative to the new default, so its `myofullbody_v2@<hash>` changes. Policies, SuperMimic checkpoints and clips of the earlier default do not fit the new one and are not converted; refit clips for it.
* **The toes carry the metatarsal-head capsule of `fix_forefoot_contacts` (on in the default `myofullbody_v2`).** `foot_mth_{r,l}` sat on the hindfoot, concentric with the toe (MTP) axis, so as the heel rose over flat toes it turned in place: its floor contact slid at radius x heel-rise rate and friction resisted the rise about the toe joint. On the default body's foot at 1 body weight and 2.5-5 rad/s of heel rise (the policies' late-stance toe-joint speed is 2.7-2.9 rad/s median, 6.3-7.0 rad/s at the 95th percentile) the capsule slid at 0.03-0.07 m/s and put 4.8-5.3 N m (0.057-0.063 N m/kg) against the rise; in replays of three trained walking rollouts it was 0.032-0.034 N m/kg (median over late stance) and 0.051-0.053 N m/kg (peak), with a fore-aft force on the capsule of 0.17-0.18 BW (median) that the toes' friction opposed. The metatarsal heads roll on the plantar plate and sesamoids, which move with the proximal phalanges, so the capsule is now on `toes_{r,l}` at the same place (a surface of revolution about the axis, so the collision shape is unchanged at every toe angle): its contact does not slide (same rig: at most 1e-4 m/s and 0.006 N m) and its normal force still passes through the joint axis. Masses, joints and the standing pose are unchanged; the kinematic fingerprint of the default body changes from `cc8a1affec8310d4` to `1866f12d83c2e630` (the foot geoms' bodies are part of it), so clips must be refitted. `trajectory_contacts.foot_contacts` no longer special-cases the capsule. The plantar sensors' metatarsal-head and toe regions (`met_medial`, `met_lateral`, `hallux`, `lesser_toes`) are now boxes in the toe-joint frame, split by a plane parallel to the joint axis half way to the nearest toe-capsule contact line; the metatarsal-head regions match contacts of the whole foot, so the capsule's load reads as metatarsal-head load and the regions still sum to the foot's total, with the toes dorsiflexed 0-60 deg over a raised heel or under a flat hindfoot. The split foot of `enable_midfoot` keeps its earlier regions.
* **The default `myofullbody_v2` body is calibrated with `ref_male_pcsa`.** `FullbodyV2SpecConfig()` now has `strength_calibration="ref_male_pcsa"`: each muscle's peak force is its region's fitted specific tension (leg 28.39, arm 71.36, trunk 99.03 N/cm2; refitted on 2026-12-16, above) times its measured cross-section, instead of the group multipliers of `ref_male_calf_elastic`, which were fitted on the body without the anatomy fixes. `ref_male_calf_elastic` stays selectable on the new geometry (`FullbodyV2SpecConfig(strength_calibration="ref_male_calf_elastic")`). Joints, observation and action sizes and the kinematic fingerprint are unchanged; peak forces, and so the dynamics, are not. Every non-default body is named relative to the new default, so its `myofullbody_v2@<hash>` changes. Policies trained on the default with the earlier calibration do not carry over.
* **The default `myofullbody_v2` body has every verified anatomy fix.** `FullbodyV2SpecConfig()` now turns on `enable_knee_capsule`, `enable_hip_capsule`, `enable_deep_hip_rotators`, `fix_forefoot_contacts`, `enable_foot_intrinsics`, `fix_gastrocnemius_condyles`, `fix_lumbar_range`, `enable_thoracic_spine`, `enable_leg_inertia`, `enable_arm_inertia`, `fix_wrist_range`, `fix_wrist_wraps`, `fix_trunk_muscle_paths`, `fix_thoracic_erector_paths` and `fix_clavicle_length`; `FullbodyV2SpecConfig.rigid()` turns them off, so it is still the body before any of these fixes. The strength calibration first stayed `ref_male_calf_elastic`, which was fitted on the body without the fixes (now `ref_male_pcsa`, above). The default model goes from 354 to 368 actuators (obturator internus and externus, five plantar intrinsic foot muscles per side), from 89 to 127 positions (twelve thoracic levels, the proximal carpal rows) and from 51 to 86 equality constraints; `myoMimicFullbodyV2-v0` on the default body goes from 1356 to 1460 observations and from 354 to 368 actions, on CPU and mjlab alike. The kinematic fingerprint changes from `7decc5d0d5247ee5` to `cc8a1affec8310d4` (`9fc411614009d2fa` without `fix_clavicle_length`). `enable_flexible_spine` now needs `fix_lumbar_range`, `enable_thoracic_spine` and `fix_thoracic_erector_paths` turned off. Every non-default body is named relative to the new default, so its `myofullbody_v2@<hash>` changes once more. Policies, SuperMimic checkpoints and clips of the earlier default do not fit the new one and are not converted; refit clips for it.
* **The default `myofullbody_v2` body is the calf-elastic body with the toe fixes.** `FullbodyV2SpecConfig()` now has elastic leg muscles, the `ref_male_calf_elastic` strength calibration (new field `strength_calibration`), `fix_toe_range` and `fix_windlass_pulley`; it compiles to the model that `training/supermimic` called `myofullbody_v2_calf_elastic_toe` (that name is removed), field by field. The old default is `FullbodyV2SpecConfig.rigid()`, named `myofullbody_v2_rigid` (also a SuperMimic body). Body names stay relative to the default, so every non-default body gets a new `myofullbody_v2@<hash>`; each other SuperMimic body name still builds the same model. Old names and hashes are not translated: SuperMimic checkpoints written before the switch are refused by the contract check unless `accept_contract_mismatch` is set. The obs and action sizes of `myoMimicFullbodyV2-v0` and `myoFullBodyDirectionalV2-v0` are unchanged, but the default model's dynamics (elastic leg muscles with fiber states, calibrated strengths) and toe range differ. The kinematic fingerprint changes from `5c12d6cdd05920de` to `7decc5d0d5247ee5`: none of the installed `myofullbody_v2` clips is fitted to the new default; they still load on `myofullbody_v2_rigid`. On one CPU core the default steps at about 425 steps/s against 1459 for the rigid body. `strength_calibration` needs elastic muscles and the v2 muscle parameters (set it to `None`, or use `rigid()`, for a body with either off), and a subject-body record's `base` is relative to the new default (`geometry_fields`), so records derived on the old default no longer apply to it; they are not migrated. `make_env(..., backend="mjlab")` now builds the twin with the CPU activation callbacks suspended, so it no longer fails while an elastic CPU env is open in the same process.
* **`myofullbody_v2` body names hash only the changed config fields.** A non-default body (`myofullbody_v2@<hash>`, and the `body_config_hash` of SuperMimic checkpoints) is named from the `FullbodyV2SpecConfig` fields that differ from the defaults, nested dataclasses included (`changed_fields`), so adding an option with a default value no longer renames existing bodies. `myofullbody_v2`, `myofullbody_v2_native` and the kinematic fingerprints are unchanged; the other names change once. Checkpoints that carry the old hashes are refused by SuperMimic's contract check unless `accept_contract_mismatch` is set.
* **AMASS SMPL+H clips keep their stance feet still (`myosuite.biomechanics.retarget_smplh`).** The ground step after the landmark fit refits the root translation so each stance foot's lowest material point stays still on the floor (`myosuite.core.trajectory_contacts.fit_root_to_contacts`, shared with `scripts/mimic/retarget_opensim_ik.py`); before, it only shifted the root height, and the stance feet of the KIT clips slid at 1-7 cm/s. Joint angles are unchanged; the root path, and so the clip's speed, changes. Stance now needs a heel or toe vertex slower than 0.3 m/s (was 0.5 m/s) under 3 cm, with runs under 0.1 s removed; `SMPLHSource.ground_sigma` is gone and `min_phase_s` is new. Clips record `ground_step`, `stance` and `root_shift_m` instead of `ground_shift_m`; `scripts/mimic/retarget_amass.py` refits clips without the current `ground_step`. Policies trained on the earlier KIT clips tracked the sliding feet.
* **Python 3.11 default across CI, docs and install guides ([#808]).** Workflows (`python-app.yml`, `docs.yml`,
  `pipy_release.yml`), Read the Docs and `uv` setup examples now pin to Python 3.11 instead of 3.10. Package metadata
  keeps `requires-python = ">=3.10"` (tested on Linux CI) until the MuJoCo 4 transition, and the full CI matrix adds
  Python 3.15 on Linux for the ONNX-free native CPU path.
* **MuJoCo 4.0 and 4.1 are allowed for the CPU backend ([#972]).** The core dependency is `mujoco<4.2` (Intel Macs
  keep `<4`: MuJoCo 4 has no Intel macOS wheels), and `myo-sim>=0.2.5,<0.3` accepts patch releases. `myo-sim` 0.2.5
  still declares `mujoco<4`, so MuJoCo 4 needs an install override for now (*MuJoCo 4* in the install guide); CI
  tests 4.0.1 and 4.1.0 that way (`mujoco4.yml`). Python 3.10 and the `mjx` extra stay on MuJoCo 3, and so does
  mjlab (installed below Python 3.14), since released mjlab (1.4-1.6) pins MuJoCo 3. On MuJoCo 4, the new side-site
  rule changes some muscle paths of the current `myo_sim` models, and contact-rich episodes (heightfield terrain,
  hand-object) drift, so several registered envs do not replay their MuJoCo 3 trajectories; see *Compatibility notes
  for MuJoCo 4* in `docs/baseline_checkpoints.md`.

### Fixed

* **ChaseTag EVADE episodes can be won again.** Since 3.1.0 `ChaseTagEnv` compared the summed `data.time` with
  `maxTime + 1e-9`. After the last step the time limit allows, that sum is 20.00000000000146 s (20 s envs) or
  10.000000000000009 s (10 s envs), so the win never fired: an evader that survived the whole episode ended with
  `solved = 0` and score 0, while one tagged at 19.9 s scored 0.995. The time limit is now counted in control steps
  (`round(maxTime / dt)`), and the last step of a survived EVADE episode terminates with `solved = 1` (reward weight
  +1000) and score 1.0, as in 3.0. This changes the returns of the ids that sample EVADE:
  `myoChallengeChaseTagP2-v0`, `myoChallengeChaseTagP2eval-v0` and their `myoSarc` / `myoFati` variants. A CHASE
  time-out is unchanged: the episode is truncated without the `lose` penalty and scores 0 with the full `maxTime`,
  on the CPU and on the mjlab twin of `myoChallengeChaseTagFBP2-v0`.
* **`info["obs_dict"]` keeps the values of its own step.** Die Reorient, Bimanual and TableTennis (21 ids with the
  `myoSarc` / `myoFati` variants) put views of `MjData` into their observation dict (object, fingertip, ball and
  paddle positions, `sensordata` slices). The arrays in a step's `info` changed at the next step, so a logged
  rollout (`examine_policy`, code that keeps `info`) showed the final state at every step for these keys.
  `MyoGymnasiumEnv._finalize_step` now stores copies of such views, for every env. Observations and rewards are
  unchanged.
* `Trace.close()` and `Trace.save()` keep the recorded dtypes. They cast signed integers to int8 and floats to
  float16 by default, so a step counter above 127 wrapped, values above 65504 became `inf` and actions kept three
  significant digits (`examine_logs --save_paths`, `Trace.save(path)`). Pass `i_res` / `f_res` to down-cast.
* `myoChallengeTableTennis*` keep the legacy 1280x1080 offscreen buffer on the CPU backend. `MjSpec.attach` dropped
  the body spec's `visual` settings, so rendering above 640x480 raised `Image width 1280 > framebuffer width 640`.
  Physics is unchanged; the recipe's docstring now says which bodies the legacy compiler bounds reach (six scaffold
  bodies, not the hand bones or the ball, whose 7.2e-7 kg m^2 hollow-sphere inertia differs from the legacy model's
  1e-4 floor).
* **The walk tasks observe and reward the velocity of the centre of mass.** `myoLegWalk-v0`, the rough, hilly and stairs
  walks and their `myoSarc`/`myoFati` variants computed `com_vel` as the mass-weighted mean of the linear part of
  `data.cvel` (inherited from 2.x). MuJoCo takes that part at the subtree centre of mass of the kinematic root, not at
  each body's own centre of mass, so the rotation of the segments was left out. On random-action rollouts (seed 0) the
  value was 0.20 to 0.27 m/s off the true velocity (`mj_subtreeVel`) on average and up to 1.06 m/s along the walking
  direction, and at the reset keyframe it read 1.30 m/s where the body moves at 1.76 m/s. The CPU env, the mjlab twin
  and `MjxLegWalk-v0` now use one shared term, `terms.base_obs.com_linear_velocity`. This changes the `com_vel`
  observation (2 of 403 values), `vel_reward` (by up to 0.68 of its range of 2; weight 5 in the dense reward) and
  `solved` of these ids. Dynamics, terminations and the other observations are unchanged. The parity baselines of
  `myoLegWalk-v0` and `myoLegRoughTerrainWalk-v0` are regenerated. Checkpoints trained before the fix still load but
  read a different `com_vel`; see `docs/baseline_checkpoints.md`.
* **A diverged step is no longer scored from MuJoCo's reset state.** When `mj_step` meets a bad `qpos` / `qvel` /
  `qacc` it resets the data to `qpos0`, and the reward dict of that step was computed from the reset state. In the
  ChaseTag envs the agent and the opponent are then both at the origin, so the step paid the tag (reward +1002.8,
  `solved = 1`, score 0.9995) and `get_metrics` reported a win after 0.01 s; `myoTorsoPoseFixed-v0` reported `solved`
  with reward +8.0. From the first diverged step until the next reset, `MyoGymnasiumEnv._finalize_step` now caps the
  reward and the `sparse` score at 0 (a failure penalty of the env stays, e.g. -10 in `myoFullBodyWaypoint-v0`),
  clears `solved` and sets `lose` where the env has one (ChaseTag and RunTrack `get_metrics` then report the full
  `maxTime`). Every step's `info` has a boolean `mj_unstable`. This also covers rollouts of the unwrapped env
  (`examine_policy`). `MjInstabilityTerminationWrapper` still ends the episode, and applies the same cap and flag to
  envs whose `step` does not end in `_finalize_step`. `env.unwrapped.mj_instability_termination = False` switches
  both off. Regular steps are unchanged.
* **`myosuite-musclemimic-fullbody-eval --path` no longer replays the clip in place of a failed policy.** When the
  checkpoint's policy could not be loaded (for example without `orbax-checkpoint`, which installs on Linux only) or the
  checkpoint had no policy, native playback logged a warning, played the reference motion, printed its tracking error
  and exited with 0. It now exits with an error that names the cause; `--replay` (or
  `MYOSUITE_MUSCLEMIMIC_DISABLE_LOCAL_POLICY=1`) plays the reference motion on request. The ONNX policy video of
  `--backend mjlab --onnx --record` is written at the control rate (100 fps for 5 physics steps of 2 ms per frame);
  it played 5x too fast.
* **Hugging Face downloads are pinned to tested commits.** The reference clips of `myoFullBodyDirectional-v0` and
  `myoChallengeChaseTagFBVs-v0`, the MuscleMimic teacher `amathislab/mm-10m-2` (`hf://` checkpoint paths, the steered
  teacher), the demo motions, the Blender muscle meshes, the tracking dataset of `myoMimic-v0` and the clips of
  tutorials 5.2 and 5.3 were downloaded from each repo's moving `main` branch, so the tracking targets, rewards and
  teacher policy of a fixed MyoSuite version could change with an upload. They now come from the commit in
  `myosuite.core.hf_io.HF_REVISIONS` (one table, TERRA-4B's pin included). `resolve_hf_snapshot` and
  `download_hf_dataset_file` take a `revision`, `hf://owner/repo@<revision>/...` selects another commit, and
  `$MYOSUITE_MIMIC_DATASET` accepts `owner/name@<revision>`; repos outside the table keep their default branch. The
  baselines keep following the release tags, but a revision passed to `download_baseline_file` is no longer replaced
  by `main` when it is missing (pass `fallback_to_main=True` for that), and the release-tag fallback to `main` now
  warns, naming the missing tag.
* `ActuatorGroupSpec.normalize_actions` defaulted to `True` and its docstring promised a sigmoid on the action, but
  neither the CPU `ModularTaskEnv` nor the mjlab twin applies one: `myoElbowPoseTask*` and `myoLegDirectional*`
  write actions in [0, 1] to `ctrl` as they are. The field now defaults to `False`, the two specs no longer set it,
  and `ModularTaskEnv` raises for `True` instead of ignoring it. No env changes behaviour.
* `ModularTaskEnv` raises `NotImplementedError` for a `TaskConfig.scene` it does not apply (a scene list or a named
  scene other than `"flat_floor"`). Every entry of a scene list compiled to the same model, and the scene picked at
  reset started its first episode from un-reset data; an unknown name was accepted and ignored. No registered id
  sets either; callables that edit the spec work as before.
* Uncertainty bands now reject failed/nonfinite nominal and sampled solves instead of
  including them in quantiles. OSQP statuses, iterations and residuals are retained;
  accepting `solved inaccurate` requires `UncertaintyConfig(allow_inaccurate=True)`.
* Uncertainty analysis no longer copies each private sampled model twice. Public
  static-optimization calls continue to leave the caller's model unchanged.
* **`myoArmReachFixed-v0` and `myoArmReachRandom-v0` are registered once.** Since 3.0 the basic suite also
  registered them (and their `myoSarc` / `myoFati` variants) on a 63-muscle, 38-dof arm with a `forearm_tip`
  target, before `myosuite.envs.myo.myoedits` replaced them with the documented 50-muscle, 18-dof index-fingertip
  task. Only the myoedits registration remains. Normal imports already got it, so observations, actions and the
  published checkpoints are unchanged. A process that reloaded the basic suite (as one registry test did) no longer
  switches these ids to the 63-muscle arm, and `myosuite_myoedits_suite` now lists the six ids instead of being
  empty. `register_env` now raises `ValueError` when a module re-registers an id that another module registered
  with a different spec; the registering module itself may still replace it, as on `importlib.reload`.
* **Volumetric muscles with pulleys follow their tendon path in Blender renders.** MuJoCo starts each branch of a
  tendon path after a `<pulley>` with a `(0, 0, 0)` marker point (`wrap_obj = -2`), and `--muscles volumetric` drew
  the whole path as one tube, so a muscle with pulleys ran to the world origin and back once per pulley. The finger
  extensor (`extn`, two pulleys) of `myoFingerPose*` and `myoFingerReach*` and their `myoSarc` / `myoFati` variants
  became a 1.63 m tube for its 0.19 m tendon, with its belly on the detour. Each branch is now a tube of its own
  (`muscle_tubes.split_branches`), joined into one mesh per muscle: the belly lies on the first branch, from the
  origin, and takes its shape from that branch's length; the branches after the pulleys are tendon. Muscles without
  pulleys export exactly as before, and `--muscles paths` was already correct ([#810]).
* Partial named motion clips preserve the model's reference pose for omitted joints when no keyframe exists, including nonzero joint references and free-root positions and quaternions. Models with keyframes still use keyframe zero.
* Re-registering a model's spec recipe takes effect on the next build even after its previous spec has been cached; other recipes retain their caches.
* Incomplete packaged KIT motion sets raise `MissingMotionData` with missing-file counts and setup guidance even when the cache's first clip exists. Explicit user clip lists retain their normal missing-file errors.
* **Mimic resets always leave a reference transition.** CPU and mjlab `myoMimic-v0` sample only bins with a frame before the clip end. A one-second clip at a 10 ms control step previously created a bin containing only its final frame; resetting there made the first step index past the clip or enter the next clip. Terminal frames remain available for final-step scoring and failure statistics. Clips shorter than one control transition now fail with a clear error.
* **CPU clip-following rewards and termination use the post-step pose.** `MuscleMimicClipEnvV0` refreshes derived MuJoCo state after its control-step integration, so tracked sites and muscle geometry agree with the returned qpos/qvel. Site-based rewards and early termination can differ from earlier evaluations; action/observation layouts and integration trajectories are preserved.
* Motion NPZ loading rejects empty clips, inconsistent frame counts and malformed site-position arrays before playback.
* **`solved` of the walk tasks means sustained walking.** `myoLegWalk-v0`, the rough, hilly and stairs walks and their
  `myoSarc`/`myoFati` variants set `solved` on every step on which the body was upright and within 0.5 m/s of the target
  velocity. The reset keyframe already moves at about the target speed, so a zero-action episode that falls after
  about 0.2 s had 7 to 10 solved steps and `evaluate_success` (more than 5 solved steps) reported 100 % on all four
  ids, as did random actions. `solved` is now true only once that condition has held on every control step of the last
  second of the episode (`LOCOMOTION_SOLVED_WINDOW_S`, 100 control steps; shared terms `locomotion_streak` and
  `locomotion_sustained` in `terms.base_reward`), so the earliest solved step is step 100 and a fall or a step off
  target starts the count again. The per-step flag stays available as `on_target` in
  `info` and the reward dict. The mjlab twins follow: `Episode_Metrics/success` is the new flag on the last step of an
  episode and the new `Episode_Metrics/on_target` is the share of an episode's steps on target. `solved` has no reward
  weight in any registered walk config, so rewards, observations and dynamics are unchanged; what changes is every
  success rate of these ids (`evaluate_success`, `scripts/eval_mjlab_policy.py`, `scripts/train_sb3.py`,
  `--stop-on-success`, the success curves of tutorial 2.3). See `docs/baseline_checkpoints.md`.
* **`myoChallengeBimanual-v0`: the first `reset()` draws the box size, and `get_metrics` can report a success** (also
  the `myoSarc` / `myoFati` variants).
  - The first reset of every env instance skipped the box-size draw and kept the nominal box
    (`[0.036, 0.044, 0.014]`). `reset(seed=0)` therefore gave another box on a fresh instance than on a reused one
    (`[0.0383, 0.0418, 0.0150]`), with other observations once the box moves, and an evaluation that builds one env
    per episode never saw the size randomisation. The first reset now draws like every later one. This changes the
    first episode of each instance; later episodes are unchanged.
  - `get_metrics` counted a path as solved when it had more than 5 solved steps, but the env ends the episode on the
    step after the first solved one, so the score was 0 for every rollout. A path now succeeds with at least one
    solved step and a clean contact history, as in TableTennis. `rwd_dict["solved"]` is a `bool` on every step (it
    was a 1x1 array until the box came near the goal), so the per-step reward dicts of a rollout stack into a path.
* **MyoChallenge resets start with the coupled joints on their joint couplings.** The `reset` overrides of the
  ChaseTag, Soccer, OslRun, Relocate and Bimanual envs wrote keyframes and reset noise into `qpos` without the
  projection of `MyoGymnasiumEnv.reset` ([#630] had left the MyoChallenge envs as expected failures, pending
  maintainer sign-off), so MuJoCo pulled the dependent joints of the `mjEQ_JOINT` couplings back during the first
  steps. Offsets right after `reset`, and what the projection changes:
  * `myoChallengeChaseTagP1/P2/P2eval-v0`: patella rotation 0.74 rad and 3.6 rad/s off (walk keyframes 2 and 3, as in
    `myoLegWalk-v0`); largest `|qacc|` at t=0 1355 -> 391 rad/s^2 (P1). The patella moves 3.6 cm and the feet up to
    1.6 cm (tibial rotation; under 3 mm in height). P2 also drew its N(0, 0.02) reset noise on the coupled joints.
  * `myoChallengeRelocateP1/P2/P2eval-v0`: shoulder rhythm up to 0.16 rad off; largest coupling force 602 -> 5.5 and
    `|qacc|` 410 -> 115 rad/s^2 (P1). The palm starts 4.3 cm (P1) and 3.0 cm (P2, mean) from its former place, and
    the reset noise of P2 no longer moves the coupled shoulder joints (largest palm std 6 -> 2 mm).
  * `myoChallengeOslRunFixed/Random-v0`: 0.16 rad (keyframes 0-2; the patella of keyframe 0 is 5.2 cm off); the
    biological foot moves up to 1.4 cm.
  * `myoChallengeBimanual-v0` 0.034 rad (ring abduction of the prosthesis, 2.5 mm), `myoChallengeSoccerP2-v0`
    0.025 rad (reset noise on the coupled lumbar and knee joints), `myoChallengeSoccerP1-v0` 3.5e-5,
    `myoChallengeChaseTagFBP2-v0` 4.2e-4 (0.054 in velocity, 0.4 mm).

  These resets now call `MyoGymnasiumEnv._project_joint_couplings` before `mj_forward` (a no-op for the die-reorient
  and Baoding models, which have no couplings), the mjlab twin of `myoChallengeChaseTagFBP2-v0` projects in
  `reset_to_cpu_state`, and the couplings are read once per model instead of at every reset. This changes the start
  state of these ids and of their `myoFati` / `myoSarc` variants; the observation, action and reward definitions are
  unchanged, and the parity baseline of `myoChallengeRelocateP1-v0` is regenerated. Table tennis follows in the next
  entry; `myoChallengeChaseTagFBVs-v0` (the two-agent env, patella 5.2 cm off) is **not** changed and stays an
  expected failure of `test_joint_coupling.py`. See `docs/baseline_checkpoints.md`.
* **Table-tennis resets start on the joint couplings, with the paddle still in the hand.** The `default` keyframe of
  `myoChallengeTableTennisP{0,1,2}-v0` set the right shoulder rhythm (sternoclavicular, acromioclavicular, scapula and
  humerus rotations, `shoulder1_r2_r`) up to 0.59 rad and the lumbar `L3_L4_FE` 0.097 rad off their couplings, and
  projecting it as it was would have moved the grasp site 7.9 cm, off the paddle handle. The seven right-arm joints
  (`elv_angle_r` to `deviation_r`) are re-solved, by up to 0.42 rad (`shoulder_rot_r`), so that every coupled joint is
  on its polynomial while `S_grasp` keeps its pose (5e-6 m, 2e-4 rad) and the wrist stays 2 degrees inside its flexion
  limit. The paddle spawn, the 1.7 cm handle-to-grasp distance and the seven hand-paddle and arm-torso contacts are
  unchanged; the largest coupling force at t=0 falls from 928 to 190. The CPU reset and the mjlab twins
  (`TableTennisReset`, also after joint noise) now project like the other MyoChallenge envs. This changes the start
  state of these ids and of their `myoFati` / `myoSarc` variants; the observation, action and reward definitions are
  unchanged, and no parity baseline covers them.
* **`myoFullBodyWalkSAR-v0` rewards walking forwards.** The forward-velocity term tracked the root's world `+y`
  velocity, but the MuscleMimic full body faces `-y` (heel to toe is `(0, -1, 0)` at the keyframe), so the reward
  peaked for walking backwards: at the 1.2 m/s target it paid 5 x 0.003 forwards and 5 x 1.0 backwards. It now tracks
  the root velocity along the body's heading (the pelvis' anterior axis, read from the model, turned by the root
  yaw) instead of a fixed world axis. Observations and actions are unchanged; policies trained on the old reward walk
  backwards and score low on the new one. Tutorial 5.5's random-action comparison reports displacement along the
  same direction.
* **`myoMimic-v0` mjlab twin: the last step of an episode counts in the reset statistics.** With `reset.auto_reset`
  (the default) mjlab resets an ended env inside `step()`, before the motion command's update of that step, so the
  episode was folded into its start bin without its last reward and one frame early. A one-step time-out got return
  0 where the CPU env records 100 x the step reward (bin estimate 0 instead of 3.74 on a test clip), a three-step one
  68 % of it, and a failure was booked in the bin of the frame before it. Bins with short episodes, such as starts
  near a clip end, looked like failures and were over-sampled by the return-based resets (`reset.mode="return"`, the
  `supermimic` preset). The reset now folds that step first: bin returns and failure bins match the CPU
  `ResetSampler`, and the logged `task_reward` metric includes the last step. Runs that reset the env themselves
  (`reset.auto_reset=False`, as `training/supermimic` does) are unchanged. This changes the twin's reset distribution
  during training, not its observations, actions or rewards.
* `MuscleMimicClipEnvV0` returns raw observations by default (`use_obs_normalizer=False`). Its in-env running
  normaliser made the first observation of every new env all zeros, gave each env of a vector env its own drifting
  statistics, was never saved and clipped to +-10, so `reset(seed)` did not determine the observation and tutorial
  5.2 rendered a policy on inputs it was not trained on. Tutorial 5.2's policy now holds the normaliser as buffers:
  shared by all envs, updated after each PPO update and saved in the checkpoint. Checkpoints trained with the old
  tutorial do not load into the new `ActorCritic`.
* The site-tracking error of the MuscleMimic full-body playback (`myosuite-musclemimic-fullbody-eval`,
  `PlaybackResult.mean_tracking_error`) and the SAR activation collector's episode filter match clip columns to
  the model's mimic sites by name. They paired them by position, so a body posed exactly on the reference
  reported 0.25 to 0.45 m. Activation sets collected with the old filter were selected by that number.
* The SAR activation collector (`collect_activations`, tutorial 5.5) ranks fixed-length episodes. Every episode
  starts on the reference, so its tracking error grows from zero; with random starts running to the clip end the
  shortest episodes, near the clip end, had the best mean and were the ones kept. Each step is now scored on
  forwarded data against the clip frame it reached, fallen episodes (free root below `min_root_height`) are
  rejected, and the first `warmup_steps` activations after the `act = 0` reset are left out.
  `max_steps_per_episode` is now the length of every episode (default: half the clip). Activation caches built
  before this change hold the biased selection: delete them.
* **`myoChallengeChaseTagFBVs-v0` training reward.** The chaser earned `0.5 exp(-d) + 0.01` on every step and a
  one-shot +1 for the tag, which also ends the episode: staying 0.6 m from the runner paid 0.28 per step, a
  discounted return of 28 (gamma 0.99) against 1.33 for tagging now, so the dense reward's optimum was never to tag.
  The proximity terms now pay the change of `exp(-d)` since the previous step (potential-based shaping, bounded
  by the weight over an episode), and the per-step survival reward goes to the runner only. Observations, actions,
  terminations and `info["score"]` are unchanged; policies trained on the old reward should be retrained.
* Tutorial 3.3 (inverse dynamics) fixes the swapped `cmc_abduction` / `cmc_flexion` header labels in
  `tutorials/files/3.3/trajectory.csv` (left over from the older MyoHand joint naming) and selects trajectory
  columns by joint name.
* DynSyn grouping (`training/dynsyn`, `python -m myosuite_dynsyn.groups`) puts the dependents of joint equalities on
  their couplings after every random velocity draw. They had their own random velocities, so on `myoLegWalk-v0`
  the knee translations left their range by up to 121 ranges and every knee-crossing muscle changed length
  together: `bfsh_r` was grouped with `bflh_r`, `semimem_r` and `grac_r`, `sart_r` with `tfl_r`. Groups of models
  with joint couplings change; DynSyn checkpoints keep the groups they recorded.
* **ChaseTag observes the velocity the opponent moves with.** `opponent_vel` held the opponent policy's raw
  `[speed, turn rate]` command, while the opponent moves with that command capped at 2 m/s and 2 rad/s. In EVADE
  episodes the chasing opponent turns towards the agent at a rate proportional to the distance and, in
  `myoChallengeChaseTagP2eval-v0`, draws its speed from 1-5 m/s, so the observation showed e.g. `[2.83, 2.88]` while
  the opponent moved at `[2.0, 2.0]`. The observation is now the applied velocity. The cap itself stays: it was in
  place before the P2eval speed range was added and is what the MyoChallenge 2023 evaluation ran, so 75 % of the
  P2eval EVADE episodes chase at 2 m/s; the registration now says so. Observations change in the EVADE episodes of
  `myoChallengeChaseTagP2-v0`, `myoChallengeChaseTagP2eval-v0` and their `myoSarc` / `myoFati` variants; dynamics
  and rewards are unchanged.
* **`myoChallengeChaseTagFBP2-v0`: the `rel_vel` slots of `opponent_relative` hold a velocity.** On both backends
  the block subtracted the agent's world-frame root velocity (m/s) from the opponent's `[speed, turn rate, 0]`
  command, so the slots mixed m/s with rad/s and could not tell the opponent's direction of motion (e.g. `rel_vel`
  plus the agent velocity gave the command `[0.92, -1.82, 0]` for an opponent moving at `[0.44, -0.81, 0]` m/s). The
  opponent's velocity is now its world-frame displacement over the last step divided by the control step (zero after
  a reset), on the CPU env and on its mjlab twin. Observation contract change of the 537-dim FBP2 observation (3 of 537 values); no FBP2
  checkpoint is published. `rel_pos` and `dist` are unchanged (the opponent stays at its mocap height, z = 0).
* **Soccer and Bimanual report their time limit as `truncated`.** Both ended a time-out as a task end: Soccer with
  `terminated=True` at step 1001 (its 10 s rule compared the summed `data.time`, 9.99999999999989 s after 1000 steps;
  the registered limit of 2000 steps never applied), Bimanual with `terminated=True` and `truncated=True` together at
  step 1000 (summed time 10.000000000000009 s > 10 s). Learners that bootstrap on truncation treated the time-out as
  a real end. Soccer now truncates after `max_time_sec / dt` control steps (1000), and its registered
  `max_episode_steps` is 1000; Bimanual leaves the limit to `TimeLimit`. On the time-out step `rwd_dict["done"]` is
  now false, so Soccer pays `alive` and no longer counts the time-out in `sparse` (the `points` metric) and reports
  10.0 s instead of 10.01 s. Affects `myoChallengeSoccerP1/P2-v0`, `myoChallengeBimanual-v0` and their `myoSarc` /
  `myoFati` variants; goal, fall and drop endings are unchanged.
* **The MuscleMimic clip lookahead holds the last frame at the clip end.** The 5-slot, 20-frame lookahead of the
  clip-mode mjlab tasks (`myoMimicFullbody-v0`, `myoMimicBimanual-v0`, the `myoMuscleMimic*` aliases and the SAR
  tasks) and of the CPU `MuscleMimicClipEnvV0` indexed future frames modulo the clip length, while the episode holds
  the last frame and truncates there. In the last 100 frames of every clip the policy was shown targets from the clip
  start: on a 300-frame walk at 1.2 m/s the root delta of a slot jumped from +0.48 m to -2.88 m. Both now hold the last
  frame (`terms.mimic_obs.mimic_lookahead_obs` and the mjlab lookahead term), as MuscleMimic's own lookahead
  (`FullbodyObsAdapter`), `MimicEnv` and the episode itself do. Observation sizes, rewards and dynamics are
  unchanged; only lookahead values within 100 frames of a clip end change. See `docs/baseline_checkpoints.md`.
* **Sarcopenia scales the passive muscle force too.** `apply_sarcopenia_to_model` and `apply_sarcopenia_to_spec`
  halved the active peak force `gainprm[2]` but left the passive peak force `biasprm[2]` at full strength (inherited
  from 2.x), so every `myoSarc*` id kept the passive stiffness of a healthy muscle: at a stretched pose the passive
  force ratio Sarc / base was 1.000 on every id, against 0.5 for the active part. MuJoCo's passive muscle force is
  `biasprm[2]` times the passive force-length curve, and a smaller cross-section lowers both. Both helpers now scale
  `biasprm[2]` of every muscle bias by the same factor, resolving automatic peak forces (`force="-1"`, the finger
  model) first; position servos and other non-muscle biases are unchanged. This changes the dynamics of every
  `myoSarc*` id on the CPU and of their mjlab twins (and of the `elbow_sarcopenia` recipe and MJX tasks with
  sarcopenia). No parity baseline covers these ids. See `docs/baseline_checkpoints.md`.
* **Random-target MuscleMimic tasks can be solved: the targets are the sites of one posture.**
  `myoMimicFullbody-v0`, `myoMimicBimanual-v0` and their aliases `myoMuscleMimic{Fullbody,Bimanual}-v0` drew every
  tracked site's target independently in one box, so a target set broke the skeleton's segment lengths (pelvis to hip
  0.72 m off on average) and, on the fixed-base bimanual model, moved the immovable torso site; the best attainable
  mean site error (0.18 m full body, 0.42 m bimanual) was above the 0.04 m `solved` threshold, so the success rate was
  0 for any policy. Each episode now tracks the sites of one random posture from a fixed table
  (`myosuite.utils.reach_workspace.reachable_postures`, 10,000 postures): joint angles uniform within their limits,
  coupled joints on their couplings (postures that push a coupled joint past its range are drawn again), and the
  full body's root lowered or raised so that its lowest tracked site is as high as when standing. The posture puts
  every site on its target, so `solved` is reachable; the threshold is unchanged. The CPU envs draw the posture with
  `np_random`, the mjlab twins (random mode) from the same table on the device. The `mimic_target_low` /
  `mimic_target_high` constructor kwargs are removed (`TypeError`), and so is
  `myosuite.terms.mimic_obs.sample_mimic_target_sites`. This changes the target distribution of these ids; see
  `docs/baseline_checkpoints.md`.
* **Static optimization flags the frames OSQP did not solve.** `StaticOptimizer.solve` and `static_optimization`
  stored OSQP's status but returned frames that stopped at `max_iter` (or with any other status than `"solved"`) as
  ordinary results, without a warning: with `max_iter=1` every frame of a myoArm clip came back unconverged, with
  activations up to 0.7 off the solved ones. `StaticOptimizationConfig.on_failure` now decides: `"warn"` (default)
  keeps the solution and warns (`StaticOptimizationWarning`), once per clip with the number of failed frames and
  their statuses; `"raise"` raises `StaticOptimizationError` naming the frame; `"nan"` returns NaN activations and
  forces for those frames. Converged results are unchanged.
* **`ChaseTagSteeredPair` teacher sees its previous action.** The 354 muscle-excitation entries of the `mm-10m-2`
  teacher's observation read the shadow body's `ctrl`, which was never written, so they were always 0. In training
  they hold the previous action. `SteeredTeacher.action` now keeps the raw action (`[-1, 1]`) in the shadow's `ctrl`
  and clears it on `reset`; the excitations sent to the FBVs agent are unchanged (`clip(action, 0, 1)`).
* **`training/chasetag_teacher`: the steering library follows its clips and is no longer unpickled.** `load_library`
  cached a pickled `ClipLibrary` keyed by the clip folder's path, the myo_sim version, `limit` and `ctrl_dt`, and
  loaded it with `torch.load(..., weights_only=False)` before looking at the clips. Clips re-retargeted into the same
  folder, another training split or filter, or a changed library class kept the old library (and every DAgger label
  and evaluation made with it), and loading the cache file ran whatever it contained. The motion data now goes
  through the task's motion cache (`build_motion_lib(..., cache_dir=...)`: NumPy arrays read with
  `allow_pickle=False`, keyed by the bytes of every clip, the compiled body, the tracked bodies, the control step and
  the preprocessing code), and the library's features are recomputed on each load. Old `lib_*.pt` files are no longer
  read.
* **`training/chasetag_teacher`: DAgger `val_mse` is measured on held-out bouts.** `distill.train` held out 2 % of
  the steps at random. Consecutive steps of a bout are near-duplicates and the half-turn copy of a validation step was
  in the training set, so the `val_mse` that `scripts/dagger.py`, `dagger_directional.py` and `retrain.py` log equalled
  the training error: on synthetic bouts it reported 0.00011 against 0.087 on unseen bouts. `load_data` now also
  returns a mask of the validation bouts (about 5 % of the bout files, chosen by a seeded hash of the file name, so a
  bout keeps its side in every round and run), `train(..., held_out=mask)` validates on them only and normalises the
  inputs on the training samples, and `augment_half_turn` adds the half-turn copies after the split, of training
  samples only. The same synthetic bouts now report 0.092 against 0.087. The fit uses 5 % fewer bouts; `train`
  without `held_out` keeps the step split.
* **`myoMimic-v0` envs reuse the in-memory motion library without re-reading the clips.** Every env checked the
  metadata of and hashed every clip file (and five source modules) before it could find the library already in
  memory: 167 ms for 48 clips of 369 kB here, several seconds for a 972-clip list, paid again by each env of a vector
  env. The content key is now memoised on each file's size, modification time and inode, so a repeated load reads no
  clip (14 ms for the same 48 clips); an edited clip gets a new stamp and is checked and hashed again. The library
  and the disk cache are unchanged.
* `myosuite.biomechanics.uncertainty.perturbed_model` scales the passive peak force only where the bias is a
  muscle bias. For `gaintype="muscle"` with an affine bias it had replaced the velocity coefficient
  (`biasprm="0 0 -10"` became 0), also with `strength_cv=0`, so every sample dropped that damping term.
* `opensim_motion_to_qpos` warns when a mapped coordinate leaves its joint range by more than 5 % of the range,
  naming the joints and the share of frames. Its default `signs` are gait2392's (knee flexion negative), so a
  Rajagopal-family file (OpenCap, AddBiomechanics) mapped with the defaults had its knees mirrored into
  hyperextension without a message; such files need `signs={}`.
* **Die Reorient and Relocate measure the rotation error as the angle between the object and the goal.** They used
  the norm of the difference of Euler angles, which jumps by up to 2 pi at the +-pi wrap and near gimbal lock and
  does not equal the rotation angle elsewhere. In `myoChallengeDieReorientP2-v0` a die 0.05 rad (3 deg) from its goal
  missed the 0.262 rad (15 deg) tolerance for 9 % of the goals, and one 0.25 rad away for 68 %; the `rot_dist` reward
  reached 8.3 for a 0.25 rad error. The `rot_dist` reward, the `sparse` score and `solved` now use the geodesic angle
  (`myosuite.terms.mimic_track.rotation_angle`, also in `obs_dict["rot_angle"]`). This changes success and rewards of
  `myoChallengeDieReorientDemo/P1/P2-v0` and the rewards of `myoChallengeRelocateP1/P2/P2eval-v0` (their `rot_th`
  is infinite), with the `myoSarc` / `myoFati` variants. The observations, including the Euler `obj_rot`,
  `goal_rot` and `rot_err`, are unchanged. The `myoChallengeRelocateP1-v0` parity baseline is regenerated (its
  observations are identical, its rewards differ by up to 0.64).
* `static_optimization_bands`: `joint_noise_deg` is the standard deviation of the joint-angle error that remains
  after the analysis' low-pass filter. It was white per-frame noise, of which the filter keeps about
  `sqrt(2 fc / fs)`, so the same motion gave narrower bands at a higher frame rate (torque band 0.52 N m at 100 Hz,
  0.28 N m at 400 Hz for 0.5 deg at 6 Hz on the elbow). Bands for a given `joint_noise_deg` are now wider and do not
  depend on the frame rate. New `joint_offset_deg` adds a constant error per sample and joint.
* **SAR synergy actions span the fitted synergies.** `extract_synergies` scaled the synergy activations to `[0, 1]`,
  while the mjlab SAR action term (`SARTorchTransform`) takes policy actions in `[-1, 1]`, as the SAR paper's
  pipeline and tutorial 2.3 do (`MinMaxScaler((-1, 1))`). Action 0, the mean of an untrained policy, decoded to the
  lower edge of every synergy, and every negative action lay below the data: with actions uniform in `[-1, 1]`, 50 %
  of the synergy coordinates were outside the fitted range and 62 % of the muscle activations were clamped at 0 or 1
  on a synthetic six-synergy set (now 0 % and 18 %). There is one range now, `SYNERGY_RANGE = (-1, 1)`:
  `extract_synergies` fits onto it, `encode_activations` returns it, and `decode_synergies` and `SARTorchTransform`
  take it; `SARTorchTransform` rejects a scaler fitted onto another range. `load_synergy_model` rescales a folder
  saved on `[0, 1]` (same data span, with a warning), so saved synergy models keep working. This changes the action
  semantics of the SAR tasks (`myoMimicFullbody-SAR-v0`, `myoMimicBimanual-SAR-v0`, their `myoMuscleMimic*` aliases
  and `myoFullBodyWalkSAR-v0`): policies trained on them before decode to other activations and must be retrained.
  Callers that passed `[0, 1]` values to `decode_synergies` (tutorial 5.5's random-synergy rollouts) pass `[-1, 1]`.
* **`myoChallengeDieReorientP2-v0`: `reset(seed)` no longer depends on the previous episode** (also the `myoSarc` /
  `myoFati` variants). The die's geom positions took their sign from the current `model.geom_pos`, which holds the
  previous episode's resized die, as a ratio that is not exactly +-1. The same seed then gave geom positions that
  differed by up to 4.5e-17 between a fresh and a reused env, and the contacts grew this into different rewards from
  the second step. The sign now comes from the compiled positions, so a seeded episode is bit-identical on any
  instance. Rollouts of the Die Reorient ids change at the 1e-13 level (in Demo and P1 the die geoms now sit exactly
  at their compiled positions, up to 1e-16 away before).
* **`solved` of the directional walks means sustained walking too.** `myoLegDirectionalForward-v0`,
  `myoLegDirectionalBackward-v0` and `myoLegDirectionalRandom-v0` counted every step on which the body was upright
  and within 0.5 m/s of the commanded velocity, so random actions that fall after about 1 s had 15 to 69 solved steps
  and `evaluate_success` reported 100 % for the forward and backward ids. They now use the same one-second rule as
  the walks (200 control steps of 0.005 s), through the new `RewardSpec.solved_window_s` of the `TaskConfig` route
  (default 0: the per-step flag of the reward terms, unchanged for every other task). The per-step flag is `on_target`
  in `info`; the mjlab twins log `Episode_Metrics/on_target` next to the new `Episode_Metrics/success`. Rewards,
  observations and dynamics are unchanged. See `docs/baseline_checkpoints.md`.
* Motion caches checksum all JSON metadata, including curation flags, so accidental metadata corruption triggers a rebuild. The cache schema is updated; previous entries are rebuilt without changing source clips or the task contract.

* **Pure joint-limit terms, batched term shapes and ChaseTag-vs EVADE scoring ([#803]).** `joint_penalty` and `joint_limit_violation` now read `EnvAccessor.joint_limits()` (`jnt_range` on limited hinge/slide coordinates) instead of `actuator_ctrlrange`, which mismatched `qpos` whenever `nq != nu` or muscles had `[0, 1]` control ranges. `MuscleActionTerm` scopes fatigue muscle counts to the entity's indexed muscle actuators and writes through `write_ctrl_to_sim`; pure observation, reward and termination terms preserve leading batch dimensions and target devices; `reset_random_pose` requires an explicit seeded `rng`; and `ChaseTagVs` `compute_damage` / `get_score` route tag damage according to the active `CHASE`/`EVADE` role and clamp scores to `[0, 1]` (`docs/baseline_checkpoints.md`).
* `DictObservationWrapper` and `PerturbationWrapper` forward public unwrapped environment attributes (`model`, `data`, `mj_render`), `DictObservationWrapper` accepts `obs_keys` / `filter_obs_keys=True` to expose only `env.unwrapped.obs_keys`, and `ModularMultiAgentSingleAgentWrapper` draws default random opponent actions from `env.unwrapped.np_random` instead of an unseeded `action_space.sample()` ([#805]).
* `HeightField.size` reads `hfield.data.size`, `ChaseTagField.flatten_agent_patch` passes `(y, x)` to `cart2map` matching `_compute_heightmap_obs`, and `ChaseTagEnv` seeds `self.np_random` before building terrain and opponents, clamps keyframe indices on single-keyframe models (`myoChallengeChaseTagFBP2-v0`), and handles exact-equilibrium repeller offsets and sub-unit probability sums.
* `myoChallengeBimanual-v0` (and its `myoSarc` / `myoFati` variants) updates `touch_history`, `max_force` and `goal_touch` in `reset()` and `step()` rather than inside `_get_obs_dict` / `get_reward_dict`, and keeps `obs_dict["time"]` as a 1-element array on drop termination.
* `myoChallengeTableTennisP{0,1,2}-v0` (and variants) updates `contact_trajectory` and multi-rally `relaunch_ball()` inside `reset()` / `step()` instead of `_get_obs_dict` / `get_reward_dict`, calls `mj_forward` and refreshes `obs_dict` after a ball relaunch, and samples `cal_ball_qvel` when `ball_qvel=True` even without `ball_xyz_range`.
* `myoChallengeSoccerP1/P2-v0` (and variants) sets `rwd_dict["sparse"] = float(goal_scored)` instead of `float(done)` so falls no longer award sparse points, enforces `min_agent_spawn_distance` between the root and the ball at reset, and defaults `goalkeeper_policy` to `"stationary"` when goalkeeper probabilities sum below 1.
* `RunTrackEnv` (`myoChallengeOslRunFixed/Random-v0`) stores `ACTUATOR_PARAM` and `OSL_PARAM_LIST` per environment instance rather than mutating shared class-level containers, and seeds `self.np_random` before constructing `TrackField`.
* `myoLegStandRandom-v0` (`LegReachEnvV0._generate_qpos`) perturbs and clips only `jnt_limited` coordinates instead of clamping the pelvis freejoint `qpos[0]` to `0.0` at reset.
* **The two-agent env ends a diverged episode.** `ModularMultiAgentTaskEnv` (`myoChallengeChaseTagFBVs-v0`) had no
  divergence check, and `MjInstabilityTerminationWrapper` found none to call, so after MuJoCo reset a diverged
  simulation to `qpos0` the match went on from that state and could be scored as a tag. Its `step` now uses the same
  check as `MyoGymnasiumEnv` (`mj_diverged`): the diverged step deals no damage, sees no falls, pays no positive
  reward or `info["score"]` (even on the final time-limit step of an `EVADE` bout) to either agent and terminates
  both; `info["mj_unstable"]` is on every step so evaluators can record diverged bouts as void/draw, and
  `env.unwrapped.mj_instability_termination = False` switches it off.

[#166]: https://github.com/MyoHub/myosuite/issues/166
[#525]: https://github.com/MyoHub/myosuite/pull/525
[#630]: https://github.com/MyoHub/myosuite/pull/630
[#644]: https://github.com/MyoHub/myosuite/pull/644
[#649]: https://github.com/MyoHub/myosuite/pull/649
[#672]: https://github.com/MyoHub/myosuite/pull/672
[#736]: https://github.com/MyoHub/myosuite/pull/736
[#749]: https://github.com/MyoHub/myosuite/pull/749
[#803]: https://github.com/MyoHub/myosuite/pull/803
[#805]: https://github.com/MyoHub/myosuite/pull/805
[#808]: https://github.com/MyoHub/myosuite/pull/808
[#810]: https://github.com/MyoHub/myosuite/pull/810
[#923]: https://github.com/MyoHub/myosuite/pull/923
[#972]: https://github.com/MyoHub/myosuite/pull/972
## [3.1.0] - 2026-11-11

Changes since **v3.0.0** (2026-10-07). `git log v3.0.0..v3.1.0` has the full commit list.

### Highlights

* **`myoMimic-v0`: multi-clip full-body motion tracking on myo_sim's `myofullbody`**, on the CPU and on mjlab, with
  task, body model and learning method kept apart. Its clips are AMASS SMPL+H motions retargeted onto the body by
  `scripts/mimic/retarget_amass.py` from your own AMASS download, and are matched to the body by a kinematic
  fingerprint.
* **myoSuperMimic (`training/supermimic`)**, a training project that trains, evaluates and fine-tunes SuperMimic
  trackers on `myoMimic-v0` through `make_env`.
* **DynSyn muscle synergies (`training/dynsyn`, [#572])** train mjlab tasks with one action per muscle group;
  MyoSuite plays the resulting checkpoints on both backends (`myosuite.utils.action_map`).
* **Muscle-level biomechanics in `myosuite.biomechanics`:** inverse dynamics of motion clips, static optimization
  (also live, with ground reactions without force plates), uncertainty bands for the estimates, OpenSim motions and
  effort metrics, next to inverse kinematics.
* **Full-body ChaseTag on `myofullbody`.** `myoChallengeChaseTagFBVs-v0` and `myoChallengeChaseTagFBP2-v0` run on
  myo_sim's released body with 10 s episodes; the scored 1v1 game has a first baseline
  (`onnx/chasetag_fbvs_baseline.onnx`) and a teacher built from a myoSuperMimic tracker (`training/chasetag_teacher`).
* **Joint couplings and the 3CC-r fatigue model move to `myo_sim` 0.2.5 ([#652]).** MyoSuite re-exports them, with
  bit-identical NumPy, torch and JAX results.

* **MyoChallenge 2026 tutorials on myoSuperMimic (5.4, 5.6, 5.7, [#663]).** Tutorial 5.4 distils a directional
  walker on `myofullbody` from the steered myoSuperMimic teacher; 5.6 is a Colab for invited teams to register at
  [mc26.myosuite.org](https://mc26.myosuite.org), export that walker (or start from a self-play refinement of the
  teacher's DAgger student) as one ONNX player for both chase and evade (546 observations, 354 muscle activations),
  submit it and watch the result on the website; 5.7 plays the teacher in the scored game. None of them needs a
  MuscleMimic body, checkpoint or clip.

* **Photorealistic Blender rendering of any MyoSuite rollout ([#540]).** One command turns a CPU rollout of a
  trained policy (`--checkpoint`) or of random actions (`--random`) into a Cycles render: animated USD export,
  a studio scene, ivory bones and volumetric muscles that thicken as they shorten and redden with activation.

  ```bash
  python scripts/render_blender.py --env myoLegWalk-v0 --checkpoint <run> --output leg-render
  ```

  ![Blender rendering of myoLegWalk-v0](docs/source/images/blender/leg_gait.webp)

  - Muscle volumes measured for the large leg and shoulder muscles (`myosuite.viz.muscle_tubes`), or MuJoCo's
    thin muscle paths; colour by activation or uniform (`--muscle-color`).
  - Optional body skin from a MuJoCo `.skn` file (`--skin`, translucent or opaque; `myosuite.viz.skin`), with a
    bundled full-body skin adapted from MakeHuman/MPFB (CC0 1.0) and fitted over the muscle atlas; `ViserSkin` draws it in mjviser.
    The bundled skin is smooth in motion: a slimmer forearm and wrist that rotate with the muscles under them, and
    shoulder weights that keep the skin from folding as the arm is raised or rotated.
    `--skin-texture` puts a colour image on the skin (the bundled skin takes textures in MakeHuman's UV layout).
    `python -m myosuite.viz.skin_glb` round-trips a skin through a rigged `.glb` to paint its blend weights in Blender;
    `--skin` also takes the `.glb`. Its bones are chained along the body tree, so the
    rig poses like a skeleton in Blender.
  - Anatomical muscle meshes in place of the tubes (`--muscle-mesh atlas|atlas-hd|PATH.glb`): 416 BodyParts3D
    muscles (CC BY 4.0), each weighted to the bones it attaches to, downloaded from the Hugging Face dataset
    `myohub/myosuite-assets` on first use. They bind to every body that draws the full body's bone meshes: arm and
    hand models get the muscles whose bones they have, several bodies in one model one set each (`--muscle-mesh-env`).
  - Preview, video and export-only modes; the `studio` or the task's own `mujoco` scene; tutorial 3.6.
  - Needs the optional MuJoCo USD dependencies and a separate Blender installation.
  - `checkpoint_utils.load_policy(..., strict=True)` raises instead of falling back to a random policy.

### Added

* **`myoMimic-v0`: multi-clip full-body motion tracking, on the CPU and on mjlab.** The task tracks the AMASS KIT
  motions retargeted onto the task model (by default MuscleMimic's 972 KIT training motions, `motion.clips="kit_train"`,
  the clips its released checkpoints were trained on; any clip, directory or `.txt` list works too; read from the local retarget cache that `scripts/mimic/retarget_amass.py` fills from an AMASS download,
  or from `$MYOSUITE_KIT_ROOT`) with myo_sim's
  `myofullbody`. It is defined apart from the body model and the learning method:
  - task: observations from a shared vocabulary (`myosuite.terms.mimic_track`, pure NumPy/torch functions a method can
    also differentiate), MimicReward as the proposed dense reward, a failure rule (mean relative site deviation 1 m,
    root position 1 m, root orientation 1 rad) and success metrics that do not depend on the control step
    (`myosuite.envs.myo.tasks.mimic.tracking.metrics`: tracked-to-end, normalized return per second, MPJPE, joint
    error, plus MuscleMimic's 0.5 m rule as an extra column; `unflagged` repeats them without the clips whose
    metadata carries `quality_flags`);
  - model: `EnvConfig.model` / `make_env(..., model=...)` picks the body of an id registered with
    `register_env(models=...)` (`"myofullbody"` so far);
  - method: typed presets (`MimicTaskCfg`, default `"supermimic"`) with dotted overrides through
    `EnvConfig.task_kwargs={"preset": ..., "overrides": {...}}`; the control step is `EnvConfig.ctrl_dt` (default 0.02 s).

  The mjlab twin reads the CPU registration (`register_cpu_twins`) and takes the muscle-command features.
  Clips are matched to the body by a kinematic fingerprint (`myosuite.biomechanics.retarget.kinematic_fingerprint`: joints, body tree,
  coupling polynomials, landmark bodies and foot collision geoms), so they keep loading under myo_sim releases that
  leave the body's kinematics alone; on a mismatch the error names the myo_sim version the clips were fitted for.
  `retarget_amass.py --stamp-fingerprint DIR` adds the fingerprint to clips fitted without it (qpos untouched).
  `make_env` also accepts `model=` and `ctrl_dt=` as keywords. `myoMimicFullbody-v0` is unchanged.
  Methods may replace the reward (`overrides={"reward_fn": fn}` with a pure `fn(state, ref, ctrl_dt)`, or a whole
  `RewardCfg`); the proposed reward is then still reported (`info["task_reward"]`, the twin's `task_reward`).
* **AMASS SMPL+H motions straight onto a body model** (`myosuite.biomechanics.smplh`, `.retarget_smplh`,
  `.retarget`; `scripts/mimic/retarget_amass.py`). SMPL+H forward kinematics in NumPy (subject shape, gender-specific
  model) and one explicit SMPL+H -> model table, calibrated on the model in SMPL's T-pose (GMR's approach, as MuscleMimic
  used it): per-segment proportion scaling, limb orientation targets and a per-frame ground height from the subject's foot
  contacts. A landmark IK solves each frame for the root and the independent joints only, so the joint couplings hold
  exactly; joint limits are hard, and smoothing keeps frames continuous. Thighs, shanks, feet and forearms follow the
  subject's segment directions between joint centres, so knee, ankle and elbow angles do not inherit SMPL+H's rest pose
  (its knees are 4-6 deg flexed, the left more than the right); where the model couples a twist to a hinge (the knee),
  the shank's axial twist is weighted down (anisotropic orientation targets); the elbows follow the source's
  upper-arm/forearm angle in the model's own convention (per-frame posture priors). On the 1080 KIT clips on
  myofullbody (myo_sim 0.2.4): no foot penetration, contact sliding 0.084 m/s (MuscleMimic's GMR clips: 0.093), the
  knees at their 0 limit on 5.4% (left) and 1.7% (right) of frames, elbow flexion within 0.2 deg of the source's
  (median). The source's knee range goes into each clip's metadata, and `--quality-flags` adds curation flags
  (`quality_flags`). `myoMimic-v0` uses these clips and refuses clips whose kinematic fingerprint does not match its body.
* **myoSuperMimic, a training project in `training/supermimic/`** (experimental; import name `supermimic`, not part of
  the `myosuite` package): SuperMimic (Liao et al.) on `myoMimic-v0`, a port of muscle-supermimic (Apache-2.0) with
  supermimic_vibed and BlinkMimic / InstantTrack (MIT) parts and systems options after XMimic (MIT); licences and
  notices in the project. It trains, evaluates, refines and fine-tunes through `make_env`, scoring imagined states
  with the task's pure terms through its own differentiable kinematics, muscle geometry and activation dynamics.
  Install: `pip install "git+https://github.com/MyoHub/myosuite.git@v3.1.0#subdirectory=training/supermimic"` (pulls in
  `myosuite[mjlab]`); usage and results in `training/supermimic/README.md`.
* **`projected_joint_couplings`** (`myo_sim.physics.joint_coupling`, re-exported as `myosuite.physics.joint_coupling`):
  the joint-coupling projection out of place, differentiable with Torch, in `JointCouplings`' topological order;
  `JointCouplings.as_torch`.
* **`build_native_mimic_fullbody_spec` takes `model_name`** (default `"myofullbody"`), the myo_sim full body to build.
* **`make_env(..., backend="mjlab", seed=...)`** sets the env config's seed. The `myoMimic-v0` `ModelInfo` exposes
  the joint-coupling map, the root body name, `qpos0` and the muscle and muscle-tendon names.
* **Muscle effort metrics for recorded rollouts:** `myosuite.biomechanics.effort` adds `squared_activation` (mean over time of `sum a^2`), `wasted_torque` and `cocontraction_index` (torque antagonists cancel, as in the co-contraction cost of [#607]) and `muscle_saturation` with `muscle_saturation_bounds` (the saturation metric of [#588] by Mark Colley, [#566]). Pure functions on NumPy arrays or torch tensors of shape `(..., T, M)`; no env coupling.

* **`load_fbvs_player` / `export_fbvs_onnx`** in `myosuite.integrations.musclemimic.fbvs_player` wrap a tutorial 5.4 walker as a ChaseTag FBVs player (546 -> 354) and write the ONNX the MyoChallenge server runs; tutorial 5.6 uses them instead of an inline wrapper ([#617]).
* **`decode_synergies(model, syn)`** in `myosuite.integrations.musclemimic.sar_extraction` maps SAR synergy activations back to muscle activations (the NumPy inverse of `encode_activations`); tutorial 5.5 uses it instead of its own decoder ([#616]).
* **Rollout videos without hand-written render loops:** `myosuite.viz.rollout_video` adds `record_rollout(model, data, step, n_steps)` (renders after each step, stops early when `step` returns `False`), `tracking_camera` (follows the free root body) and `offscreen_size`; `MotionClip.to_mjdata(model, frame)` returns a posed, forwarded `MjData`. Tutorials 5.1 and 5.5 use them instead of their own render loops ([#613]).
* **Inverse dynamics of motion clips** (`myosuite.biomechanics.inverse_dynamics`): `clip_kinematics` smooths a clip (optional zero-phase Butterworth, Winter's convention), projects the joint couplings and differentiates it twice on the configuration manifold (second order, quaternions included); `inverse_dynamics` returns the generalized forces `M qacc + qfrc_bias - qfrc_passive - external` per frame, as `mj_inverse` with constraints off. The first step of muscle-level analysis after scaling and IK.
* **Static optimization** (`myosuite.biomechanics.static_optimization`): muscle activations that reproduce a motion's inverse dynamics, minimising the sum of squared activations with MuJoCo's own force-length-velocity muscle model at each frame, reserve actuators on every dof (residuals on free joints) and the joint couplings' forces as free multipliers, as in OpenSim's static optimization. `StaticOptimizer` solves one frame at a time with a warm-started OSQP problem, so the same code runs on recorded clips and on a live stream (myoArm about 1 kHz, MyoFullBody 40-160 Hz on one CPU core). Each dof's reserve defaults to 0.005 of its peak actuator torque (`reserve_fraction`): 1-4 N m at MyoLeg's hip, knee and ankle, about 5 mN m at MyoHand's fingertips. On tutorial 3.3's former MyoHand trajectory, OpenSim's fixed 1 N m reserves carry 67 % of the joint torques and the scaled ones 26 %; smaller fractions leave that share at 25 % (a muscle is at full activation in a quarter of the frames), so it marks torques the hand's muscles cannot produce. `StaticOptimizer.config` holds the weights as solved.
* **Ground reactions without force plates:** `StaticOptimizationConfig(contact_forces=True)` adds contact forces at MuJoCo contacts with world-fixed bodies (floor, chair, table) within `contact_distance` to the static optimization, on MuJoCo's friction pyramid (pushing only, friction-limited), with a capacity that fades with the gap; residuals are then penalised. `StaticOptimizationResult.contact_force` gives the world-frame contact force on each body and `contact_qfrc` its generalized force. Standing MyoLeg: 99.9 % of body weight, evenly between the feet; a retargeted KIT walk on MyoFullBody shows the double-hump vertical force (1.32 / 0.77 / 1.25 body weights). `contact_distance` stays 1 cm: OpenSim's subject01 walk floats 8-10 cm above the floor on the unscaled MyoLeg, and lowering its root until the lowest foot touches the floor cuts the root residual from 1.02 to 0.11 body weights RMS (0.04 with 1 cm of penetration), while a 5 cm reach puts up to 0.15 body weights on feet 1.5 cm or more off the floor.
* **Per-frame activation bounds in static optimization:** `StaticOptimizer.solve(max_activation=..., min_activation=...)` bounds each actuator's activation for one frame within its own range, e.g. caps at `1 - MF` of a fatigued muscle (the load moves to synergists and then to the reserves) or the activations that activation dynamics can reach. The live shadow model that uses them lives in [M-Colley/myosuite-shadow](https://github.com/M-Colley/myosuite-shadow).
* **OpenSim motions on MyoSuite models** (`myosuite.biomechanics.opensim_motion`): `read_opensim_motion` reads `.mot` / `.sto` files (OpenSim and SIMM headers), and `opensim_motion_to_qpos` maps their coordinates onto a model's joints by name (gait2392's knee sign flipped, couplings projected) and the six pelvis coordinates onto the free root (body-fixed z-x-y rotations, Y-up ground into the Z-up world). On OpenSim's subject01 walk mapped onto MyoLeg, the pelvis axes stay within 2.8 deg (mean) of the ASIS and sacral markers.
* **Uncertainty bands for muscle estimates** (`myosuite.biomechanics.uncertainty`): `static_optimization_bands` repeats kinematics, inverse dynamics and static optimization on Monte Carlo samples of tracking noise, per-muscle strength and per-segment mass (log-normal, mean 1) and returns quantile bands of activations, forces, reserves, joint torques and contact forces next to the nominal solution; reserve, residual and contact weights stay the nominal model's in every sample. On the elbow, 90 % bands hold subjects drawn from the strength prior at the rate finite sampling predicts.
* **DynSyn muscle synergies for PPO** (He et al., ICML 2024, [arXiv:2407.11472](https://arxiv.org/abs/2407.11472)) as the method project [`training/dynsyn`](training/dynsyn) ([#572]): `python -m myosuite_dynsyn.groups` groups a task's muscles by how their lengths change together under random joint motion, and `python -m myosuite_dynsyn.train` trains the registered mjlab task with one action per group, optionally plus bounded per-muscle corrections that grow during training (`--max-amplitude`, `--start-steps`, `--ramp-steps`). Install it next to MyoSuite with `pip install "git+https://github.com/MyoHub/myosuite.git@v3.1.0#subdirectory=training/dynsyn"`. MyoSuite itself gets only the playback side: `myosuite.utils.action_map` (the `ActionMap` protocol, the `DynSyn` map, the CPU `ActionMapWrapper`, and `trained_action_map` / `load_policy` for checkpoints; no torch or mjlab at import) and the mjlab action term `ActionMapActionCfg` in `backends/mjlab/tasks/mdp/action_map.py`. Checkpoints record their map (`action_map` in their `infos`; `write_manifest(..., action_map=)` for `manifest.json`), so `scripts/eval_mjlab_policy.py` plays them on both backends without `training/dynsyn`. `load_rslrl_policy` refuses checkpoints that record a map unless `action_map_applied=True`; mjlab's own `play` and `train`, and `scripts/train_mjlab.py`, don't check and read them as per-muscle actions. No registered env changes.
* **Role-aware ChaseTag 1v1 teacher player.** `ChaseTagSteeredPair` walks `amathislab/mm-10m-2` on the existing 8-bin walk clips. Both agents look at each other; the chaser walks toward the opponent and the runner walks away. Headings turn off the ±6 m fence (and root XY is clamped) so walkers stay inside the arena ([#587]; `myosuite.integrations.musclemimic.steered_teacher`). Scored FBVs observation (546-d) is unchanged. `mm-10m-2` needs musclemimic_models 1.0.5.
* **ChaseTag teacher from a myoSuperMimic tracker** (`training/chasetag_teacher`, a self-contained training project): a tracker trained with `training/supermimic` on `myofullbody`, steered toward or away from the opponent by motion matching over KIT locomotion clips, and distilled by DAgger into a yaw-canonicalised 546→354 student whose ONNX takes the raw scored observation. `chasetag_teacher.directional` distils the same teacher into a directional walker on `myofullbody` (a 528-d observation with the commanded heading in the walker's yaw frame; `scripts/dagger_directional.py`) and exports a walker as a ChaseTag player (`export_chasetag_onnx`). No clips are shipped; the tutorials download the tracker, the walker and the student from the baselines repo.
* **`MYOSUITE_BASELINES_DIR`:** `download_baseline_file` returns `<folder>/<filename>` when that variable names a local folder laid out like the baselines repo and the file is there, instead of downloading it, e.g. to test baseline files before they are uploaded. Unset, nothing changes.
* **Baseline for the scored 1v1 game:** `onnx/chasetag_fbvs_baseline.onnx` in the `myohub/myosuite-3-baselines` Hugging Face repo (`myosuite.core.hf_io.download_baseline_file`) (546 -> 354; `docs/baseline_checkpoints.md`).
* **Configurable fatigue rest threshold:** `CumulativeFatigue`, `TorchFatigueState` and `TorchFatigueState.from_mj_model` take `rest_threshold=` (and `set_RestThreshold`), the command at or below which 3CC-r applies the rest-recovery multiplier `r`. With noisy excitations estimated from body tracking, a threshold above the noise floor lets a relaxed muscle rest. It must lie in `[0, 1)`; the default stays `FATIGUE_REST_THRESHOLD = 0.01`, so every registered env is unchanged. The experimental JAX step keeps 0.01.
* **Fatigue on a subset of muscles:** `CumulativeFatigue`, `TorchFatigueState.from_mj_model` and `FatigueWrapper` take `muscles=` (actuator names or ids). Only those muscles fatigue, with their usual per-group F/R/r; the other excitations pass unchanged. A non-muscle actuator raises `ValueError`. The default (`None`, every muscle in model order) behaves as before. mjlab twins follow the CPU wrapper through the new `MyoActionCfg.fatigue_muscles`.
* **`myoFullBodyWaypoint-v0`: ordered waypoints for the MyoFullBody, on the CPU and on mjlab.** A random 4-waypoint
  route is drawn at every reset; the reward pays progress toward the active waypoint, +1 per arrival and -10 on a fall
  (so ending early never pays); the observation has no world `x, y` and gives the next waypoints in the heading frame.
  `myosuite.envs.waypoint.WaypointEnv` takes any scene (`model_recipe`/`model_path` plus an `MjSpec` `edit_fn`, or a
  compiled model) and a typed `WaypointTaskCfg`; the goal terms (`myosuite.terms.waypoint`) are shared with the twin.
  Instances are customized through `EnvConfig.task_kwargs` on the CPU and on mjlab without registering course ids
  (XML scenes replace the default recipe; seeded construction is supported). Resets, also the twin's, start with the
  knee mechanism on its joint couplings, and the waypoint reference planner projects its frames the same way.
  The `musclemimic_fullbody` recipe now builds through `build_from_recipe` (its spec carries the CPU timestep).
* **Terrain tracking in MuscleMimic**, credited to TERRA-4B (`myosuite.integrations.musclemimic`): the TERRA actor, its observation (heightmap, reference
  goal) and NumPy inference, plus a planner that walks a clip along waypoints. Tutorial 4.4 drives TERRA through a
  programmatic obstacle course.

* **Checkpoint manifests record the `musclemimic_models` release** for envs whose body comes from that package (MuscleMimic, full-body directional locomotion, full-body waypoints). Releases differ in physics but not in the env contract, so the contract hash cannot tell them apart; `checkpoint_models_version()` now reads the release from a local checkpoint's `manifest.json`, and `download_baseline_file` fetches the folder's manifest with the file. Manifests without the field, and code that ignores it, behave as before.
* **Newton compatibility probes ([#531]):** an informational CI workflow (`.github/workflows/newton-probe.yml`, on release pull requests and by hand) converts the reference models with Newton (`.github/newton_probe/newton_compat_probe.py`) and compares matched CPU/CUDA trajectories with MuJoCo (`newton_dynamics_probe.py`), with source identity maps, mutation checks and versioned reports; results in `docs/source/newton_validation.rst`. The trajectory probe gives `SolverMuJoCo` each reference model's integrator and maps the DoFs of joints Newton merges (Newton main, 1.8.0rc1) back to their source joints by name and DoF order. With [Newton PR 5029](https://github.com/newton-physics/newton/pull/5029) and [Newton PR 5030](https://github.com/newton-physics/newton/pull/5030), on Newton main, all twelve authored/normalized cases convert with every muscle and length range; the default changes for masses, options, contacts and margins remain in [Newton PR 4903](https://github.com/newton-physics/newton/pull/4903), and strict name/force comparisons and several trajectory cases still fail ([Newton issue 4904](https://github.com/newton-physics/newton/issues/4904), [MuJoCo-Warp issue 1835](https://github.com/google-deepmind/mujoco_warp/issues/1835), [#563]). Newton remains outside the supported CPU and mjlab backends.

### Changed

* **The 3CC-r fatigue model moves to `myo_sim` (`myo-sim==0.2.5`, [#652]).** Fatigue extends the muscle dynamics, so it now lives with the models, next to the joint couplings: `myo_sim.physics` holds `fatigue` (`CumulativeFatigue`, `TorchFatigueState`, `three_cc_r_step`, `MUSCLE_FATIGUE_PARAMS`), `fatigue_jax`, `muscle_groups` and `joint_coupling`. `myosuite.physics.fatigue`, `myosuite.physics.fatigue_jax`, `myosuite.core.muscle_conditions` and `myosuite.core.muscle_groups` re-export them, so imports keep working, and NumPy, eager torch and JAX results are bit-identical. New with it: on CUDA, `TorchFatigueState` fuses its step into one kernel with `torch.compile` (`torch_three_cc_r_step`; switch `MYOSUITE_FATIGUE_COMPILE` or `MYO_SIM_FATIGUE_COMPILE`, eager fallback where compiling fails); compiled and eager steps agree to float32 round-off. Sarcopenia stays in `muscle_conditions`.
* **`myoChallengeChaseTagFBVs-v0` loads its gait clip only when a shaping weight is nonzero.** The steered config's gait/steering term (`w_gait_jpos`, `w_gait_jvel`, `w_steering`) downloaded its reference clip from a gated Hugging Face dataset on the first step, even with all three weights at 0, where the term adds nothing. It now skips the term and the download then, so the game runs without that dataset when built with `task_config=ChaseTagVsFullbodySteeredTaskConfig(w_gait_jpos=0.0, w_gait_jvel=0.0, w_steering=0.0)`. The registered defaults, observations and score are unchanged.
* **Tutorial 5.4 on `myofullbody` with a myoSuperMimic walker ([#663]).** It no longer behaviour-clones MuscleMimic's `mm-10m-2` on the `musclemimic_models` body (`myoFullBodyDirectional-v0`): it distils the steered myoSuperMimic teacher of `training/chasetag_teacher` (trained on MuscleMimic's 972 KIT training clips retargeted onto `myofullbody`) into a directional walker by DAgger, evaluates it with the tutorial's protocol (8 headings × 10 seeds × 200 steps) and renders it. The walker's 528-d observation keeps the old slots but gives the heading in the walker's yaw frame, so the earlier walkers (`policy_bc_best.pt`, `policy_heading_table.pt`) do not load. Training the walker needs the retargeted KIT clips (from your own AMASS download with `scripts/mimic/retarget_amass.py`); without them the tutorial evaluates the published walker.
* **Inverse kinematics moved to `myosuite.biomechanics.inverse_kinematics`**, next to the other biomechanics tools in `myosuite/biomechanics/` (NumPy, SciPy and MuJoCo only). `myosuite.physics.inverse_kinematics` re-exports it.
* **Baseline downloads try the patch-release tag, then the minor-release tag, then `main`** (`v3.1.0`, `v3.1`, `main` for this release), so a patch release can ship changed baselines without changing those of earlier releases. `download_baseline_file` and `download_baseline_checkpoint` treat a file that is missing from a tag like a missing tag, so baselines added after a release's tag (such as the ChaseTag ONNX) download without pinning a revision.
* **`mujoco<4`, `mujoco-warp<4` and `mujoco-mjx<4`.** MuJoCo 4 changes how spatial tendons use side sites, which moves some muscle paths in the models, so this release stays on MuJoCo 3. The `[mjx]` extra caps `mujoco-mjx` as well: `mujoco-mjx` 4.0 depends on `mujoco-core` 4.0, which installs its `mujoco` module over MuJoCo 3's, and `mujoco.mjx` then fails to import.
* **The `[mjx]` extra no longer installs `playground`.** `playground` 1.0 (2026-11-06) is a rewrite on PyTorch, `reaf-sim` and MuJoCo Warp with no JAX/MJX API, and its JAX line stays at 0.2.0. The MJX backend now carries the few pieces of 0.x it used: `State`, the substep loop and the brax auto-reset wrapper. So it works with `playground` 0.x, 1.0 or none installed.
  - Import `wrap_for_brax_training` and `State` from `myosuite.envs.myo.backends.mjx.brax_env` instead of `mujoco_playground`. The module carries playground's Apache-2.0 notice. Rollouts through it are bit-identical to 0.2.0's.
  - `[mjx]` lists `warp-lang>=1.11` (for `mjx_impl="warp"`) itself, which `playground` 0.2.0 used to bring.
* **`motorFinger*` motor gears come from `myo_sim` 0.2.4.** `myo-sim` moves to 0.2.4, whose `motorfinger_v0.xml` has gears of 160/80/80/160/160 (`extn`, `adabR`, `adabL`, `mflx`, `dflx`). The `motor_finger` recipe loads that XML as it is and no longer scales it, so the four `motorFinger*` envs go from 80/20/20/40/40 to these gears. Their dynamics change while observations, actions and control step stay the same; checkpoints trained on the earlier gears no longer apply (`docs/baseline_checkpoints.md`).
* **ChaseTag 1v1 (`myoChallengeChaseTagFBVs-v0`) win conditions.** Tag (planar pelvis distance ≤ 0.5 m) or a pursuer fall ends the episode; timeout with no tag is a runner win. A runner fall does not stop play — the pursuer can still tag the body on the ground. Boxing/fencing still end on any fall. P1 ChaseTag is unchanged.
* **Dependency floors.** `filelock` is at least 4.2.5 on Python 3.11 and newer, and stays on 3.25.2 for Python 3.10 (4.x requires 3.11, and later 3.x releases add advisories). `certifi`, `gitpython`, `msgpack`, `setuptools`, and `black` move to releases that clear current advisories. Pillow stays `>=10.1.0,<13`: 13.0.0 is the first release that clears the image advisories, and current gradio still requires `pillow<13`.
* **mjlab PPO defaults of the muscle tasks bound the action std ([#566]).**
  - The runner configs build their Gaussian policy from the new `muscle_gaussian_distribution_cfg()` (`tasks/rl.py`),
    which keeps the std in `std_range=(0.05, 1.0)` with `ProjectedGaussianDistribution` (`tasks/distribution.py`).
    It projects the std parameter onto the range before every forward pass. Unlike rsl_rl's own `std_range` clamp,
    which has no gradient at or beyond a bound, this keeps the std trainable at the bounds. The checkpoint key
    (`distribution.std_param`) is unchanged, and `init_std` must lie strictly inside the range.
  - These configs are `myo_ppo_runner_cfg` (pose, reach, leg, torso, and the motor-driven `motorFinger*` tasks, whose
    actions are clipped to [-1, 1] before the linear map to `ctrlrange`), `default_mimic_clip_on_policy_runner_cfg`
    (MuscleMimic, and the SAR tasks of tutorial 5.5 that register with it), ChaseTag FBP2, table tennis and the elbow
    benchmark config.
  - MuscleMimic (with those SAR tasks), ChaseTag, table tennis and the elbow config also start at std 0.5 (was 1.0)
    and use an entropy bonus of 0.001 (was 0.01), the values pose and reach already used (`MUSCLE_ENTROPY_COEF`).
  - Pose, reach, leg, torso and `motorFinger*` training changes too, since their std was unbounded before. In a
    `myoElbowPose1D6MRandom-v0` run without the bound, the smallest std fell below 0.05 after 220 iterations, with the
    return already flat, so longer runs now train partly at the floor.
  - Why: once a control saturates, its return no longer depends on its std, and the entropy bonus is the only
    systematic gradient left on it. Adam normalizes the gradient's scale, so the std rises by up to the learning rate
    per update. The noise of PPO's surrogate gradient makes the rise smaller: in a simulation of saturated muscles at
    the MuscleMimic minibatch size (6144 samples), 0.49 of the learning rate with entropy 0.01 and 0.06 with 0.001. A
    2B-step `myoMimicFullbody-v0` run (entropy 0.01) ended at std 14, with 99 % of controls saturated. The bound
    limits this drift; it does not by itself prevent saturated (bang-bang) controls.
  - Training defaults only. Observations, actions and dynamics are unchanged, and published checkpoints load and
    evaluate as before. `load_rslrl_policy` (`eval_mjlab_policy.py --stochastic`) clamps the std to the run's
    `std_range` when its `params/agent.yaml` gives one, as in training. Retraining with the new defaults can give
    different policies (`docs/baseline_checkpoints.md`).
  - The MuscleMimic config's docstring now describes its actual settings.

* **Fatigue groups and parameters for every muscle of the bundled models.**
  - `_muscle_group` now also strips MuscleMimic's `_left` side suffix, the `a0_`/`a1_` agent prefix of two-agent
    scenes and an `R:`/`L:` side prefix. Before, the MuscleMimic left arm (32 muscles, 63 with fingers) and all 708
    muscles of `myoChallengeChaseTagFBVs-v0` fell back to `Default`, so the two arms fatigued differently.
  - New rows, each cited in `MUSCLE_FATIGUE_PARAMS` and `docs/source/fatigue_validation.rst`: `Trunk` for the 108
    lumbar and abdominal muscles of MyoTorso and the MuscleMimic torso (Frey-Law et al. 2012 trunk fit),
    `Thigh-Hamstring` (Frey-Law et al. 2012 knee fit with r = 15 of Looft et al. 2018; no knee-flexor fit is
    published) and `Hip` (the general fit, now explicit: no hip fit is published, Yang et al. 2025).
  - Regrouped: the forearm rotators `SUP`, `PT`, `PQ` (were elbow extensor, elbow flexor, wrist flexor) use the
    joint-level `Elbow` row; `APL` is a wrist extensor (was flexor); the rotator cuff is labelled as rotators (no
    numeric change).
  - Changes the fatigue dynamics of `myoFati*` envs with torso, hamstring, forearm-rotator or `APL` muscles: torso,
    table tennis, soccer, full-body ChaseTag, leg walk/stand, arm reach, bimanual, relocate and the hand envs
    (`docs/baseline_checkpoints.md`).
* **Full-body ChaseTag uses only myo_sim's `myofullbody`.** `myoChallengeChaseTagFBVs-v0` and `myoChallengeChaseTagFBP2-v0` (and its variants) build the released body and no longer use `musclemimic_models`, whichever version is installed. Joints, muscles, observations and actions keep their order and size, but the dynamics change (passive joint parameters and equalities differ), so policies trained on the MuscleMimic body should be re-evaluated. FBVs starts from the model's `qpos0`. Its reward still reads one reference clip from the `amathislab/musclemimic-retargeted` dataset. Checkpoint manifests of these envs no longer record a `musclemimic_models` release.
* **Full-body ChaseTag lasts 10 s instead of 20 s** (`myoChallengeChaseTagFBVs-v0`, `myoChallengeChaseTagFBP2-v0` and its variants; 1000 control steps). Scores rescale with the limit: a tag after 3 s scores 0.70 instead of 0.85. The myoLeg ChaseTag envs stay at 20 s.
* `myoLegDirectionalForward-v0` and `myoLegDirectionalBackward-v0` swapped names. The leg model faces `-y`, so the
  old "forward" task (`heading_dir=(0, 1)`, 1.2 m/s) trained walking backwards and the old "backward" task
  (`heading_dir=(0, -1)`, 1.0 m/s) walking forwards. Forward is now `(0, -1)` at 1.0 m/s and Backward `(0, 1)` at
  1.2 m/s; the baseline checkpoints moved with their task definitions (`docs/baseline_checkpoints.md`).
  `myoLegDirectionalRandom-v0` is unchanged.

### Fixed

* Require patched Pillow >=13.0.0 and filelock >=4.2.5 on Python >=3.11,
  including pip installs, and refresh the dependency lock and waypoint tutorial
  Pillow pin. Python 3.10 retains known advisories because the fixed upstream
  releases require Python >=3.11; see the installation guide.

* **mjlab waypoint resets preserve the initial route distance.** Clearing the previous step's state no longer zeros the new route's distance through an aliased tensor, preventing a spurious negative progress reward after reset.

* **`myoFingerReachRandom-v0` and `motorFingerReachRandom-v0` targets on MuJoCo 3.12 and newer.** The table of reachable targets checked joint types with a comparison that is always false from MuJoCo 3.12, so no joint was sampled and every target sat at the fingertip's start. Both envs, on the CPU and in mjlab, now sample the full table on every version.
* **MuscleMimic checkpoints load on JAX ≥ 0.10.** `load_local_policy_artifacts` restored the Orbax `train_state` without a target, so Orbax rebuilt each array's sharding from the device name saved in the checkpoint (`TFRT_CPU_0` for `amathislab/mm-10m-2`), which JAX 0.10 renamed to `cpu:0`. Every MuscleMimic policy load (tutorials 5.1, 5.4 and 5.5, `myosuite-musclemimic-fullbody-eval`, `export_onnx --framework orbax`) failed with `Device TFRT_CPU_0 was not found in jax.local_devices()`. It now restores against the checkpoint's own metadata placed on the CPU device ([#614]).
* **Motion clips load without pickle:** `load_motion_clip`, the CPU Mimic clip env and the full-body observation adapter open `.npz` files with `allow_pickle=False` (unpickling a downloaded file can run code). Names stored as bytes now read as text instead of `"b'name'"`, and a pickled name array is refused with instructions for re-saving it. SAR synergy metadata is written as strings, and older folders still load ([#522]).
* **Pen twirl shows success on the target pen:** `myoHandPenTwirlFixed-v0` / `myoHandPenTwirlRandom-v0` add a `target_ball` site on the target pen that turns green while the task is solved and red otherwise, as in die reorientation. The yellow `eps_ball` (the pen's position goal and drop radius) moves to the hidden site group 4, so it no longer covers the pen being twirled ([#136]). Observations, rewards and dynamics are unchanged; the model gains one site.
* **Resampled terrain is drawn in every renderer:** the rough/hilly/stairs leg walks, ChaseTag and RunTrack upload the terrain heightfield to the live renderers after each reset (`MyoGymnasiumEnv._upload_hfield_to_renderers`). Render contexts copy heightfields when they are created, so the `mj_render()` window, `render()` frames and cached offscreen videos showed the first episode's terrain while the physics used the new one ([#307]). Observations and dynamics are unchanged.
* Fixed initial fatigue arrays retain their requested values across CPU episodes. `CumulativeFatigue.reset` copies `fatigue_reset_vec` into owned state. Stepping previously mutated writable NumPy arrays supplied by callers and failed on read-only arrays.
* **`make_env(..., backend="mjx")` builds MyoSuite's MJX envs.** It loaded them from `mujoco_playground.registry`, which only knows playground's own envs, and `register_task(..., backends={"mjx"})` called `registry.register_environment`, which no playground release has. With the real package, both failed (`Env ... not found`, `AttributeError`). MyoSuite's registry now keeps the MJX twins of `register_task`, and `make_env` builds them or the `Mjx*-v0` envs.
* **`scripts/train_mjlab.py --help` works when piped or redirected on Windows:** such a stdout uses the ANSI code page (e.g. cp1252), which cannot encode the `→` that the help prints from mjlab's docstrings, so the script exited with `UnicodeEncodeError`. Characters the stream cannot encode are now escaped (`\u2192`), as Python already does on stderr. Output that encoded before is unchanged.
* **Parallel env builds on Windows share the generated model XMLs safely:** processes that build envs at once with an empty temp dir (SB3 `SubprocVecEnv` workers on first use, `pytest -n`) could fail with `PermissionError: [WinError 5]` while writing a patched model XML, or MuJoCo could read it as an empty file. A patched XML another process already wrote is now kept instead of replaced, and Windows' brief refusals are retried (`asset_path_resolver.write_atomic`). `materialize_recipe_xml`, which writes the mjlab and MJX hand model, writes atomically too, and its default file is named by its content (`<tempdir>/myosuite_recipes/<name>_<digest>.xml`). Models, observations and dynamics are unchanged.
* **Long fatigue steps recover instead of fatiguing: the 3CC-r step is exact for any `dt`.** `CumulativeFatigue.compute_act`, `TorchFatigueState.step` and the JAX `cumulative_fatigue_step` share one closed-form step (`muscle_conditions.three_cc_r_step`). A single explicit step held the start-of-step `MA` for the whole interval, so a long rest passed in one call kept fatiguing the muscle: one 300 s rest step after a 60 s hold at 40 % raised the elbow `MF` from 0.24 to 0.74 instead of lowering it to 0.01. Steps above `1 / F` (about 90 s) also inverted the compartment bounds. The new step integrates `MA` over the step (fatigue accrues with its time integral, recovery decays exponentially) and splits the step where the controller switches regime, at the cost of a few explicit steps whatever the `dt`. `MR` is now `1 - MA - MF`. The registered `myoFati*` envs change slightly at every control step (`MA` and `MF` by up to about 4e-4 per step), so their fatigue trajectories are not bit-identical to earlier builds.
* **MuscleMimic resets start with the knee mechanism on its joint couplings.** Each knee drives the tibia translations and rotations and the patella through `mjEQ_JOINT` polynomials, and the patella polynomials have constant terms, so `qpos0` and the model keyframe leave the patella up to 5.2 cm off its coupling. `myoMimicFullbody-v0` reset there, and MuJoCo pulled the patella back over the first 0.3 s; until then `actuator_moment` described a pose the knee cannot reach (rectus femoris -3.2 mm about the knee instead of +50.3 mm). `MyoGymnasiumEnv.reset` now puts every coupled joint on its polynomial, with its velocity along the coupling, before `mj_forward` (`myosuite.physics.joint_coupling`, for NumPy and Torch). This changes the reset state of `myoMimicFullbody-v0` and `myoFullBodyDirectional-v0`; `myoMimicBimanual-v0` was already on its couplings. The mjlab tasks reset the same way: the MuscleMimic keyframe and RSI clip frames (also of the SAR and directional SAR tasks). `MuscleMimicClipEnvV0` projects its clip frames too. Clip starts were further off: the retargeted clips of `amathislab/musclemimic-retargeted` (the directional env's and the `walking_medium06` baseline's) keep the `musclemimic_models` 1.0.5 sign of two left-knee couplings, so on the default 1.0.6 their `knee_angle_rotation3_l` started up to 0.5 rad off; the clip references in observations and rewards are unchanged. The leg envs follow in the next entry; the MyoChallenge envs are unchanged. The observation, action and reward definitions are unchanged; see `docs/baseline_checkpoints.md`.
* **Leg resets start with the knee mechanism on its joint couplings.** The leg model also drives each knee's tibia translations and rotations and its patella from the knee angle, but walk keyframes 2 and 3 set the coupled joints of both knees to the values of a 0.46 rad knee angle while the knees are at 1.23 and 0.09 rad. `myoLegWalk-v0` and the rough, hilly and stairs walks therefore started with the bent knee's patella rotation 0.74 rad off its coupling, and moving 3.6 rad/s off it. The reset noise of `myoLegStandRandom-v0` moved the coupled joints too (up to 0.18 rad), and keyframe 0 of the directional walks is 3.5e-5 off. `LegWalkEnvV0`, `LegTerrainEnvV0`, `LegReachEnvV0` (before it places its targets) and `ModularTaskEnv` now project with `MyoGymnasiumEnv._project_joint_couplings` before `mj_forward`. Their mjlab twins project in `reset_to_cpu_state`, which now takes the CPU model's couplings (`couplings=CompiledModelInfo.couplings`). This changes the start state of these ids and of their `myoFati`/`myoSarc` variants, and the parity baselines of `myoLegWalk-v0` and `myoLegRoughTerrainWalk-v0` are regenerated. `test_joint_coupling.py` now checks MuJoCo's equality residuals after `reset` for every registered env, with the MyoChallenge envs as expected failures, and `test_mjlab_cpu_twins.py` checks the twins. The observation, action and reward definitions are unchanged, but the published `myoLegWalk-v0` checkpoint, trained from the old start, falls from the new one; see `docs/baseline_checkpoints.md`.

[#136]: https://github.com/MyoHub/myosuite/issues/136
[#307]: https://github.com/MyoHub/myosuite/issues/307
[#522]: https://github.com/MyoHub/myosuite/pull/522
[#531]: https://github.com/MyoHub/myosuite/pull/531
[#540]: https://github.com/MyoHub/myosuite/pull/540
[#563]: https://github.com/MyoHub/myosuite/issues/563
[#566]: https://github.com/MyoHub/myosuite/issues/566
[#572]: https://github.com/MyoHub/myosuite/pull/572
[#587]: https://github.com/MyoHub/myosuite/pull/587
[#588]: https://github.com/MyoHub/myosuite/pull/588
[#607]: https://github.com/MyoHub/myosuite/pull/607
[#613]: https://github.com/MyoHub/myosuite/pull/613
[#614]: https://github.com/MyoHub/myosuite/pull/614
[#616]: https://github.com/MyoHub/myosuite/pull/616
[#617]: https://github.com/MyoHub/myosuite/pull/617
[#652]: https://github.com/MyoHub/myosuite/pull/652
[#663]: https://github.com/MyoHub/myosuite/pull/663

## [3.0.0] - 2026-10-07

Changes since the last official release, **v2.12.2** (2026-05-06). `git log v2.12.2..v3.0.0` has the
full commit list.

### Highlights

* **One task, three execution paths, enabling massive GPU parallelization and training speed-ups.** The same `env_id` runs on the **CPU** (Gymnasium: playback, debugging, Stable-Baselines3), on **mjlab** (MuJoCo Warp + RSL-RL: thousands of parallel environments on one GPU) and on an **experimental MJX** (JAX) path. Training on the GPU is the big speed-up of this release: one RTX 5090 steps 20,000-38,000 muscle-driven environments per second (full-body MuscleMimic with 354 muscles, 1024 envs: 19.8k steps/s; the 2-billion-step MuscleMimic run finished in about 30 hours), where one CPU thread steps the much smaller hand, leg and arm tasks at about 1,000 steps/s (measured: 1.4k hand reorient, 1.3k leg walk, 0.8k arm reach). CPU and mjlab share the observation, action and timing contract, so a policy trained on the GPU can be replayed on the CPU.
* **Trained baseline policies.** Ready-to-use policies for 36 environments (pose, reach, leg walking, torso and the MuscleMimic full body) with evaluation videos on Hugging Face (`myohub/myosuite-3-baselines`), downloaded automatically by the tutorials and `eval_mjlab_policy.py` and loadable on both the CPU and mjlab backends. Success rates are listed in `docs/baseline_checkpoints.md`. Each checkpoint folder carries a `manifest.json` with a hash of the env contract (observation and action shapes, control step): MyoSuite warns when a downloaded policy no longer matches its env, and downloads the checkpoints of the repo tag that matches your release (`v3.0`, ...), falling back to `main`.
* **MuscleMimic support.** Full-body and bimanual MuscleMimic environments
  (`myoMimicFullbody-v0`, `myoMuscleMimicFullbody-v0`, `myoMimicBimanual-v0`,
  `myoMuscleMimicBimanual-v0`, `myoFullBodyDirectional-v0`), loaders for the MuscleMimic
  checkpoints and retargeted motion datasets from Hugging Face, the `myosuite-musclemimic-fullbody-eval`
  tool, and tutorials 5.1–5.5 (load a policy, train on CPU/JAX and with mjlab, directional
  locomotion, SAR).
* **Modular task framework.** A new task needs a `TaskSpec`/`EnvSpec`, term functions and a
  `ModelBuilder` recipe, without subclassing an environment class. Term functions (observation, reward,
  action) are backend-agnostic; `ModelBuilder` composes models from fragments, recipes and pre-built
  `MjSpec` fragments; a data-driven `TaskConfig` environment covers simple tasks.
* **mjlab twins of the basic suite (118 env ids).** Pose, reach (hand, finger, arm, elbow, motor finger),
  hand numeral poses, torso (incl. exosuit) and leg tasks (walk, directional, stand, terrain), each
  with sarcopenia, fatigue and reafferentation variants where the CPU env has them. Twins are built from
  the CPU registration and covered by step-parity tests.
* **Training and evaluation tooling.** Shared PPO defaults for muscle tasks, an `Episode_Metrics/success`
  metric on every twin, `train_mjlab.py` that stops early once the deterministic policy succeeds,
  `eval_mjlab_policy.py` (success rate, return, grid videos on both backends), and ready-made
  policies with evaluation videos on Hugging Face (`myohub/myosuite-3-baselines`).
* **`myo_sim` as a pip package** (replacing the git submodule); models are composed from it and the
  hand, arm and leg orientations were re-calibrated.
* **Muscle conditions.** Muscle-group- and sex-specific fatigue parameters from the literature, a torch
  fatigue model with CPU parity, episode-persistent and resumable fatigue states, spec-level sarcopenia
  and reafferentation.
* **Muscle conditions as wrappers, one entry point.** Motor noise, fatigue, reafferentation and sarcopenia are
  wrappers instead of env kwargs, and `make_env(EnvConfig(env_id, features=...))` builds the CPU env or the mjlab
  twin with the same features, episode length and control step. `from myosuite import make_env` is the documented
  way to build an env (`gym.make` still works).
* **The full MyoChallenge suite as Gymnasium environments** (21 ids): Baoding, Bimanual, ChaseTag
  (P1, P2, P2eval, full-body P2, 1v1 full-body), Die Reorient, OSL run, Relocate, Soccer and Table
  Tennis, with mjlab versions of the ChaseTag full-body and Table Tennis tasks.
* **Tutorials and documentation.** 20 notebooks in five numbered tracks (basics, training,
  analysis, musculoskeletal modelling, MuscleMimic) with companion files in `tutorials/files/X.Y/`;
  documentation by audience, an environment reference, backend-parity and baselines pages, and a
  developer wiki.
* **Installation.** `uv` installation and CI, Python 3.10–3.14, MuJoCo 3.7 or newer (no official floor, but older versions are not maintained).

### Added

* **Modular framework:** `TaskSpec`/`EnvSpec` registry, `ModelBuilder` (`attach_fragment`, `attach_spec`, recipes, `myo_sim` compose pipeline), shared term functions and data-driven `TaskConfig` environments ([#406]).
* **MJX backend** (experimental) with env classes for pose, reach, walk and mimic tasks ([#354]).
* **mjlab backend and tasks:** pose, reach, torso exosuit, leg (stand, terrain, walk, directional) and Table Tennis twins; `Episode_Metrics/success` on every twin; shared PPO defaults; vectorized Table Tennis contact detection ([#406]).
* **MyoChallenge suite** as Gymnasium envs: P1 envs, leg-directional and 1v1 ChaseTag, full-body ChaseTag baselines ([#406], [#101]).
* **MuscleMimic:** full-body and bimanual envs, checkpoint and motion loaders, tutorials 5.1-5.5; multi-clip training (`register_mimic_mjlab_tasks_with_clip` takes several clips); reusable full-body viewer camera `mimic_viewer_cfg` ([#406], [#436], [#475]).
* **Training and evaluation tools:** `eval_mjlab_policy.py` (CPU/mjlab rollouts, grid videos, `--stochastic`), `train_mjlab.py` early stop on success, default-policy checkpoints and videos on Hugging Face (`myohub/myosuite-3-baselines`) ([#406], [#478]).
* **SAR synergies re-extracted on the current envs** and installed in `tutorials/files/2.3/SAR_pretrained/`; SAR-RL and RL-E2E reach the same success on locomotion, and SAR is not consistently ahead on manipulation (2 of 6 seeds).
* **MuscleMimic baseline:** a single-clip walking policy (2B steps; 86% of episodes reach the clip end) on Hugging Face, see `docs/baseline_checkpoints.md`.
* **Fatigue:** muscle-group- and sex-specific fatigue parameters from the literature (Rakshit et al. 2021; Frey-Law et al. 2012), episode-persistent and resumable states, torch 3CC-r parity with the CPU model ([#406], [#421], [#491]).
* **Targets:** `GoalSpec(target_type="site_positions")` samples per-episode targets from per-site ranges on CPU and MJX (mjlab helper `site_position_command_cfg`); `MotionClip` carries optional per-frame `weights` (#410).
* **Muscle-command wrappers:** `MotorNoiseWrapper` (signal-dependent + constant Gaussian noise on muscle excitations, `MotorNoiseCfg.van_beers_2004()`), `FatigueWrapper`, `ReafferentationWrapper` and `SarcopeniaWrapper`; each installs a stage of the env's action pipeline, run by priority (`map -> noise -> fatigue -> reroute`), also on the mjlab twins; `ExcitationStageWrapper` adds portable custom stages (CPU env and mjlab twin) and `CtrlStageWrapper` env-aware CPU ones; they run after the built-in stages in installation order, or at an explicit `order` to insert one earlier (two equal explicit orders raise a `StageOrderWarning`) ([#488], [#502], [#505]).
* **`make_env(EnvConfig(...))`:** one call builds an env on the CPU or on the mjlab twin with the same `features` (muscle-command wrappers, built with `wrapper_spec`), `max_episode_steps` and `num_envs`; the old `EnvConfig` fields (`model`, `scene`, `backend` timing) and `TaskConfig.to_env_config` are removed, as was the unused `config=` argument of `register_env`. `EnvConfig.features` takes wrapper classes, `(class, kwargs)` pairs or specs. `ctrl_dt` is the single timing knob (substeps and decimation follow from it; the `ModularTaskEnv` ids refuse it). The leg-directional twins take features and `ctrl_dt` like the CPU env ([#508]). `TaskConfig` no longer carries features: `muscle_fatigue`, `ActuatorGroupSpec.condition` / `.noise` and `TaskConfig.fatigue_enabled` are removed (use the wrappers; `VariantSpec(features=...)` registers them; `ModularTaskEnv` runs the stages, so the Sarc/Fati TaskConfig ids behave as before, but its additive action noise is replaced by `MotorNoiseWrapper`). A plain `make_env(env_id, backend=..., **kwargs)` works as before. The docs, tutorials, scripts and tests use `make_env` instead of `gym.make` ([#506]).
* **References and citations:** a References page, `CITATION.cff` and citations for the MuscleMimic motion data (AMASS, KIT, GMR, KINESIS) ([#504]).
* **Tutorials and docs:** numbered tracks with companion files in `tutorials/files/X.Y/`, SAR tutorials and pretrained pickles, a fatigue tutorial, quickstarts, environment reference, backend-parity and baselines pages ([#406], [#454], [#455]).

### Changed

* `myo_sim` is a pip package (was a git submodule); hand, arm and torso tasks use the composed models; pinned to 0.2.3 ([#406], [#408]).
* **Thumb CMC joints in `myo_sim` >= 0.2.0:** the two thumb joints exchange name and range (the first CMC joint is `cmc_flexion` with range -0.78 to 0.7, it was `cmc_abduction` with -0.5 to 0.78). This affects the composed hand of the hand pose, reach and reorient tasks and Relocate; `myoHandKeyTurn*`, `myoHandObjHold*` and `myoHandPenTwirl*` keep the legacy order. The published hand baselines were trained and re-evaluated on the new order.
* Basic-suite reward terms run on numpy, JAX and torch ([#406]); Python 3.10-3.14, MuJoCo 3.7 or newer ([#406]).
* **Observations are no longer clipped:** every env declares a float32 `Box(-inf, inf)` (43 envs saturated at ±10). One step contract for every CPU env: float32 observations, validated reward dict, `info` carries the reward components ([#444]).
* **Observations and rewards read the current state:** `step()` runs `mj_forward`, and the mjlab twins refresh with a full forward before rewards and terminations; 53 envs had observed one-substep-old values. Trajectories are bit-identical except OslRun ([#444]).
* **Joint velocities are observed as `qvel * ctrl_dt` on every backend**; the directional-leg twin declares the real 5 ms step ([#437], [#449]). `ElbowPoseTask` also observes the pose error (8 to 9 values) ([#433]).
* **Leg walk actions are `[0, 1]` activations.** `myoLegWalk-v0` and its variants (CPU and mjlab) clip the action to `[0, 1]` and use it as the muscle control; in 2.x the action was in `[-1, 1]` and went through a sigmoid (0 gave 7.6%, +1 gave 92.4%). 2.x walking policies therefore have their negative outputs clipped to 0 and need retraining or a mapping.
* **`motorFinger*` envs use motors with four times the stock gear**, so the pose and fixed-reach tasks are learnable ([#451]).
* **Random finger-reach tasks sample targets the fingertip can reach** (`ReachEnvV0(target_sampling="workspace")`), instead of a box of which only about 55% lies in the workspace ([#452]).
* **`myoArmReachRandom-v0` and `myoHandReachRandom-v0` no longer start episodes beyond `far_th`:** 16.5% (arm) and 97% (hand) of the resets used to end at step 2. `far_th` is now 1.3 (arm) and 0.075 (hand), also for the variants, the mjlab twins and MJX. The published arm policy rises from 67.0% to 76.5% deterministic success; the hand policy is unaffected ([#494], [#496], [#497]).
* **Unknown `obs_keys` raise** a `KeyError` listing the available keys (CPU envs and mjlab pose/reach/stand/walk twins; they were silently dropped), and SAR reorient honours `obs_keys`. The Relocate ids observe every hand joint (`hand_qpos` missed `md5_flexion_r`; P1 156 to 157 values), and `hand_qpos_corrected` is available again ([#477]).
* **`myoChallengeChaseTagFBP2-v0` is one task on both backends** (537-d `chasetag_obs`, 0.01 s control step, CPU rewards on mjlab) ([#456]).
* **CPU `myoMimicBimanual-v0` and `myoMimicFullbody-v0` are the CPU half of their mjlab twins:** observation `[qpos, qvel * ctrl_dt, act, site position, target, target - position]` (199 / 684 values), `exp(-2 * mean site error)` reward on both backends. CPU policies trained on these ids need retraining ([#475]).
* **mjlab physics options follow the CPU models** for TableTennis and MuscleMimic ([#457]); **mjlab TableTennis** simulates the CPU scene with once-per-step scoring and per-env randomization ([#458]).
* **MuscleMimic bridge builds its observation on the sim device** (`TorchFullbodyObsAdapter`): 20-80x faster, float32, not bit-identical to the CPU builder (agrees to about 1e-6); `obs_backend="cpu"` keeps the old path ([#486]).
* **Performance and memory:** cached model specs ([#481]), vectorized full-body mimic observation builder ([#482]), faster OslRun step ([#483]), explicit MjData arenas for full-body Mimic and ChaseTag ([#487], [#493]) and the two-agent `myoChallengeChaseTagFBVs-v0` scene ([#498]), `colorednoise` replaces `pink-noise-rl` and `import myosuite` is 2x faster ([#480]).
* **Fatigue dynamics follow the literature:** the rest multiplier `r` acts only at rest (Rakshit et al. 2021; commands up to `FATIGUE_REST_THRESHOLD = 0.01` count as rest, so sigmoid-mapped muscles can rest) and the `Shoulder` row uses the Frey-Law et al. (2012) fit. Retrain policies on the `myoFati*` envs ([#491], thanks @M-Colley).
* **The `muscle_condition`, `fatigue_reset_vec`, `fatigue_reset_random` and `motor_noise` env kwargs are replaced by wrappers.** The `myoFati*`, `myoSarc*` and `myoReaf*` ids are unchanged, and rollouts are identical to the kwarg versions. Build a custom stack with `FatigueWrapper(env, fatigue_reset_random=True)` and the other wrappers, and use `env.set_fatigue_reset_random(...)` instead of `env.unwrapped.set_fatigue_reset_random(...)`; the old kwargs raise a `TypeError` that names the replacement ([#502], [#505]).
* **Randomized die, Baoding P2 and weighted elbow resets refresh collision bounds and inertia** after editing geom sizes and masses (MuJoCo 3.8 and newer cull contacts against stale bounds); the dynamics of these envs differ from earlier builds, so re-evaluate policies and recollect datasets ([#499] review).
* **mjlab walk, Mimic and Table Tennis steps make no host syncs** (GPU stream stalls) in MyoSuite terms, with bit-identical results: walk / terrain twins 34 / 41 per step to 0; Mimic clip mode 33, a 2-clip bank 537 (full body) and random targets 17 to 0 (one reset check on a step that resets an env); Table Tennis P1 / P2 2 / 4 per reset step to 0. `mimic_composite_reward` reports `mean_site_dist` and `solved` per env ([#500]).
* Documentation and developer wiki cut down; tutorials simplified for newcomers ([#406]).

### Fixed

* **Reach and arm models:** arm-reach `IFtip` site back at the fingertip (it sat 1.8 cm short at the DIP joint since `7532d62`; the published arm policy reaches with the fingertip in 64% of episodes without retraining) ([#406]); thumb frozen and digits kept under their metacarpals ([#406]).
* **Muscle conditions:** CPU fatigue activation rate and 3CC-r overshoot ([#421], thanks @M-Colley); per-muscle fatigue parameters for prefixed and side-suffixed names ([#430]); automatic peak force under sarcopenia ([#426]); fatigue/sarcopenia parity between CPU and mjlab ([#406]).
* **Fatigue:** the mjlab twins honour `fatigue_reset_vec` / `fatigue_reset_random`, and `myoFatiElbowPoseTask{Fixed,Random}-v0` now fatigue ([#491]).
* **Challenge envs:** `reset(seed=...)` reproduces the episode ([#438]); Bimanual pillars at the sampled positions ([#441]); TableTennis and SAR reorient fatigue draws from the env RNG ([#442]); TableTennis termination, relaunch and conditions ([#432]), policy action in mjlab ([#428], thanks @M-Colley) and mesh paths on any drive ([#485]); OSL controller `is_running` and `set_motor_param` ([#484]); RunTrack keyframe clamping ([#399]); ChaseTag fall threshold and opponent fall-through ([#406]). The default `render()` of the Soccer, TableTennis and Bimanual envs shows a model camera that frames the agent (`render_camera`, [#323]). The keyframes of `myoarm_bionic_bimanual.xml`, `myoarm_tabletennis.xml`, `myolegs_soccer.xml` and the ChaseTag FBP2 reset keyframe stay inside the declared joint ranges and ctrlranges (no change to the env resets; [#403], with a regression test over the shipped models).
* **mjlab twins register themselves:** `make_env(..., backend="mjlab")` and the mjlab CLIs work in a fresh interpreter, without depending on the order in which tests import things ([#501]).
* **Terminate on MuJoCo instability** in every CPU env ([#423]).
* **SAR:** reorient actions, muscle conditions and stale geometry ([#434]); mjlab SAR action reaches the muscles ([#424], thanks @M-Colley); PCA whitening undone in `SARTorchTransform` ([#425], thanks @M-Colley); the bridge and activation collector ([#459]); tutorial scripts seed SAC and resume ([#455]).
* **MuscleMimic mjlab:** resets, terminations, frame index and SAR task configs ([#436]); follow-ups: per-env target resampling, clip-rate check ([#437]); bimanual lookahead without root terms ([#439]); per-env bridge history and normalizer ([#440]); clip end scored against the last frame, `random_start` honoured ([#475]); bridge excitation mapping and name coverage ([#459]); relative angular velocity in `TorchFullbodyObsAdapter` ([#459]); multi-clip resets of partial envs ([#406]); initial-state joint-name keys and root angular velocity ([#406]).
* **ONNX and SB3 exports** are self-contained and fold `VecNormalize` in ([#427], [#461]); two ONNX-export defects of the mimic MDP ([#407]); `find_checkpoint` skips runs of other envs ([#420]); `eval_mjlab_policy.py` reads the `actor` group ([#445]); `train_mjlab` resume and stop-on-success ([#478]).
* **TaskConfig control step:** a control step is `n_substeps` steps of `sim_dt` on every backend, `BackendConfig` rejects a different `ctrl_dt`, and the CPU `ModularTaskEnv` sets the timestep to `sim_dt` (it scaled `joint_vel` by a `ctrl_dt` it did not simulate); the reach workspace table uses the scene's site ids ([#476]).
* **Challenge scoring and targets:** RunTrack and ChaseTag `get_metrics` score a lost episode with the full `maxTime` again, and Baoding, Relocate, Reorient, Bimanual and TableTennis have a legacy-style `get_metrics`; `PoseEnvV0.update_target()` moves the rewarded target with the observed one; Bimanual refreshes the box inertia and rescales the visual box ([#477]).
* **Wrapped envs forward public attributes** again (`env.mj_render()` after `gym.make`) (#378); the multi-agent env is registered without `TimeLimit` ([#463]); resolved model XML written once ([#462]; files leaked by older versions can be removed with `find myosuite -name '.myosuite_resolved_*.xml' -delete`); `register_all_envs()` is idempotent ([#406]).
* **ReferenceMotion:** interpolation, ghost-body rendering, `examine_policy` records ([#471]); no error when time moves backwards after the last frame ([#471]).
* **ModelBuilder options and rebuilds, full-width clips mapped by joint name, fatigue API** ([#473]); quaternion velocity wrap and wrappers ([#474]).
* **Experimental MJX:** silent corruption and limits ([#465], thanks @M-Colley); stale tests and leg-walk host model ([#443]); reach far check from control step 2 and finger reach reading `far_th` and workspace sampling from CPU ([#497]).
* mjlab command API compatibility and RSI event with `env_ids=None` ([#407]); leg twins' stale root velocity and heading terms ([#406]); walk rotation termination and leg model orientation ([#406]); `.gitignore` no longer hides `myosuite/**/tasks` ([#406]).
* CI, packaging, release workflow and notebook fixes ([#447], [#467], [#478], [#479]).

### Removed

* `ObservationNormalizeWrapper` (unused; SB3 `VecNormalize` and mjlab's normalizer cover it) ([#502]).
* The 2.4 DEP-RL tutorial (the 2023 baseline no longer walks on the current envs); MyoReflex Walk is now 2.4 ([#460], [#468]).
* The myouser-specific mjlab task and helpers (now in the standalone myoInteract repository).
* The MyoDM suite, Boxing and Saber tasks with their shared code, the `composer` package, the legacy `simhive` copies, `myosuite_init`, placeholder `*Modular-v0` registrations, the Walk Backends demo notebook, the stale examine-rollout script, Colab helpers and the unused console scripts `myosuite-musclemimic-fullbody-parity` and `myosuite-musclemimic-mjx-train` ([#406]).
* The local `myosuite/simhive/` asset override. A leftover pre-3.0 copy shadowed the pip `myo_sim` and broke models whose meshes it lacked; assets now come only from the bundled subsets and pip. To work on a local `myo_sim` checkout, install it in editable mode (`uv pip install -e path/to/myo_sim`).

### Dependencies

* MuJoCo 3.7 or newer (no official floor, but older versions are not maintained); `myo_sim` 0.2.3 from PyPI; `huggingface_hub` is a base dependency; `wandb`, `orbax-checkpoint`, `jax`/`brax` pins for the mjlab and MJX extras; security bumps of `gitpython`, `urllib3` and `uv.lock`; SPDX license metadata.
* The `furniture-sim`, `mpl-sim`, `object-sim` and `ycb-sim` git dependencies are gone: the 40 files MyoSuite uses (2.9 MB) are bundled under `myosuite/envs/myo/assets/`, so every dependency installs from PyPI.
* The `musclemimic` extra pins `musclemimic_models==1.0.6`, which fixes the left knee (two coupling polynomials were negated relative to the right knee, so the left tibia rotated -0.25 rad about its axis at 1 rad of flexion where the right one rotated +0.25 rad) and six muscle wraps. MyoSuite's own full-body baseline (`myoMimicFullbody-v0`, walking_medium06) was trained on 1.0.6. `amathislab/mm-10m-2` was trained on 1.0.5: `model_version="1.0.5"` (or `MYOSUITE_MUSCLEMIMIC_MODELS_VERSION=1.0.5`) rebuilds the 1.0.5 model bit-exactly from the installed package, and the tutorials and the playback / eval CLIs do so for that checkpoint (`model_versions.checkpoint_models_version`, [#520]).
* `pink-noise-rl` is replaced by `colorednoise` (`myosuite.utils.colored_noise.ColoredNoiseProcess`; seeded episodes are bit-identical) ([#480]).

### Contributors

Vittorio Caggiano, Florian Fischer, Balint Hodossy, Vikash Kumar, Tatsuki Tsujimoto, Hyoungseo Son,
Cheryl Wang, Mark Colley and Calder Robbins.
A big thanks to all MyoSuite 1.0 and 2.0 contributors, whose work this release essentially builds on!

[#101]: https://github.com/MyoHub/myosuite/pull/101
[#323]: https://github.com/MyoHub/myosuite/issues/323
[#354]: https://github.com/MyoHub/myosuite/pull/354
[#399]: https://github.com/MyoHub/myosuite/pull/399
[#403]: https://github.com/MyoHub/myosuite/issues/403
[#406]: https://github.com/MyoHub/myosuite/pull/406
[#407]: https://github.com/MyoHub/myosuite/pull/407
[#408]: https://github.com/MyoHub/myosuite/pull/408
[#420]: https://github.com/MyoHub/myosuite/pull/420
[#421]: https://github.com/MyoHub/myosuite/pull/421
[#423]: https://github.com/MyoHub/myosuite/pull/423
[#424]: https://github.com/MyoHub/myosuite/pull/424
[#425]: https://github.com/MyoHub/myosuite/pull/425
[#426]: https://github.com/MyoHub/myosuite/pull/426
[#427]: https://github.com/MyoHub/myosuite/pull/427
[#428]: https://github.com/MyoHub/myosuite/pull/428
[#430]: https://github.com/MyoHub/myosuite/pull/430
[#432]: https://github.com/MyoHub/myosuite/pull/432
[#433]: https://github.com/MyoHub/myosuite/pull/433
[#434]: https://github.com/MyoHub/myosuite/pull/434
[#436]: https://github.com/MyoHub/myosuite/pull/436
[#437]: https://github.com/MyoHub/myosuite/pull/437
[#438]: https://github.com/MyoHub/myosuite/pull/438
[#439]: https://github.com/MyoHub/myosuite/pull/439
[#440]: https://github.com/MyoHub/myosuite/pull/440
[#441]: https://github.com/MyoHub/myosuite/pull/441
[#442]: https://github.com/MyoHub/myosuite/pull/442
[#443]: https://github.com/MyoHub/myosuite/pull/443
[#444]: https://github.com/MyoHub/myosuite/pull/444
[#445]: https://github.com/MyoHub/myosuite/pull/445
[#447]: https://github.com/MyoHub/myosuite/pull/447
[#449]: https://github.com/MyoHub/myosuite/pull/449
[#451]: https://github.com/MyoHub/myosuite/pull/451
[#452]: https://github.com/MyoHub/myosuite/pull/452
[#454]: https://github.com/MyoHub/myosuite/pull/454
[#455]: https://github.com/MyoHub/myosuite/pull/455
[#456]: https://github.com/MyoHub/myosuite/pull/456
[#457]: https://github.com/MyoHub/myosuite/pull/457
[#458]: https://github.com/MyoHub/myosuite/pull/458
[#459]: https://github.com/MyoHub/myosuite/pull/459
[#460]: https://github.com/MyoHub/myosuite/pull/460
[#461]: https://github.com/MyoHub/myosuite/pull/461
[#462]: https://github.com/MyoHub/myosuite/pull/462
[#463]: https://github.com/MyoHub/myosuite/pull/463
[#465]: https://github.com/MyoHub/myosuite/pull/465
[#467]: https://github.com/MyoHub/myosuite/pull/467
[#468]: https://github.com/MyoHub/myosuite/pull/468
[#471]: https://github.com/MyoHub/myosuite/pull/471
[#473]: https://github.com/MyoHub/myosuite/pull/473
[#474]: https://github.com/MyoHub/myosuite/pull/474
[#475]: https://github.com/MyoHub/myosuite/pull/475
[#476]: https://github.com/MyoHub/myosuite/pull/476
[#477]: https://github.com/MyoHub/myosuite/pull/477
[#478]: https://github.com/MyoHub/myosuite/pull/478
[#479]: https://github.com/MyoHub/myosuite/pull/479
[#480]: https://github.com/MyoHub/myosuite/pull/480
[#481]: https://github.com/MyoHub/myosuite/pull/481
[#482]: https://github.com/MyoHub/myosuite/pull/482
[#483]: https://github.com/MyoHub/myosuite/pull/483
[#484]: https://github.com/MyoHub/myosuite/pull/484
[#485]: https://github.com/MyoHub/myosuite/pull/485
[#486]: https://github.com/MyoHub/myosuite/pull/486
[#487]: https://github.com/MyoHub/myosuite/pull/487
[#488]: https://github.com/MyoHub/myosuite/pull/488
[#491]: https://github.com/MyoHub/myosuite/pull/491
[#493]: https://github.com/MyoHub/myosuite/pull/493
[#494]: https://github.com/MyoHub/myosuite/pull/494
[#496]: https://github.com/MyoHub/myosuite/pull/496
[#497]: https://github.com/MyoHub/myosuite/pull/497
[#498]: https://github.com/MyoHub/myosuite/pull/498
[#499]: https://github.com/MyoHub/myosuite/pull/499
[#500]: https://github.com/MyoHub/myosuite/pull/500
[#501]: https://github.com/MyoHub/myosuite/pull/501
[#502]: https://github.com/MyoHub/myosuite/issues/502
[#504]: https://github.com/MyoHub/myosuite/pull/504
[#505]: https://github.com/MyoHub/myosuite/pull/505
[#506]: https://github.com/MyoHub/myosuite/pull/506
[#508]: https://github.com/MyoHub/myosuite/pull/508
[#520]: https://github.com/MyoHub/myosuite/pull/520

## [2.12.2] - 2026-05-06
* Asset credits updated ([#392]).

[#392]: https://github.com/MyoHub/myosuite/pull/392

## [2.12.1] - 2026-04-23
* `make_data(naccdmax=...)` enabled; MuJoCo 3.6.0 ([#390]).

[#390]: https://github.com/MyoHub/myosuite/pull/390

## [2.12.0] - 2026-04-23
* `uv` installation, CI and MJX environment updates ([#387]); PyPI release CI Python version fixed ([#389]).

[#387]: https://github.com/MyoHub/myosuite/pull/387
[#389]: https://github.com/MyoHub/myosuite/pull/389

## [2.11.6] - 2025-11-04
* Soccer P2: goalkeeper position added to the observations ([#360]).

[#360]: https://github.com/MyoHub/myosuite/pull/360

## [2.11.5] - 2025-10-01
* Inverse-dynamics tutorial fixed ([#349]).

[#349]: https://github.com/MyoHub/myosuite/pull/349

## [2.11.4] - 2025-09-26
* Table Tennis P2 hotfix ([#345]).

[#345]: https://github.com/MyoHub/myosuite/pull/345

## [2.11.3] - 2025-09-23
* MyoChallenge 2025: Table Tennis P2 ([#338]), Soccer P2 ([#339]) and the Phase 2 tasks ([#340]); CI fixes ([#341], [#342], [#343]).

[#338]: https://github.com/MyoHub/myosuite/pull/338
[#339]: https://github.com/MyoHub/myosuite/pull/339
[#340]: https://github.com/MyoHub/myosuite/pull/340
[#341]: https://github.com/MyoHub/myosuite/pull/341
[#342]: https://github.com/MyoHub/myosuite/pull/342
[#343]: https://github.com/MyoHub/myosuite/pull/343

## [2.10.0 - 2.10.3] - 2025-08
* 2.10.0 (08-11): license update ([#322]), HTML utils ([#321]), `myoArmReachRandom-v0` ([#232]), MyoChallenge 2025 updates ([#325], [#330]: Soccer randomizations and metrics), `version.py` synced with PyPI ([#331]).
* 2.10.1 - 2.10.3 (08-19): automated CI version bumps only ([#333], [#335], [#336]).

[#232]: https://github.com/MyoHub/myosuite/pull/232
[#321]: https://github.com/MyoHub/myosuite/pull/321
[#322]: https://github.com/MyoHub/myosuite/pull/322
[#325]: https://github.com/MyoHub/myosuite/pull/325
[#331]: https://github.com/MyoHub/myosuite/pull/331
[#333]: https://github.com/MyoHub/myosuite/pull/333
[#335]: https://github.com/MyoHub/myosuite/pull/335
[#336]: https://github.com/MyoHub/myosuite/pull/336

## [2.9.0] - 2025-07-11
* Tutorials: inverse kinematics ([#298]), OpenSim `.mot` playback on the MyoSkeleton ([#302]), computed-muscle-control elbow ([#301]); minimum Python 3.9 ([#303]).
* MyoChallenge 2025: Soccer ([#309]), Table Tennis base env ([#308]), MC25 tasks ([#314], [#316]); loco head-site fixes ([#310], [#312]); `import myosuite` before SB3 so envs are registered ([#270]); PyPI release CI ([#315]).
* v2.8.6 is the same commit as 2.9.0.

[#270]: https://github.com/MyoHub/myosuite/pull/270
[#298]: https://github.com/MyoHub/myosuite/pull/298
[#301]: https://github.com/MyoHub/myosuite/pull/301
[#302]: https://github.com/MyoHub/myosuite/pull/302
[#303]: https://github.com/MyoHub/myosuite/pull/303
[#308]: https://github.com/MyoHub/myosuite/pull/308
[#309]: https://github.com/MyoHub/myosuite/pull/309
[#310]: https://github.com/MyoHub/myosuite/pull/310
[#312]: https://github.com/MyoHub/myosuite/pull/312
[#314]: https://github.com/MyoHub/myosuite/pull/314
[#315]: https://github.com/MyoHub/myosuite/pull/315
[#316]: https://github.com/MyoHub/myosuite/pull/316

## [2.8.0 - 2.8.4] - 2024-09 to 2024-10
* 2.8.0 (09-23): MyoChallenge 2024 Phase 2 ([#229]) and eval phase ([#223]), locomotion metrics ([#214]) and action-space fix ([#230]), Run Track P2 ([#226]), bimanual variations ([#216]), randomization and OSL changes ([#227]), reflex tutorial fix ([#233]).
* 2.8.1 (09-27): locomotion observation fixes ([#247], [#248]). 2.8.2 (10-02): hfield observation fixes ([#251], [#252]). 2.8.3 (10-28): object-target proximity threshold ([#258], [#259]), TensorBoard directory for W&B ([#256]). 2.8.4 (10-31): manipulation env fixes ([#262], [#265]).

[#214]: https://github.com/MyoHub/myosuite/pull/214
[#216]: https://github.com/MyoHub/myosuite/pull/216
[#223]: https://github.com/MyoHub/myosuite/pull/223
[#226]: https://github.com/MyoHub/myosuite/pull/226
[#227]: https://github.com/MyoHub/myosuite/pull/227
[#229]: https://github.com/MyoHub/myosuite/pull/229
[#230]: https://github.com/MyoHub/myosuite/pull/230
[#233]: https://github.com/MyoHub/myosuite/pull/233
[#247]: https://github.com/MyoHub/myosuite/pull/247
[#248]: https://github.com/MyoHub/myosuite/pull/248
[#251]: https://github.com/MyoHub/myosuite/pull/251
[#252]: https://github.com/MyoHub/myosuite/pull/252
[#256]: https://github.com/MyoHub/myosuite/pull/256
[#258]: https://github.com/MyoHub/myosuite/pull/258
[#259]: https://github.com/MyoHub/myosuite/pull/259
[#262]: https://github.com/MyoHub/myosuite/pull/262
[#265]: https://github.com/MyoHub/myosuite/pull/265

## [2.7.0] - 2024-09-01
* MyoSkeleton model ([#217]); MyoChallenge manipulation-track metric ([#213]); `obsvec` matches the observation space ([#205]).

[#205]: https://github.com/MyoHub/myosuite/pull/205
[#213]: https://github.com/MyoHub/myosuite/pull/213
[#217]: https://github.com/MyoHub/myosuite/pull/217

## [2.5.0] - 2024-07-28
* MyoChallenge 2024 tasks ([#192]); documentation update ([#190]).

[#190]: https://github.com/MyoHub/myosuite/pull/190
[#192]: https://github.com/MyoHub/myosuite/pull/192

## [2.4.0] - 2024-05-13
[FEATURE] Added 3CC-r Fatigue Model (#167). Thanks to @fl0fischer
[FEATURE] Update to MuJoCo 3.1.2 and dm-control 1.0.16 (2bddf8c)
[BUGFIX] Fixed Tutorial `2_Load_Policy.ipynb` (038457a)

## [2.3.0] - 2024-05-01
[FEATURE] Support for both Gym/Gymnasium (#142)
[FEATURE] Add support for TorchRL by @vmoens (5efdf93)
[FEATURE] Improve Inverse Dynamics tutorial (98daff2). Thanks to @andreh1111

## [2.2.0] - 2024-01-20
[FEATURE] Inverse dynamics tutorial. Thanks to @andreh1111 #121
[RELEASE] MyoArm and MyoLeg models (4c01023, cd9a25e)
[RELEASE] MyoChallenge'23 environments release (#128)
[BUGFIX] Fixed heightfield collisions for myoleg scenes #132
[BUGFIX] Fixed names of data keys from _int to _init in myodm by @andreh1111 in (#119)

## [1.3.0] - 2023-01-11
- Rebase and building on RoboHive v0.3

## [1.2.4] - 2022-11-12
- fix Baoding Ball environment for MyoChallenge Phase 1

## [1.2.3] - 2022-10-21
- update horizon for MyoChallenge Die Reorient task - Phase 2

## [1.2.2] - 2022-10-21
- update MyoChallenge Die Reorient task and Baoding Ball to Phase 2

## [1.2.1] - 2022-10-09
- update horizon for MyoChallenge Die Reorient task
- update tutorials

## [1.2.0] - 2022-08-13
- Rebase and building on RoboHive v0.2
- Adding the myochallenge envs
- Fundamental bugfixes on the RoboHive engine
- Bugfixes on myo environments as well
- Closes baselines are on RoboHive-v0.2
- Next planned baseline release will align when Robohive-v0.3dev moves to prerelease.
- Renaming the metrics for clarity and changed sign from `act_mag` to `effort` and `solved` to `score`

## [1.1.0] - 2022-08-12
- Upgrade to mj_env v0.2 experimental
- add Die Rotation and Baoding Ball task for MyoChallenge (https://sites.google.com/view/myochallenge)

## [1.0.1] - 2022-05-23
- First Release of MyoSuite.
- Basic Documentation

[#330]: https://github.com/MyoHub/myosuite/pull/330
