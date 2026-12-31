# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Typed configuration of the ``myofullbody_v2`` spec builder."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Literal

from myosuite.core.body_scaling import Scales

Integrator = Literal["discrete", "implicitfast", "euler"]


def pass_toggles() -> tuple[str, ...]:
    """Config fields that enable a registered pass, in build order.

    Every toggle of :data:`~myosuite.core.fullbody_v2.builder.PASSES`; the
    optional passes (``enable_fingers``) are not included.
    """
    from myosuite.core.fullbody_v2.builder import PASSES  # noqa: PLC0415

    return tuple(t for entry in PASSES for t in entry.toggles)


@dataclass(frozen=True)
class FullbodyV2SpecConfig:
    """Everything that determines a ``myofullbody_v2`` spec.

    Each toggle enables one spec pass (see :mod:`myosuite.core.fullbody_v2.builder`).
    A toggle whose pass is not implemented yet defaults to ``False``; enabling it
    raises when the spec is built.

    The solver defaults (``discrete``, 2 ms, Newton, 8/12 iterations, coupling
    time constant 0.5 ms) are the Job 1 sweep's choice: the only integrator that
    holds the shoulder and knee couplings (< 1e-4 m, < 5e-3 rad) and stays
    numerically stable from adversarial poses; use decimation 5 for a 10 ms
    control step. ``euler``/``implicitfast`` are 1.5-1.9x faster on Warp but
    leave 0.1-0.2 rad on the shoulder couplings. Gate 3 confirmed it with the
    passive pass on (3 x 1024 worlds, 5 s): ``discrete`` keeps 7.5e-5 m /
    2.6e-3 rad; ``euler`` 7.5e-4 m / 3.7e-2 rad and ``implicitfast`` 3.1e-2 m /
    3.6e-2 rad, the same at coupling time constants 0.5, 1 and 2 ms (MuJoCo's
    ``refsafe`` floors them at 2 x ``sim_dt``). :meth:`with_legacy_solver`
    reproduces the options the MuscleMimic full-body envs run with, for A/B
    comparisons.

    The default body has elastic-tendon leg muscles, the ``ref_male_pcsa``
    strength calibration (since 2026-12-14; ``ref_male_calf_elastic`` before),
    the measured toe dorsiflexion limit and the windlass
    pulley, and (since 2026-12-14) every verified anatomy fix: knee and hip
    capsules, deep hip rotators, forefoot contacts, intrinsic foot muscles, the
    gastrocnemius condyle wrap, the lumbar range with the thoracic spine, the
    trunk and thoracic erector paths, de Leva leg and arm inertia, the wrist
    range and wraps, and the measured clavicle length; since 2026-12-16 also the
    measured trunk mass profile, the measured intervertebral curves, the thoracic
    transversospinalis, the toe axis in the metatarsal heads and the measured
    subscapularis and supraspinatus fibre lengths; since 2026-12-22 also the midfoot
    joint, the heel pad, the hip extensors' measured passive stiffness and the trunk
    slices' measured centres of mass. :meth:`rigid` is the body before all of these.

    Attributes:
        variant: ``"v2"``, or ``"v2_flex"`` with deformable pads.
        base_model: Source of the base body; only ``myo_sim``'s ``myofullbody``.
        integrator: MuJoCo integrator.
        sim_dt: Physics timestep [s].
        iterations: Constraint solver iterations.
        ls_iterations: Line-search iterations.
        njmax: Constraint rows per world; ``-1`` keeps MuJoCo's default. 640 is
            2.3x the worst measured (277, P1.8).
        nconmax: Contacts per world (MuJoCo Warp pools ``nworld * nconmax``);
            ``-1`` keeps MuJoCo's default. 192 is 2.6x the worst measured (75).
        disable_eulerdamp: Set ``mjDSBL_EULERDAMP`` (no implicit joint damping
            under Euler), as the MuscleMimic envs do.
        fix_phantom_inertia: P0.1, shoulder phantom-body inertia fix.
        fix_symmetry: P0.2, left/right symmetry fixes.
        fix_couplings: P0.4, stiffer joint-coupling equalities
            (:mod:`~myosuite.core.fullbody_v2.couplings`).
        coupling_timeconst: ``solref`` time constant [s] of the joint-coupling
            equalities when ``fix_couplings`` (myo_sim: 0.02).
        enable_v4_wraps: P1.4, MuJoCo 4 tendon wrapping.
        enable_ligaments: P1.5, pull-only ligaments.
        enable_knee_capsule: Passive knee flexion moment near full extension from
            the posterior capsule (:data:`~myosuite.core.fullbody_v2.ligaments.KNEE_CAPSULE`,
            Silder et al. 2007's uniarticular knee-flexor term).
        enable_hip_capsule: Passive hip flexion moment in extension from the anterior
            capsule wound over the femoral head
            (:data:`~myosuite.core.fullbody_v2.ligaments.HIP_CAPSULE_STIFFNESS`, van Arkel
            et al. 2015).
        fix_hip_capsule: The capsule's measured rotation and ab/adduction limits over combined
            hip positions (:data:`~myosuite.core.fullbody_v2.ligaments.HIP_ENVELOPE`, van Arkel
            et al. 2015) instead of four straight strands per hip (needs ``enable_ligaments``;
            default off).
        fix_hip_extensor_passive: The hamstrings' and gluteus maximus' passive fibre curves
            widened to the measured passive hip moment in flexion (Silder et al. 2007;
            :mod:`~myosuite.core.fullbody_v2.hip_extensor_passive`; needs
            ``enable_elastic_muscles``); on by default since 2026-12-22.
        enable_deep_hip_rotators: The short external rotators of the hip (obturator
            internus with the gemelli, obturator externus), sized
            from measured volume and fibre architecture
            (:mod:`~myosuite.core.fullbody_v2.deep_hip_rotators`).
        segment_passive_params: P1.5, segment-scaled joint damping/armature
            and joint-limit parameters (``passive_params`` pass).
        fix_shoulder_damping: Shoulder damping on the humerus' real rotation, 0.4 N m s/rad
            for a swing in any direction and 0.33 for axial rotation (relaxed people),
            by damping-only tendons instead of joint damping, which resists a swing
            of the hanging arm by up to 1.05 / sin(elevation)^2
            (:mod:`~myosuite.core.fullbody_v2.shoulder_damping`; needs
            ``segment_passive_params``); opt-in.
        enable_elastic_muscles: P1.6, elastic-tendon muscles (OpenSim's damped
            Millard 2012 muscle with Rajagopal's curves); on by default.
        elastic_muscle_substeps: Backward-Euler fibre-length substeps per physics
            step of the elastic muscles. At 2 ms, vs a Radau solve of the same ODE
            (soleus, gasmed, tibant, vaslat, semimem; isometric twitch and 5 Hz
            stretch): 3 substeps stay within 1 % of F_max (0.80 %), 4 within
            0.61 %, 8 within 0.31 %; CPU cost grows about linearly with them.
        elastic_muscle_sources: OpenSim source models (keys of
            ``data/opensim_sources.json``) whose muscles become elastic; the
            others stay native. Default: the legs (Rajagopal 2016) only.
        elastic_tendon_strain: Tendon strain at peak isometric force
            (``TendonForceLengthCurve`` ``strain_at_one_norm_force``) of the named
            elastic muscles, as ``(name without side suffix, strain)`` pairs applied to
            both sides; empty keeps the source value (0.049 for Rajagopal 2016).
            :data:`~myosuite.core.fullbody_v2.elastic_muscles.COMPLIANT_TRICEPS_SURAE`
            is the walking- and running-ultrasound fit for the unscaled peak forces.
        enable_muscle_params: Native arm, hand and torso muscle force
            parameters re-derived from their OpenSim sources on the ``v2`` paths
            (:mod:`~myosuite.core.fullbody_v2.muscle_params`); needs
            ``enable_v4_wraps``.
        enable_opensim_leg_architecture: Rajagopal 2016 optimal fibre and tendon
            lengths and within-group force shares for the native (rigid-tendon)
            leg muscles, each strength group's summed peak force kept
            (:mod:`~myosuite.core.fullbody_v2.leg_architecture`); needs
            ``enable_v4_wraps``. No effect on legs made elastic.
        enable_elliptic_contacts: P1.8, elliptic foot/hand contacts.
        enable_fingers: Keep the base model's articulated fingers; ``False``
            removes the finger joints, muscles and tendons as the mimic task does.
        fix_hands: P2.9, the hand pass (:mod:`~myosuite.core.fullbody_v2.anatomy_fingers`):
            side suffixes, goniometric joint ranges and hand self-collision; no
            effect while ``enable_fingers`` is off.
        enable_midfoot: P2.10, Chopart midfoot joint. A pull-only polynomial element
            resists arch rise and the plantar ligament arch flattening, both fitted to in-vivo
            measurements (Wisdish et al. 2025's unloaded toe moment through the
            windlass, Welte et al. 2018's loaded arch angle;
            ``data/midfoot_params.json``); the plantar fascia keeps its cadaver
            stiffness and is taut at 0 deg. Not with ``fix_toe_passive_moment``,
            the rigid-arch alternative; on by default since 2026-12-22.
        fix_toe_range: Toe (MTP) dorsiflexion limit at the measured passive
            range instead of -30 deg; on by default
            (:data:`~myosuite.core.fullbody_v2.anatomy_midfoot_neck.TOE_DORSIFLEXION_LIMIT_DEG`).
        fix_windlass_pulley: Plantar fascia wrapped over a metatarsal-head
            pulley of measured radius on the MTP axis, so its windlass moment arm
            does not vanish as the toes dorsiflex
            (:data:`~myosuite.core.fullbody_v2.anatomy_midfoot_neck.METATARSAL_HEAD_RADIUS`);
            on by default.
        fix_forefoot_contacts: A contact capsule under the metatarsal heads,
            concentric with the toe (MTP) axis and carried by the toes (the
            plantar plate under the heads moves with them), so the sole supports
            load up to the metatarsal heads, also while the heel rises over flat
            toes, without sliding
            (:func:`~myosuite.core.fullbody_v2.anatomy_midfoot_neck.metatarsal_head_geom`).
        fix_toe_axis: The toe (MTP) hinge through the centres of the first and
            fifth metatarsal heads instead of myo_sim's axis 25 mm (MT1) to 10 mm
            (MT5) distal to and 5.5 mm below them, as the first MTP's rotation
            axis passes through its metatarsal head in vivo and in cadavers
            (:data:`~myosuite.core.fullbody_v2.anatomy_midfoot_neck.TOE_AXIS_SOURCES`).
            The tendon and fascia sites next to the joint move with it, and with
            ``fix_forefoot_contacts`` the sole capsules end at the plantar plate
            (:data:`~myosuite.core.fullbody_v2.anatomy_midfoot_neck.PLANTAR_PLATE_LENGTH`);
            on by default since 2026-12-16.
        fix_toe_passive_moment: The plantar-fascia strand refitted so that the
            unloaded foot's passive toe (MTP) moment at ankle neutral is the measured
            hallux-plus-lesser-toe moment (Wisdish et al. 2025): slack up to 16 deg
            of toe dorsiflexion, 1.1 N m at 50 deg, instead of taut at 0 deg with
            the isolated aponeurosis' stiffness, which gives 4.6 N m at 20 deg
            (:mod:`~myosuite.core.fullbody_v2.toe_passive`; needs
            ``enable_ligaments``, not with ``enable_midfoot``, whose arch already
            gives the measured unloaded toe moment with the fascia unchanged); opt-in.
        fix_toe_flexor_strength: Peak forces of the long toe flexors (``fhl``,
            ``fdl``) set from their measured cross-section relative to the
            triceps surae (:mod:`~myosuite.core.fullbody_v2.toe_flexors`),
            applied after strength factors and subject scaling.
        fix_trunk_pcsa: Peak forces of the trunk groups whose in-vivo MRI
            cross-sections of young men agree (the rectus abdominis) multiplied by
            that cross-section over the cadaver one ``ref_male_pcsa`` uses
            (:mod:`~myosuite.core.fullbody_v2.trunk_pcsa`), after strength factors
            and subject scaling; opt-in, the trunk specific tension is not refitted.
        fix_back_muscle_area: Peak forces of the erector spinae and lumbar
            multifidus from their anatomical area per vertebra in MRI of young adults
            (T8-L5), at one force per area for all back muscles that keeps the trunk
            extension strength (:mod:`~myosuite.core.fullbody_v2.back_muscle_area`;
            needs ``enable_thoracic_spine`` and the ``ref_male_pcsa`` calibration);
            opt-in.
        enable_foot_intrinsics: Plantar intrinsic foot muscles (abductor
            hallucis, flexor digitorum brevis, abductor digiti minimi, quadratus
            plantae, flexor hallucis brevis) from measured architecture
            (:mod:`~myosuite.core.fullbody_v2.foot_intrinsics`); adds 10 actuators.
        fix_gastrocnemius_condyles: Both gastrocnemius heads wrap over the
            posterior femoral condyles instead of running through them, with
            their tendon slack lengths re-solved at Arnold et al.'s ankle-muscle
            slack posture (:mod:`~myosuite.core.fullbody_v2.knee_geometry`).
        fix_calf_slack: The medial gastrocnemius' tendon slack re-solved so that
            the relaxed muscle reaches its slack length at the in-vivo slack angle
            (Wang et al. 2021, knee 20 deg), which also puts the knee-extended
            slack angle at the elastography means
            (:mod:`~myosuite.core.fullbody_v2.calf_slack`); opt-in.
        fix_vasti_tendon_strain: Tendon strain of the three vasti at peak force from
            the stretch of the vastus lateralis tendon and aponeurosis measured by
            ultrasound (:mod:`~myosuite.core.fullbody_v2.vasti_tendon`; needs
            ``enable_elastic_muscles``); opt-in.
        fix_quadriceps_tendon_path: The quadriceps tendons over the trochlea lifted off
            the bone by the measured cartilage and half the tendon's thickness
            (:mod:`~myosuite.core.fullbody_v2.quadriceps_path`); opt-in.
        enable_neck: P2.10, muscled cervical spine.
        enable_flexible_spine: P2.11, the lumbar spine pass
            (:mod:`~myosuite.core.fullbody_v2.anatomy_spine`); its stages are
            the ``spine_*`` fields, which have no effect while this is off.
        spine_reconcile_kinematics: Distribute each lumbar rotation over the
            levels as Christophy et al. 2012 do, with physiological ranges; the
            ``flex_extension``/``lat_bending``/``axial_rotation`` hinges become
            the L5/S1 segmental angles.
        spine_wrap_body: Add Christophy's ``LB_wrap`` body, which moves the
            erector wrap cylinder with the total flexion (needs
            ``spine_reconcile_kinematics``).
        spine_compliant_axes: Axes (``"FE"``, ``"LB"``, ``"AR"``) on which the
            five levels are independent spring-damper hinges instead of coupled
            (needs ``spine_reconcile_kinematics``).
        spine_ligaments: Add the lumbar ligament strands listed in
            ``data/spine_params.json``. Only with coupled flexion: the
            compliant ``FE`` springs are fitted to osteoligamentous specimens,
            so they already contain the ligaments.
        spine_thoracic: Split the rigid thorax at T7/T8 into ``thorax_lower``
            and ``torso`` with one lumped T1-T12 spring-damper joint
            (``T7_T8_FE``/``_LB``/``_AR``), stiffness from the intact rib cage
            (``spine_params.json`` ``thoracic``).
        fix_lumbar_range: The default (coupled) lumbar spine with measured
            ranges and passive stiffness, as an alternative to
            ``enable_flexible_spine``: the levels follow the L5/S1 hinges on
            Christophy's rhythm with the physiological level and total ranges
            (as ``spine_reconcile_kinematics``), and every level hinge gets the
            flexible spine's osteoligamentous spring (``spine_params.json``
            ``stiffness``). Same joints, couplings, actuators and observations
            as without it; the master hinges become L5/S1 segmental angles.
        enable_thoracic_spine: Articulated thoracic spine on ``fix_lumbar_range``:
            twelve coupled vertebral levels T1/T2-T12/L1 with one coordinate per
            axis (the ``T7_T8`` hinges), measured segmental shares, total range
            and rib-cage stiffness (:mod:`~myosuite.core.fullbody_v2.thoracic_spine`).
        fix_spine_passive: Every articulated lumbar, thoracic and cervical level
            hinge gets the meta-regressed cadaver moment-rotation curve of its
            joint and axis (Zhang et al. 2020), the thoracic levels with ribs on
            the sternum scaled to the intact rib cage
            (:mod:`~myosuite.core.fullbody_v2.spine_passive`; needs
            ``fix_lumbar_range`` or ``enable_flexible_spine``).
        spine_passive_preload: Compressive preload of the ``fix_spine_passive``
            curves as a multiple of the weight above each level (constant); 0 is
            the pure-moment test.
        enable_leg_inertia: de Leva 1996 thigh, shank and foot inertia, the
            difference taken from the trunk (:mod:`~myosuite.core.fullbody_v2.leg_inertia`).
        enable_arm_inertia: de Leva 1996 centres of mass and radii of gyration of
            the upper arms, forearms and hands, their masses kept
            (:mod:`~myosuite.core.fullbody_v2.arm_inertia`).
        fix_trunk_mass: The sacrum's duplicated pelvis mass moved to the T1-L5
            vertebral bodies, which get the measured level-by-level mass profile
            (Keenan et al. 2014, Pearsall et al. 1996), each level's centre of mass
            and radii of gyration kept (:mod:`~myosuite.core.fullbody_v2.trunk_mass`;
            needs ``enable_thoracic_spine``).
        fix_trunk_com: Centres of mass of the T1-L5 slices at their measured distance
            in front of the vertebral bodies (Pearsall et al. 1996, CT; Fasser et al.
            2021, biplanar radiographs), 14-37 mm further back at T1-T8
            (:mod:`~myosuite.core.fullbody_v2.trunk_com`; needs
            ``enable_thoracic_spine``); on by default since 2026-12-22.
        fix_wrist_range: Wrist deviation range at measured norms with myo_sim's
            radial-positive sign, 40 deg ulnar to 25 deg radial instead of 10 deg
            ulnar to 25 deg radial (:mod:`~myosuite.core.fullbody_v2.wrist_range`).
            Also flexion 75 deg and extension 73 deg (measured norms), which turns
            on ``fix_wrist_wraps``.
        fix_wrist_wraps: A proximal carpal row turning with half the wrist flexion
            carries the FCR, FCU, ECRL and ECRB via points, and a dorsal floor
            holds ECU off the carpus, so their flexion moment arms stay at measured
            values over the measured range instead of falling through zero beyond
            about 55 deg (:mod:`~myosuite.core.fullbody_v2.wrist_wraps`).
        fix_trunk_muscle_paths: Rectus abdominis, erector spinae and multifidus
            paths at their imaged distance from the lumbar discs, their operating
            lengths and the obliques' fibre lengths from cadaver architecture
            (:mod:`~myosuite.core.fullbody_v2.trunk_muscles`; needs
            ``enable_muscle_params``).
            Needs ``fix_symmetry``: the left sites are placed as mirrors of the right.
        fix_thoracic_erector_paths: Erector spinae (longissimus thoracis,
            iliocostalis) paths at their imaged distance behind the thoracic discs
            T4/T5-T11/T12, each fascicle's fibre length at neutral kept
            (:mod:`~myosuite.core.fullbody_v2.thoracic_erectors`; needs
            ``enable_thoracic_spine``).
        enable_thoracic_extensors: The thoracic transversospinalis (semispinalis,
            multifidus and rotatores), lumped into one 3-segment fascicle per
            insertion vertebra T1-T11 per side at the measured centroid and
            cross-section (:mod:`~myosuite.core.fullbody_v2.thoracic_extensors`;
            needs ``enable_thoracic_spine``).
        enable_iliocostalis_spinalis: Iliocostalis thoracis (ribs 9-11 to 3-5) and
            spinalis thoracis (T12-L1 to T3-T5), three fascicles each per side, on
            the model's bones, with a dissected man's cross-sections carried to the
            reference person by the size of the transversospinalis
            (:mod:`~myosuite.core.fullbody_v2.iliocostalis_spinalis`; needs
            ``enable_thoracic_spine``).
        fix_clavicle_length: Both clavicles at the measured adult male length for
            the body's stature (CT morphometry), which moves the scapula and arm
            laterally to the measured shoulder breadth; neutral fibre lengths kept
            (:mod:`~myosuite.core.fullbody_v2.clavicle_length`).
        fix_shoulder_fibre_lengths: Subscapularis and supraspinatus at the optimal
            fibre length two independent measurements agree on (cadaver, normalised
            to 2.7 um sarcomeres; in vivo MRI) instead of MoBL-ARMS's 1.37 and 1.21
            times longer values; tendon slack re-solved so the neutral fibre length
            is kept (:mod:`~myosuite.core.fullbody_v2.shoulder_fibres`).
        enable_jrf_sensors: P2.12, joint-contact-force and plantar sensors
            (:mod:`~myosuite.core.fullbody_v2.sensors`).
        jrf_sensor_groups: Sensor groups of P2.12: ``"joint_loads"`` (force and
            torque at the hip, knee, ankle, shoulder, L5-S1, L4-L5) and
            ``"plantar"`` (regional and whole-foot contact sensors).
        enable_heel_pad: The calcaneal sole capsules compress like the measured
            heel pad (16.9 mm thick unloaded, 7.8 mm compression at standing load,
            10.5 mm at 1.1 BW) instead of 2.5 mm under one body weight; contact
            parameters only, so the clips are kept
            (:mod:`~myosuite.core.fullbody_v2.heel_pad`; not with
            ``enable_flex_pads``); on by default since 2026-12-22.
        enable_flex_pads: P3.13, deformable pads
            (:mod:`~myosuite.core.fullbody_v2.flex_pads`, experimental; needs
            ``integrator="discrete"``).
        flex_pad_regions: Pads to add: ``"heel"`` and ``"fingertip"`` (the
            latter only with ``enable_fingers``).
        flex_heel_counts: Grid points of each heel pad (length, width,
            thickness); ``3 x`` the points off the bone are DoFs.
        flex_fingertip_counts: Grid points of each fingertip pad.
        enable_scapula_glide: P3.14, scapulothoracic gliding
            (:mod:`~myosuite.core.fullbody_v2.scapula_glide`, research prototype).
        scapula_glide_mode: ``"coupled"`` keeps the MoBL-ARMS rhythm as hard
            couplings (kinematically the base model); ``"spring"`` frees the
            clavicle and scapula joints and pulls them to the rhythm with
            springs; ``"free"`` frees them without a prior.
        scapula_thorax_constraint: How the freed scapula rides the rib cage:
            ``"contact"`` (two medial-border spheres on a thorax ellipsoid,
            unilateral), ``"tendon"`` (fixed-length tendons from the ellipsoid
            centre, bilateral) or ``"none"``. Ignored in ``"coupled"`` mode.
        scales: Subject body scales (``myo_sim.scaling.scale_spec``); pass a
            ``body -> factor`` mapping (not a file path) so the config holds them.
        total_mass: Subject mass [kg]: the body masses are rescaled to it with
            their distribution kept (``scale_spec(total_mass=...)``); ``None``
            leaves mass to follow the volume.
        length_refit: Muscles whose operating range is refitted after scaling
            (``myo_sim.scaling_checks.fit_length_ranges`` against the build
            without scales, strength or refit); needs ``scales``.
        strength_calibration: Strength variant
            (:mod:`~myosuite.core.fullbody_v2.strength_variants`) whose peak-force
            multipliers, and tendon slack, speed and passive-curve shifts if it has
            them, the builder applies to the muscles it builds, before
            ``strength_factors``; ``None`` for none. Default ``ref_male_pcsa``
            (each muscle's measured cross-section times one specific tension per
            region, on the default geometry); ``ref_male_calf_elastic`` (fitted on
            elastic leg muscles and the ``enable_muscle_params`` arm and torso of
            the body without the anatomy fixes) stays selectable.
        strength_scale: Factor on every muscle's peak force, on top of
            ``strength_factors`` (subject bodies: subject over reference mass,
            :mod:`~myosuite.core.fullbody_v2.subject_bodies`).
        strength_factors: ``(nu,)`` per-actuator muscle strength factors of the
            built model.
        optimal_length_factors: ``(nu,)`` per-actuator optimal fiber length
            factors of the built model, applied after every other pass
            (:func:`~myosuite.core.muscle_strength.scale_optimal_fiber_length_spec`).
        tendon_slack_shifts: ``(nu,)`` per-actuator tendon slack length shifts
            [optimal fibre lengths], applied last
            (:func:`~myosuite.core.muscle_strength.adjust_muscle_mechanics_spec`).
        max_velocity_factors: ``(nu,)`` per-actuator factors of the maximum
            shortening speed, applied last.
        passive_strain_shifts: ``(nu,)`` per-actuator shifts of the elastic
            muscles' passive fibre curve [strain], applied last.
    """

    variant: Literal["v2", "v2_flex"] = "v2"
    base_model: Literal["myo_sim"] = "myo_sim"

    integrator: Integrator = "discrete"
    sim_dt: float = 0.002
    iterations: int = 8
    ls_iterations: int = 12
    njmax: int = 640
    nconmax: int = 192
    disable_eulerdamp: bool = False

    fix_phantom_inertia: bool = True
    fix_symmetry: bool = True
    fix_couplings: bool = True
    coupling_timeconst: float = 0.0005

    enable_v4_wraps: bool = True
    enable_ligaments: bool = True
    enable_knee_capsule: bool = True
    enable_hip_capsule: bool = True
    fix_hip_capsule: bool = False
    fix_hip_extensor_passive: bool = True
    enable_deep_hip_rotators: bool = True
    segment_passive_params: bool = True
    fix_shoulder_damping: bool = False
    enable_elastic_muscles: bool = True
    elastic_muscle_substeps: int = 8
    elastic_muscle_sources: tuple[str, ...] = ("rajagopal2016",)
    elastic_tendon_strain: tuple[tuple[str, float], ...] = ()
    enable_muscle_params: bool = True
    enable_opensim_leg_architecture: bool = False
    enable_elliptic_contacts: bool = True

    enable_fingers: bool = False
    fix_hands: bool = True
    enable_midfoot: bool = True
    fix_toe_range: bool = True
    fix_windlass_pulley: bool = True
    fix_forefoot_contacts: bool = True
    fix_toe_axis: bool = True
    fix_toe_passive_moment: bool = False
    fix_toe_flexor_strength: bool = False
    fix_trunk_pcsa: bool = False
    fix_back_muscle_area: bool = False
    enable_foot_intrinsics: bool = True
    fix_gastrocnemius_condyles: bool = True
    fix_calf_slack: bool = False
    fix_vasti_tendon_strain: bool = False
    fix_quadriceps_tendon_path: bool = False
    enable_neck: bool = False
    enable_flexible_spine: bool = False
    spine_reconcile_kinematics: bool = True
    spine_wrap_body: bool = False
    spine_compliant_axes: tuple[str, ...] = ("FE", "LB", "AR")
    spine_ligaments: bool = False
    spine_thoracic: bool = False
    fix_lumbar_range: bool = True
    enable_thoracic_spine: bool = True
    fix_spine_passive: bool = True
    spine_passive_preload: float = 0.0
    enable_leg_inertia: bool = True
    enable_arm_inertia: bool = True
    fix_trunk_mass: bool = True
    fix_trunk_com: bool = True
    fix_wrist_range: bool = True
    fix_wrist_wraps: bool = True
    fix_trunk_muscle_paths: bool = True
    fix_thoracic_erector_paths: bool = True
    enable_thoracic_extensors: bool = True
    enable_iliocostalis_spinalis: bool = False
    fix_clavicle_length: bool = True
    fix_shoulder_fibre_lengths: bool = True
    enable_jrf_sensors: bool = False
    jrf_sensor_groups: tuple[str, ...] = ("joint_loads", "plantar")

    enable_heel_pad: bool = True
    enable_flex_pads: bool = False
    flex_pad_regions: tuple[str, ...] = ("heel", "fingertip")
    flex_heel_counts: tuple[int, int, int] = (3, 3, 2)
    flex_fingertip_counts: tuple[int, int, int] = (2, 2, 2)
    enable_scapula_glide: bool = False
    scapula_glide_mode: Literal["coupled", "spring", "free"] = "spring"
    scapula_thorax_constraint: Literal["contact", "tendon", "none"] = "contact"

    scales: Scales | None = None
    strength_calibration: str | None = "ref_male_pcsa"
    strength_factors: tuple[float, ...] | None = None
    optimal_length_factors: tuple[float, ...] | None = None
    tendon_slack_shifts: tuple[float, ...] | None = None
    max_velocity_factors: tuple[float, ...] | None = None
    passive_strain_shifts: tuple[float, ...] | None = None
    total_mass: float | None = None
    length_refit: tuple[str, ...] | None = None
    strength_scale: float | None = None

    def __post_init__(self) -> None:
        for name in ("total_mass", "strength_scale"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be finite and positive, got {value}")
        if self.length_refit and self.scales is None:
            raise ValueError("length_refit needs scales")
        if self.integrator not in ("discrete", "implicitfast", "euler"):
            raise ValueError(f"Unsupported integrator {self.integrator!r}")
        if not self.sim_dt > 0:
            raise ValueError(f"sim_dt must be positive, got {self.sim_dt}")
        if self.iterations < 1 or self.ls_iterations < 1:
            raise ValueError("iterations and ls_iterations must be at least 1")
        if not self.coupling_timeconst > 0:
            raise ValueError(
                f"coupling_timeconst must be positive, got {self.coupling_timeconst}"
            )
        axes = self.spine_compliant_axes
        if set(axes) - {"FE", "LB", "AR"} or len(set(axes)) != len(axes):
            raise ValueError(f"spine_compliant_axes must be distinct FE/LB/AR: {axes}")
        if not self.spine_reconcile_kinematics and (axes or self.spine_wrap_body):
            raise ValueError(
                "spine_compliant_axes and spine_wrap_body need "
                "spine_reconcile_kinematics=True"
            )
        if self.spine_ligaments and (
            "FE" in axes or not self.spine_reconcile_kinematics
        ):
            raise ValueError(
                "spine_ligaments needs reconciled kinematics with coupled FE: "
                "the compliant FE springs already contain the ligaments"
            )
        if self.fix_windlass_pulley and not self.enable_ligaments:
            raise ValueError(
                "fix_windlass_pulley wraps the plantar fascia of enable_ligaments; "
                "turn both off or keep enable_ligaments=True"
            )
        if self.fix_toe_passive_moment and (
            self.enable_midfoot or not self.enable_ligaments
        ):
            raise ValueError(
                "fix_toe_passive_moment refits the plantar fascia of enable_ligaments "
                "for a rigid arch; it needs enable_ligaments=True and "
                "enable_midfoot=False (the midfoot body's arch-rise element gives the "
                "measured unloaded toe moment with the fascia unchanged)"
            )
        if self.spine_thoracic and not self.enable_flexible_spine:
            raise ValueError("spine_thoracic needs enable_flexible_spine=True")
        if self.enable_thoracic_spine and not self.fix_lumbar_range:
            raise ValueError("enable_thoracic_spine needs fix_lumbar_range=True")
        if self.fix_trunk_mass and not self.enable_thoracic_spine:
            raise ValueError("fix_trunk_mass needs enable_thoracic_spine=True")
        if self.fix_trunk_com and not self.enable_thoracic_spine:
            raise ValueError("fix_trunk_com needs enable_thoracic_spine=True")
        if self.fix_trunk_muscle_paths and not self.fix_symmetry:
            raise ValueError("fix_trunk_muscle_paths needs fix_symmetry=True")
        if self.fix_thoracic_erector_paths and not self.enable_thoracic_spine:
            raise ValueError(
                "fix_thoracic_erector_paths needs enable_thoracic_spine=True"
            )
        if self.enable_thoracic_extensors and not self.enable_thoracic_spine:
            raise ValueError(
                "enable_thoracic_extensors needs enable_thoracic_spine=True"
            )
        if self.enable_iliocostalis_spinalis and not self.enable_thoracic_spine:
            raise ValueError(
                "enable_iliocostalis_spinalis needs enable_thoracic_spine=True"
            )
        if self.fix_back_muscle_area and not self.enable_thoracic_spine:
            raise ValueError("fix_back_muscle_area needs enable_thoracic_spine=True")
        if self.fix_spine_passive and not (
            self.fix_lumbar_range or self.enable_flexible_spine
        ):
            raise ValueError(
                "fix_spine_passive needs fix_lumbar_range or enable_flexible_spine"
            )
        if not (
            math.isfinite(self.spine_passive_preload)
            and self.spine_passive_preload >= 0
        ):
            raise ValueError(
                f"spine_passive_preload must be finite and >= 0, got "
                f"{self.spine_passive_preload}"
            )
        if self.fix_lumbar_range and self.enable_flexible_spine:
            raise ValueError(
                "fix_lumbar_range is the coupled alternative to enable_flexible_spine; "
                "set one of them"
            )
        if self.fix_hip_capsule and not self.enable_ligaments:
            raise ValueError(
                "fix_hip_capsule replaces capsule strands of enable_ligaments"
            )
        if self.fix_hip_extensor_passive and not self.enable_elastic_muscles:
            raise ValueError("fix_hip_extensor_passive needs enable_elastic_muscles")
        if self.fix_shoulder_damping and not self.segment_passive_params:
            raise ValueError("fix_shoulder_damping needs segment_passive_params")
        if self.fix_vasti_tendon_strain and not self.enable_elastic_muscles:
            raise ValueError("fix_vasti_tendon_strain needs enable_elastic_muscles")
        if self.enable_heel_pad and (
            self.enable_flex_pads or not self.enable_elliptic_contacts
        ):
            raise ValueError(
                "enable_heel_pad sets the contact parameters of enable_elliptic_contacts "
                "and is not combined with enable_flex_pads"
            )
        if set(self.flex_pad_regions) - {"heel", "fingertip"}:
            raise ValueError(f"Unknown flex_pad_regions {self.flex_pad_regions}")
        if min(*self.flex_heel_counts, *self.flex_fingertip_counts) < 2:
            raise ValueError("flex pad counts must be at least 2 per axis")
        if self.variant == "v2_flex" and not self.enable_flex_pads:
            raise ValueError("variant 'v2_flex' requires enable_flex_pads=True")
        strains = tuple((str(n), float(e)) for n, e in self.elastic_tendon_strain)
        if any(not 0.0 < e < 0.5 for _, e in strains):
            raise ValueError(f"elastic_tendon_strain must be in (0, 0.5): {strains}")
        object.__setattr__(self, "elastic_tendon_strain", strains)

    @classmethod
    def all_passes_off(cls, **changes: Any) -> FullbodyV2SpecConfig:
        """The config with every toggle of a registered pass off.

        Derived from :data:`~myosuite.core.fullbody_v2.builder.PASSES`, so a pass
        added there is switched off too. The solver options, buffers and
        ``enable_fingers`` keep their defaults (fingers removed as the mimic task
        does), so the result differs from the defaults in the passes and in
        ``strength_calibration`` (``None``).

        Args:
            **changes: Other fields to set (e.g. ``enable_fingers``); they
                override the toggles.
        """
        fields: dict[str, Any] = dict.fromkeys(pass_toggles(), False)
        fields["strength_calibration"] = None
        fields.update(changes)
        return dataclasses.replace(cls(), **fields)

    @classmethod
    def rigid(cls, **changes: Any) -> FullbodyV2SpecConfig:
        """The default body before 2026-12-13 (``myofullbody_v2_rigid``).

        Rigid-tendon muscles, no strength calibration, myo_sim's toe range, no
        windlass pulley and none of the anatomy fixes the default turns on; the
        ``"v2"`` strength variants were fitted on it and the measurement tests
        compare the fixes against it.

        Args:
            **changes: Other fields to set (e.g. ``enable_elastic_muscles``).
        """
        fields: dict[str, Any] = {
            "enable_elastic_muscles": False,
            "strength_calibration": None,
            "fix_toe_range": False,
            "fix_windlass_pulley": False,
            "enable_knee_capsule": False,
            "enable_hip_capsule": False,
            "enable_deep_hip_rotators": False,
            "fix_forefoot_contacts": False,
            "enable_foot_intrinsics": False,
            "fix_gastrocnemius_condyles": False,
            "fix_lumbar_range": False,
            "enable_thoracic_spine": False,
            "enable_leg_inertia": False,
            "enable_arm_inertia": False,
            "fix_wrist_range": False,
            "fix_wrist_wraps": False,
            "fix_trunk_muscle_paths": False,
            "fix_thoracic_erector_paths": False,
            "fix_clavicle_length": False,
            "fix_trunk_mass": False,
            "fix_spine_passive": False,
            "enable_thoracic_extensors": False,
            "fix_toe_axis": False,
            "fix_shoulder_fibre_lengths": False,
            "enable_midfoot": False,
            "enable_heel_pad": False,
            "fix_hip_extensor_passive": False,
            "fix_trunk_com": False,
        }
        fields.update(changes)
        return dataclasses.replace(cls(), **fields)

    def with_legacy_solver(self) -> FullbodyV2SpecConfig:
        """This config with the MuscleMimic full-body solver options.

        Euler at 2 ms, ``mjDSBL_EULERDAMP``, 4 solver and 8 line-search
        iterations (``default_mimic_fullbody_config``), and MuJoCo's default
        buffer sizes (the native mimic tracking body).
        """
        return dataclasses.replace(
            self,
            integrator="euler",
            sim_dt=0.002,
            iterations=4,
            ls_iterations=8,
            njmax=-1,
            nconmax=-1,
            disable_eulerdamp=True,
        )
