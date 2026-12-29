"""
Direct Impact processing engine.

Ported from process_DI.py: process_DI(). This is the single-output-bar
counterpart of process_shpb.py: instead of an incident+reflected wave
pair on an input bar, the specimen's incident velocity comes from a
separate measurement (`velocity_c`, e.g. a laser gate signal), and only
the transmitted wave on the output bar is used.

Ported as literally as possible (same variable names, branch order and
formulas) to keep it traceable against the original line-for-line. The
bar-temperature-gradient helper is shared with core/process_shpb.py since
it's already per-bar.

Removed: the `psutil` memory guard, the Tkinter progress-bar update, and
the dependence on `corr_file`/`import_bar_tab` module globals (now
explicit parameters).

NOT YET independently re-validated against real experimental data across
the full option matrix (heat x platen x punch x friction x inertia x
viscoelastic bar x 4 kinematics) -- exercised with synthetic and real
signals only on the simplest option combination so far. Cross-check
important results against the original application before relying on
this for a real analysis.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from core.models import Bar, Specimen
from core.process_shpb import (
    _bar_gradient_wave_speed_modulus, _elliptic_punch_factor, _clamp_nominal_strain,
    _require_notched_geometry, _robust_dt, _index_of_nearest, _adiabatic_heating_coefficient,
    viscoelastic_bar_response, _viscoelastic_modulus_fn, _inertia_stress_power_balance,
    platen_face_force_velocity,
)


@dataclass
class DIOptions:
    type_check: int                 # 1 compression, 2 tension, 3 notched (Shear-Compression/Tension), 4 shear
    comp_check: int = 0
    tens_check: int = 0
    shear_check: int = 0             # 1 hat, 2 double, 3 simple
    tenscomp_check: int = 1
    heat_check: bool = False
    type_bars_check: int = 1
    plat_check: bool = False
    punch_check: bool = False
    inertia_check: bool = False
    disp_visco: bool = False
    disp_ela: bool = False
    sk_check: bool = False
    # Rheological model of the viscoelastic output bar (see core.process_shpb.SHPBOptions).
    visco_model_key: Optional[str] = None
    visco_params: Optional[dict] = None


@dataclass
class DIResult:
    force_output: list
    displacement: list
    strain: list
    nominal_strain: list
    nominal_stress: list
    stress: list
    strain_rate: list
    nominal_strain_rate: list
    time: np.ndarray
    temperature: list
    inertia_stress: list
    punch_strain: list
    friction_stress: list
    transmitted: np.ndarray
    # Nominal stress F/A0 BEFORE the friction correction (see core.confinement.confinement_input_keys).
    nominal_stress_raw: list = field(default_factory=list)


def _cumulative_at_samples(values, time1, n: int) -> list:
    """Running integral of `values` AT each sample time1[i], i = 0 .. n-1
    (trapezoidal rule, 0 at the first sample). The Direct Impact branches
    used to store, at index i, the integral up to time1[i+1] (rectangle
    rule): every displacement and strain was one step ahead of the force at
    time1[i] it is paired with (the SHPB equivalent was corrected earlier,
    core.process_shpb._integrate_strain_at_samples)."""
    v = np.asarray(values, dtype=float)
    t = np.asarray(time1, dtype=float)
    n = min(n, len(v), len(t))
    out = np.zeros(n)
    if n > 1:
        out[1:] = np.cumsum(0.5 * (v[1:n] + v[:n - 1]) * np.diff(t[:n]))
    return list(out)


def process_di(
    options: DIOptions,
    OB: Bar, specimen: Specimen,
    velocity_c: np.ndarray, time_pulse: list, xd1: float, xd2: float,
    d: int,
    SG_unc_d: np.ndarray, f_inc_velocity: np.ndarray, T0_pa: np.ndarray, friction: np.ndarray,
    k_value: Optional[list] = None, sk_value: Optional[list] = None,
    plat_nu=None, plat_rho=None, plat_emod=None, plat_Dia=None, plat_Len=None,
    Tm_value: Optional[tuple] = None, T_gages_value: Optional[tuple] = None,
    material_table_ob=None,
    AA: Optional[list] = None,
) -> DIResult:
    """Process one Monte-Carlo draw `d` of a Direct Impact test. `OB`/
    `specimen` must already be Monte-Carlo-expanded, and `.expand_viscoelastic`
    too if `options.disp_visco`. `time_pulse` is a plain Python list (the
    original indexes it with `.index(round(xd1, 6))`; see `_index_of_nearest`
    for why this now uses a nearest-match lookup instead)."""

    # ---- Cutting waves --------------------------------------------------
    xdt = xd2 - xd1
    i_i1 = _index_of_nearest(time_pulse, xd1)
    i_i2 = _index_of_nearest(time_pulse, xd2)
    i_it = _index_of_nearest(time_pulse, xdt)

    time1 = np.asarray(time_pulse[i_i1:i_i2]) - xd1
    transmitted = OB.signal[i_i1:i_i2] * SG_unc_d[d]
    velocity = velocity_c[0:i_it]

    if options.disp_ela or options.disp_visco:
        transmitted = AA[0][:]

    # ---- Platen: from the output-bar end to the specimen face -----------
    # As in core.process_shpb: the platen is a short elastic bar of impedance
    # Z_p = rho_p c_p A_p; the force and velocity at the specimen face follow
    # exactly from those at the bar end now and 2 tau later
    # (platen_face_force_velocity). This replaces the single interface
    # transmission coefficient used before (no reverberation in the platen,
    # and viscoelastic bars got the elastic coefficient). The values are
    # those of the face tau later; as before, the alignment of the
    # transmitted window with the incident velocity is the one chosen on the
    # page. With the bar-temperature-gradient correction the former
    # treatment is kept (it has its own interface model).
    transmitted_v = None
    face_visco = None
    platen_transport = bool(options.plat_check and not options.heat_check)
    if platen_transport:
        plat_C0 = math.sqrt(plat_emod[d] / plat_rho[d])
        two_tau = 2 * plat_Len[d] / plat_C0
        if options.disp_ela or options.disp_visco:
            grid = np.asarray(time1, dtype=float)
            t_arr = np.asarray(transmitted, dtype=float)
            t_late = np.interp(grid[:len(t_arr)] + two_tau, grid[:len(t_arr)], t_arr)
            dt_step = _robust_dt(time1)
            max_two_tau = float(np.max(2 * np.asarray(plat_Len, dtype=float)
                                       / np.sqrt(np.asarray(plat_emod, dtype=float) / np.asarray(plat_rho, dtype=float))))
            n_keep = min(len(t_arr), len(time1)) - int(math.ceil(max_two_tau / dt_step - 1e-9))
            if n_keep < 3:
                raise ValueError("The pulse window is too short for the platen's transit time -- widen the window.")
        else:
            t_arr = np.asarray(transmitted, dtype=float)
            t_win = np.asarray(time_pulse[i_i1:i_i2], dtype=float)
            t_late = np.interp(t_win + two_tau, np.asarray(time_pulse, dtype=float), OB.signal) * SG_unc_d[d]
            n_keep = len(t_arr)
        z_p = plat_rho[d] * plat_C0 * math.pi * (plat_Dia[d] / 2) ** 2
        area_b = math.pi * (OB.D_pa[d] / 2) ** 2
        if options.disp_visco:
            dt_w = float(time1[1] - time1[0])
            mod_out = _viscoelastic_modulus_fn(options, OB, d)
            s_b, v_b = viscoelastic_bar_response(t_arr, dt_w, OB.rho_pa[d], mod_out)
            s_l, v_l = viscoelastic_bar_response(t_late, dt_w, OB.rho_pa[d], mod_out)
            f_face, v_face = platen_face_force_velocity(area_b * s_b, v_b, area_b * s_l, v_l, z_p, "output")
            face_visco = (f_face[:n_keep] / area_b, v_face[:n_keep])     # (stress at the bar section, velocity)
        z_b = OB.e_pa[d] * area_b / OB.C0_pa[d]
        f_face, v_face = platen_face_force_velocity(OB.e_pa[d] * area_b * t_arr, OB.C0_pa[d] * t_arr,
                                                    OB.e_pa[d] * area_b * t_late, OB.C0_pa[d] * t_late, z_p, "output")
        # back in output-bar strain units: force strain and velocity strain
        transmitted = (f_face / (OB.e_pa[d] * area_b))[:n_keep]
        transmitted_v = (v_face / OB.C0_pa[d])[:n_keep]
        time1 = time1[:n_keep]
        rho_mat_OB = OB.rho_pa[d]
        E_mat_OB = C0_mat_OB = None  # the bar's own, set below
        assert z_b > 0
    elif options.plat_check:
        plat_C0 = math.sqrt(plat_emod[d] / plat_rho[d])
        SBO = math.pi * (OB.D_pa[d] / 2) ** 2
        S_pla = math.pi * (plat_Dia[d] / 2) ** 2
        TPB_output = 2 * plat_C0 * plat_emod[d] * S_pla / (OB.C0_pa[d] * plat_emod[d] * S_pla + plat_C0 * OB.e_pa[d] * SBO)
        transmitted = transmitted / TPB_output
        E_mat_OB, C0_mat_OB, rho_mat_OB = plat_emod[d], plat_C0, plat_rho[d]
    else:
        rho_mat_OB = OB.rho_pa[d]
        E_mat_OB = C0_mat_OB = None  # set below

    # F_output is computed from strain measured by a gage mounted ON THE
    # BAR, using 1D wave theory (F = E_bar * A_bar * strain) -- that
    # relationship holds at the bar's own cross-section regardless of
    # what's beyond the bar's end, so DB_punch (the area term) must always
    # be the bar's own diameter, whether or not a platen is used. (Differs
    # from the original, which used the platen's diameter here when
    # plat_check -- that under-estimated F_output whenever platens were
    # enabled, since the platen is smaller than the bar.)
    DB_punch = OB.D_pa[d]

    # Punch (indentation) correction always happens at the BAR surface --
    # against the specimen directly when there's no platen, or against the
    # platen when platens are used -- so nuB_punch/EB_punch (used ONLY in
    # the punch correction, never in F_output above) are always the bar's
    # OWN properties; only the "punch diameter" (specimen vs platen)
    # changes, resolved at each punch-correction call site via
    # `punch_diameter` below, against `bar_diameter` (always OB.D_pa[d]).
    # (Differs from the original, which used the platen's own properties
    # for nuB_punch/EB_punch too -- changed on the user's explicit
    # direction after finding the original's assumption physically wrong.)
    nuB_punch, EB_punch = OB.nu_pa[d], OB.e_pa[d]
    bar_diameter = OB.D_pa[d]
    punch_diameter = plat_Dia[d] if options.plat_check else None  # None -> caller uses specimen/D_eq

    # ---- Bar-temperature-gradient (heat) correction ----------------------
    if options.heat_check:
        gage_t_ob = T_gages_value[1] if T_gages_value else 293.0
        e_mat_ob, c0_mat_ob, e_surface_ob = _bar_gradient_wave_speed_modulus(
            OB, d, gage_t_ob, T0_pa[d], options.type_bars_check, Tm_value, material_table_ob)
        if not options.plat_check:
            E_mat_OB, C0_mat_OB = e_mat_ob, c0_mat_ob
        C0OB = math.sqrt(e_surface_ob / OB.rho_pa[d])
        SBO = math.pi * (OB.D_pa[d] / 2) ** 2
        TPB_output = 2 * C0_mat_OB * E_mat_OB * SBO / (C0OB * E_mat_OB * SBO + C0_mat_OB * e_surface_ob * SBO)
        transmitted = transmitted / TPB_output
        # EB_punch is always the bar's own (heat-adjusted) modulus, regardless of plat_check.
        EB_punch = e_mat_ob

    if not options.heat_check:
        E_mat_OB, C0_mat_OB = OB.e_pa[d], OB.C0_pa[d]

    def _visco_output(output_strain):
        """`disp_visco`: (stress, particle velocity) carried by the output-bar
        strain `output_strain` in the viscoelastic bar, its modulus applied in
        the frequency domain (core.process_shpb.viscoelastic_bar_response);
        with platens, the values at the specimen face computed above."""
        if face_visco is not None:
            sgn = -1 if (options.type_check == 1 or (options.type_check in (3, 4) and options.tenscomp_check == 1)) else 1
            return sgn * face_visco[0] * OB.CPG_pa[d], sgn * face_visco[1] * OB.CPG_pa[d]
        return viscoelastic_bar_response(np.asarray(output_strain, dtype=float), float(time1[1] - time1[0]),
                                         OB.rho_pa[d], _viscoelastic_modulus_fn(options, OB, d))

    # ------------------------------------------------------------------
    # type_check == 3: notched specimen (Shear-Compression/Tension)
    # ------------------------------------------------------------------
    if options.type_check == 3:
        _require_notched_geometry(specimen, d)
        sign = -1 if options.tenscomp_check == 1 else 1
        F_output = sign * (E_mat_OB * math.pi * (DB_punch / 2) ** 2) * transmitted * OB.CPG_pa[d]
        output_m = sign * transmitted * OB.CPG_pa[d]
        output_v = output_m if transmitted_v is None else sign * transmitted_v * OB.CPG_pa[d]
        V_input = velocity * f_inc_velocity[d]

        dtime = time1[1] - time1[0]
        n_pts = min(len(V_input), len(output_m))
        displacement1 = [1000 * v for v in _cumulative_at_samples(V_input, time1, n_pts)]   # mm
        int_eps = _cumulative_at_samples(output_v, time1, n_pts)
        n_pts = len(displacement1)
        displacement = [displacement1[i] - 1000 * C0_mat_OB * int_eps[i] for i in range(n_pts)]

        if options.disp_visco:
            stress_out, vel_out = _visco_output(output_m)
            F_output = math.pi * (DB_punch / 2) ** 2 * stress_out
            out_disp = [1000 * v for v in _cumulative_at_samples(vel_out, time1, len(displacement1))]
            displacement = [displacement1[i] - out_disp[i] for i in range(len(displacement1))]

        denom = 2000 * specimen.re_pa[d] / math.cos(math.radians(specimen.NoA_pa[d]))  # notch angle entered in degrees
        if not options.sk_check:
            t_s = [
                float(k_value[0]) * (displacement[i] - 1000 * specimen.dy_pa[d]) / denom
                + float(k_value[1]) * ((displacement[i] - 1000 * specimen.dy_pa[d]) / denom) ** 2
                + float(k_value[2]) * ((displacement[i] - 1000 * specimen.dy_pa[d]) / denom) ** 3
                for i in range(len(displacement))
            ]
            t_s = [v - t_s[0] for v in t_s]
            t_stress = [
                float(k_value[3]) * (1 - float(k_value[4]) * t_s[i]) * (abs(F_output[i]) ** float(k_value[5]))
                / (1000 * specimen.th_pa[d] * 1000 * specimen.D_pa[d])
                for i in range(len(F_output))
            ]
        else:
            t_s, t_stress = [], []
            for i in range(len(displacement)):
                kv = k_value if displacement[i] <= float(sk_value[6]) else sk_value
                t_s.append(
                    float(kv[0]) * (displacement[i] - 1000 * specimen.dy_pa[d]) / denom
                    + float(kv[1]) * ((displacement[i] - 1000 * specimen.dy_pa[d]) / denom) ** 2
                    + float(kv[2]) * ((displacement[i] - 1000 * specimen.dy_pa[d]) / denom) ** 3
                )
            t_s = [v - t_s[0] for v in t_s]
            for i in range(len(F_output)):
                kv = k_value if displacement[i] <= float(sk_value[6]) else sk_value
                t_stress.append(
                    float(kv[3]) * (1 - float(kv[4]) * t_s[i]) * (abs(F_output[i]) ** float(kv[5]))
                    / (1000 * specimen.th_pa[d] * 1000 * specimen.D_pa[d])
                )

        displacement = [v / 1000 for v in displacement]
        t_sr = [(t_s[i + 1] - t_s[i]) / dtime for i in range(len(t_s) - 1)]
        t_srsr = [(t_sr[i + 1] - t_sr[i]) / dtime for i in range(len(t_sr) - 1)]
        n_sr = list(np.zeros(len(t_sr)))

        p_s = 0
        if options.punch_check:
            punch_d = punch_diameter if punch_diameter is not None else specimen.D_pa[d]
            d_ratio = punch_d / bar_diameter
            Kp = _elliptic_punch_factor(d_ratio) * (16 / (3 * math.pi ** 2)) * (1 - nuB_punch ** 2) / (punch_d * EB_punch)
            p_s = [2e6 * Kp * t_stress[i] * (math.pi * specimen.D_pa[d] ** 2 / 4) / specimen.D_pa[d] for i in range(len(t_stress))]
            t_s = [t_s[i] - p_s[i] for i in range(len(p_s))]

        s0 = specimen.L_pa[d] / specimen.D_pa[d]
        n_stress_raw = list(t_stress)
        friction_stress = 0
        if friction[d] != 0:
            # Applied ONCE (it used to be applied twice in this branch:
            # multiplied by m, then mu/(3 s0) times the result subtracted
            # again -> m**2). `friction_stress` is the part removed.
            m = 1 - friction[d] / (3 * s0)
            friction_stress = [(1 - m) * v for v in t_stress]
            t_stress = [m * v for v in t_stress]

        inertia_stress = 0
        if options.inertia_check:
            # the specimen's own notch angle (it was a fixed 45 deg here)
            cos_a = math.cos(math.radians(specimen.NoA_pa[d]))
            SS = (specimen.D_pa[d] / cos_a) * specimen.th_pa[d]
            D = 2 * math.sqrt(SS / math.pi)
            s0i = 2 * (specimen.re_pa[d] / cos_a) / D
            # power balance of the equivalent cylinder (see core.process_shpb._inertia_stress_power_balance)
            inertia_stress = list(_inertia_stress_power_balance(
                t_sr[:len(t_srsr)], dtime, specimen.rho_pa[d], s0i * D, D, options.tenscomp_check == 1))
            inertia_stress.append(inertia_stress[-1])
            t_stress = [t_stress[i] - inertia_stress[i] for i in range(len(inertia_stress))]
            t_stress.append(t_stress[-1])

        transmitted = transmitted * OB.CPG_pa[d]
        n_s, n_stress = t_s, t_stress

    # ------------------------------------------------------------------
    # type_check in (1, 2): compression / tension
    # ------------------------------------------------------------------
    elif options.type_check in (1, 2):
        compression = options.type_check == 1
        sign = -1 if compression else 1
        output_m = sign * transmitted * OB.CPG_pa[d]
        output_v = output_m if transmitted_v is None else sign * transmitted_v * OB.CPG_pa[d]
        V_input = velocity * f_inc_velocity[d]

        # Output face: velocity c0 * eps for an elastic bar, or the
        # viscoelastic bar's own response (modulus applied in the frequency domain).
        if options.disp_visco:
            stress_out, vel_out = _visco_output(output_m)
        else:
            stress_out = vel_out = None
        n_pts = len(time1) - 1
        displacement = _cumulative_at_samples(V_input, time1, n_pts)
        out_disp = _cumulative_at_samples(vel_out if vel_out is not None else C0_mat_OB * np.asarray(output_v), time1, n_pts)
        n_s = _clamp_nominal_strain(
            [(displacement[i] - out_disp[i]) / specimen.L_pa[d] for i in range(len(displacement))]
        )

        # True strain: -ln(1 - e) in compression, ln(1 + e) in TENSION (the
        # compression formula used to be applied to both).
        def _true(e):
            return -math.log(1 - e) if compression else math.log(1 + e)

        n_sr, t_s = [], []
        for h in range(len(n_s) - 1):
            n_sr.append((n_s[h + 1] - n_s[h]) / (time1[h + 1] - time1[h]))
            t_s.append(_true(n_s[h]))

        if stress_out is not None:
            F_output = [math.pi * (DB_punch / 2) ** 2 * stress_out[j] for j in range(len(displacement))]
        else:
            F_output = [math.pi * (DB_punch / 2) ** 2 * rho_mat_OB * (C0_mat_OB ** 2) * output_m[j] for j in range(len(displacement))]

        D_eq_sp = None
        if options.tens_check == 1 or options.comp_check == 1:
            section = math.pi * (specimen.D_pa[d] / 2) ** 2
        else:
            section = specimen.wi_pa[d] * specimen.thi_pa[d]
            D_eq_sp = 2 * math.sqrt(section / math.pi)

        n_stress = np.asarray(F_output) / section / 1e6
        t_stress = [n_stress[i] * (1 - 2 * specimen.nu_pa[d] * n_s[i]) for i in range(len(n_stress))] if options.type_check == 1 \
            else [n_stress[i] * (1 + 2 * specimen.nu_pa[d] * n_s[i]) for i in range(len(n_stress))]

        p_s = 0
        if options.punch_check:
            t_stress, t_s2 = [], []
            d_eq = specimen.D_pa[d] if D_eq_sp is None else D_eq_sp
            punch_d = punch_diameter if punch_diameter is not None else d_eq
            d_ratio = punch_d / bar_diameter
            Kp = _elliptic_punch_factor(d_ratio) * (16 / (3 * math.pi ** 2)) * (1 - nuB_punch ** 2) / (punch_d * EB_punch)
            p_s = [2e6 * Kp * n_stress[q] * (math.pi * d_eq ** 2 / 4) / specimen.L_pa[d] for q in range(len(n_stress))]
            n_s = _clamp_nominal_strain([n_s[i] - p_s[i] for i in range(len(p_s))])
            for i in range(len(time1) - 1):
                t_s2.append(_true(n_s[i]))
                t_stress.append(n_stress[i] * (1 - 2 * specimen.nu_pa[d] * n_s[i]) if compression
                                else n_stress[i] * (1 + 2 * specimen.nu_pa[d] * n_s[i]))
            t_s = t_s2[:-1]

        s0 = specimen.L_pa[d] / (specimen.D_pa[d] if D_eq_sp is None else D_eq_sp)
        n_stress_raw = list(n_stress)
        friction_stress = 0
        if friction[d] != 0:
            m = 1 - friction[d] / (3 * s0)
            friction_stress = [(1 - m) * v for v in t_stress]   # the part removed from the true stress
            n_stress = [m * v for v in n_stress]
            t_stress = [m * v for v in t_stress]

        n_sr = n_sr + [n_sr[-1]]
        t_s = t_s + [t_s[-1]]
        t_sr, n_srsr = [], []
        dt = _robust_dt(time1)
        for i in range(len(n_sr) - 1):
            # True strain rate: exact derivative of the true strain,
            # de/dt / (1 - e) in compression, de/dt / (1 + e) in tension,
            # with the strain at the middle of the interval n_sr[i] is
            # measured over. (It used to be the finite difference of the true
            # strain, with an exact 0 replaced by the previous value.)
            e_mid = 0.5 * (n_s[i] + n_s[min(i + 1, len(n_s) - 1)])
            t_sr.append(n_sr[i] / (1 - e_mid) if compression else n_sr[i] / (1 + e_mid))
            n_srsr.append((n_sr[i + 1] - n_sr[i]) / dt)

        n_sr = n_sr[:-1]
        inertia_stress = 0
        if options.inertia_check:
            d_eq = specimen.D_pa[d] if D_eq_sp is None else D_eq_sp
            # Power balance of an incompressible cylinder with the TRUE strain
            # rate (see core.process_shpb._inertia_stress_power_balance); the
            # rate**2 term changes sign between compression and tension.
            inertia_stress = list(_inertia_stress_power_balance(
                t_sr, dt, specimen.rho_pa[d], s0 * d_eq, d_eq, compression))
            inertia_stress.append(inertia_stress[-1])
            t_stress = [t_stress[i] - inertia_stress[i] for i in range(len(n_stress))]

        transmitted = transmitted * OB.CPG_pa[d]
        transmitted = transmitted[:-1]

    # ------------------------------------------------------------------
    # type_check == 4: shear (hat-shaped / double / simple)
    # ------------------------------------------------------------------
    else:
        sign = -1 if options.tenscomp_check == 1 else 1
        output_m = sign * transmitted * OB.CPG_pa[d]
        output_v = output_m if transmitted_v is None else sign * transmitted_v * OB.CPG_pa[d]
        V_input = velocity * f_inc_velocity[d]

        displacement = _cumulative_at_samples(V_input, time1, len(time1) - 1)
        int_eps = _cumulative_at_samples(output_v, time1, len(time1) - 1)

        l_u = (specimen.R2_pa[d] - specimen.R1_pa[d]) if options.shear_check == 1 else specimen.wi_pa[d]
        n_s = [(displacement[i] - C0_mat_OB * int_eps[i]) / l_u for i in range(len(displacement))]

        if options.shear_check == 1:
            SAS = math.pi * (specimen.R1_pa[d] + specimen.R2_pa[d]) * (specimen.H2_pa[d] - specimen.H1_pa[d])
        elif options.shear_check == 2:
            SAS = 2 * specimen.thi_pa[d] * specimen.L_pa[d]
        else:
            SAS = specimen.thi_pa[d] * specimen.L_pa[d]

        n_sr, t_s = [], []
        for h in range(len(n_s) - 1):
            n_sr.append((n_s[h + 1] - n_s[h]) / (time1[h + 1] - time1[h]))
            t_s.append(n_s[h])

        F_output = [math.pi * (DB_punch / 2) ** 2 * rho_mat_OB * (C0_mat_OB ** 2) * output_m[j] for j in range(len(displacement))]

        if options.disp_visco:
            stress_out, vel_out = _visco_output(output_m)
            out_disp = _cumulative_at_samples(vel_out, time1, len(displacement))
            # same gauge length l_u as the elastic path (it was R2 - R1 here
            # whatever the shear geometry)
            n_s = [(displacement[i] - out_disp[i]) / l_u for i in range(len(displacement))]
            n_sr, t_s = [], []
            for h in range(len(n_s) - 1):
                n_sr.append((n_s[h + 1] - n_s[h]) / (time1[h + 1] - time1[h]))
                t_s.append(n_s[h])
            F_output = [math.pi * (DB_punch / 2) ** 2 * stress_out[j] for j in range(len(displacement))]

        n_stress = np.asarray(F_output) / SAS / 1e6
        t_stress = list(n_stress)

        if options.shear_check == 1:
            D_eq1, D_eq2 = 2 * specimen.R3_pa[d], 2 * specimen.R1_pa[d]
        elif options.shear_check == 2:
            SS1, SS2 = specimen.thi_pa[d] * specimen.wiL_pa[d], 2 * specimen.thi_pa[d] * specimen.wiL_pa[d]
            D_eq1, D_eq2 = math.sqrt(4 * SS1 / math.pi), math.sqrt(4 * SS2 / math.pi)
        else:
            SS = specimen.thi_pa[d] * specimen.wiL_pa[d]
            D_eq1 = D_eq2 = math.sqrt(4 * SS / math.pi)
        D_eq = (D_eq1 + D_eq2) / 2

        p_s = 0
        if options.punch_check:
            t_stress, t_s2 = [], []
            punch_d_shear = punch_diameter if punch_diameter is not None else D_eq
            d_ratio = punch_d_shear / bar_diameter
            Kp = _elliptic_punch_factor(d_ratio) * (16 / (3 * math.pi ** 2)) * (1 - nuB_punch ** 2) / (D_eq * EB_punch)
            p_s = [2e6 * Kp * n_stress[q] * (math.pi * D_eq ** 2 / 4) / specimen.L_pa[d] for q in range(len(n_stress))]
            n_s = [n_s[i] - p_s[i] for i in range(len(p_s))]
            for i in range(len(time1) - 1):
                t_s2.append(n_s[i])
                t_stress.append(n_stress[i])
            t_s = t_s2[:-1]
            p_s = p_s[:-1]

        s0 = (specimen.H3_pa[d] if options.shear_check == 1 else specimen.leL_pa[d]) / D_eq
        n_stress_raw = list(n_stress)
        friction_stress = 0
        if friction[d] != 0:
            m = 1 - friction[d] / (3 * s0)
            friction_stress = [(1 - m) * v for v in t_stress][:-1]   # the part removed from the true stress
            n_stress = [m * v for v in n_stress]
            t_stress = [m * v for v in t_stress]

        t_sr, n_srsr = [], []
        dt = _robust_dt(time1)
        for i in range(len(n_sr) - 1):
            t_sr.append((t_s[i + 1] - t_s[i]) / dt)
            n_srsr.append((n_sr[i + 1] - n_sr[i]) / dt)

        n_sr, t_sr, t_stress = n_sr[:-1], t_sr[:-1], t_stress[:-1]

        if options.shear_check == 1:
            D_eq2 = 2 * math.sqrt((specimen.R2_pa[d] + specimen.R1_pa[d]) * (specimen.H2_pa[d] - specimen.H1_pa[d]))
        elif options.shear_check == 2:
            D_eq2 = math.sqrt(8 * SAS / math.pi)
        else:
            D_eq2 = math.sqrt(4 * SAS / math.pi)

        inertia_stress = 0
        if options.inertia_check:
            # power balance of the equivalent cylinder (see core.process_shpb._inertia_stress_power_balance)
            inertia_stress = list(_inertia_stress_power_balance(
                n_sr[:len(n_srsr)], dt, specimen.rho_pa[d], s0 * D_eq2, D_eq2, options.tenscomp_check == 1))
            inertia_stress.append(inertia_stress[-1])
            inertia_stress.append(inertia_stress[-1])
            t_stress = [t_stress[i] - inertia_stress[i] for i in range(len(t_stress))]
            inertia_stress = inertia_stress[:-1]

        transmitted = transmitted * OB.CPG_pa[d]

    n_sr = n_sr + [n_sr[-1]]
    t_sr = t_sr + [t_sr[-1]]
    time1 = time1[:-1]

    coeff_temp = _adiabatic_heating_coefficient(specimen.xi_pa[d], specimen.cp_pa[d], specimen.rho_pa[d])
    temperature = [T0_pa[d]]
    for i in range(len(t_s) - 1):
        temperature.append(temperature[-1] + coeff_temp * t_stress[i] * 1e6 * (t_s[i + 1] - t_s[i]))

    # `displacement` is in mm already for type_check == 3 (matches the
    # original, which multiplies by 1000 there). For type_check in (1, 2, 4)
    # the original leaves it in meters (it's used mid-calculation to derive
    # strain, so it can't just be rescaled inline without breaking that) --
    # converted to mm only here, at the very end, for consistency with the
    # notched branch and with common usage.
    displacement_mm = displacement if options.type_check == 3 else [1000 * v for v in displacement]

    return DIResult(
        force_output=list(F_output), displacement=displacement_mm, strain=list(t_s),
        nominal_strain=list(n_s), nominal_stress=list(n_stress), stress=list(t_stress),
        strain_rate=list(t_sr), nominal_strain_rate=list(n_sr), time=time1, temperature=temperature,
        inertia_stress=inertia_stress if isinstance(inertia_stress, list) else [],
        punch_strain=p_s if isinstance(p_s, list) else [],
        friction_stress=friction_stress if isinstance(friction_stress, list) else [],
        transmitted=transmitted, nominal_stress_raw=list(n_stress_raw),
    )


def _process_di_task(context: dict, d: int) -> DIResult:
    """Worker entry point for core.parallel.run_map (see ui/pages/
    page_process.py's Direct Impact run handler): `context` holds every
    `process_di()` argument except the draw index `d` itself, so it can be
    pickled once per worker process (see `core/parallel.py`) instead of
    once per draw."""
    return process_di(d=d, **context)
