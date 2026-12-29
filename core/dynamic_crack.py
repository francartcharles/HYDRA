"""Near-tip displacement field of a crack running at constant speed.

K_I/K_II were fitted with the static Williams/Irwin field whatever the speed
of the crack. For a crack moving at speed v along its own direction (steady
state, linear elasticity, Freund 1990 ch. 4; Ravi-Chandar 2004 ch. 3), with
the dilatational and shear wave speeds c_d, c_s:

    alpha_d = sqrt(1 - v^2/c_d^2),  alpha_s = sqrt(1 - v^2/c_s^2)
    D = 4 alpha_d alpha_s - (1 + alpha_s^2)^2
    z_d = x + i alpha_d y,  z_s = x + i alpha_s y   (moving crack-tip frame)

    mode I   u_x = 2 K_I / (mu D sqrt(2 pi)) [(1 + alpha_s^2) Re z_d^1/2 - 2 alpha_d alpha_s Re z_s^1/2]
             u_y = 2 K_I / (mu D sqrt(2 pi)) [-alpha_d (1 + alpha_s^2) Im z_d^1/2 + 2 alpha_d Im z_s^1/2]
    mode II  u_x = 2 K_II / (mu D sqrt(2 pi)) [2 alpha_s Im z_d^1/2 - alpha_s (1 + alpha_s^2) Im z_s^1/2]
             u_y = 2 K_II / (mu D sqrt(2 pi)) [2 alpha_d alpha_s Re z_d^1/2 - (1 + alpha_s^2) Re z_s^1/2]

derived from the displacement potentials phi = Re A z_d^3/2, psi = Im B z_s^3/2
with traction-free crack faces and sigma_yy = K_I / sqrt(2 pi r),
sigma_xy = K_II / sqrt(2 pi r) ahead of the tip. It tends to the static
field as v -> 0 (c_d^2 / c_s^2 = (kappa + 1) / (kappa - 1) makes plane stress
and plane strain consistent with the static kappa), and is singular at the
Rayleigh speed (D = 0). Only the singular (K) term is dynamic: the T-stress
and affine terms of the fits stay the static ones (their dynamic
counterparts differ at order v^2 and are absorbed by the free affine terms).
"""
from __future__ import annotations

import math

import numpy as np

STATIC_SPEED_RATIO = 1e-3      # v / c_s below which the static field is used (0/0 in D otherwise)


class DynamicCrackError(ValueError):
    pass


def wave_speed_ratio(kappa: float) -> float:
    """c_d / c_s for the Kolosov constant kappa (plane stress or strain)."""
    return math.sqrt((kappa + 1.0) / (kappa - 1.0))


def rayleigh_speed_ratio(kappa: float) -> float:
    """c_R / c_s: root of the Rayleigh function D(v) = 0 in (0, c_s)."""
    k = wave_speed_ratio(kappa)
    lo, hi = 1e-6, 1.0 - 1e-12
    def d(x):
        ad = math.sqrt(1 - (x / k) ** 2)
        as_ = math.sqrt(1 - x ** 2)
        return 4 * ad * as_ - (1 + as_ ** 2) ** 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if d(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def static_basis(r, theta, kappa: float, mu: float):
    sqrt_term = np.sqrt(np.maximum(r, 0.0) / (2.0 * np.pi))
    c2, s2 = np.cos(theta / 2.0), np.sin(theta / 2.0)
    fI_u = sqrt_term * c2 * (kappa - 1.0 + 2.0 * s2 ** 2) / (2.0 * mu)
    fII_u = sqrt_term * s2 * (kappa + 1.0 + 2.0 * c2 ** 2) / (2.0 * mu)
    fI_v = sqrt_term * s2 * (kappa + 1.0 - 2.0 * c2 ** 2) / (2.0 * mu)
    fII_v = -sqrt_term * c2 * (kappa - 1.0 - 2.0 * s2 ** 2) / (2.0 * mu)
    return fI_u, fII_u, fI_v, fII_v


def crack_tip_basis(r, theta, kappa: float, mu: float, crack_speed: float = 0.0,
                    shear_wave_speed: float | None = None):
    """(fI_u, fII_u, fI_v, fII_v): u = K_I fI_u + K_II fII_u, v = K_I fI_v + K_II fII_v,
    in the crack-tip frame (u along the crack direction), r in metres, theta
    from the crack direction. `crack_speed` (m/s) > 0 with `shear_wave_speed`
    (m/s) gives the moving-crack field; 0 the static Williams/Irwin field."""
    r = np.asarray(r, dtype=float)
    theta = np.asarray(theta, dtype=float)
    v = abs(float(crack_speed or 0.0))
    if v == 0.0 or not shear_wave_speed:
        return static_basis(r, theta, kappa, mu)
    cs = float(shear_wave_speed)
    if v / cs < STATIC_SPEED_RATIO:
        return static_basis(r, theta, kappa, mu)
    if v >= rayleigh_speed_ratio(kappa) * cs:
        raise DynamicCrackError(f"Crack speed {v:.0f} m/s at or above the Rayleigh wave speed "
                                f"{rayleigh_speed_ratio(kappa) * cs:.0f} m/s.")
    cd = wave_speed_ratio(kappa) * cs
    ad = math.sqrt(1.0 - (v / cd) ** 2)
    a_s = math.sqrt(1.0 - (v / cs) ** 2)
    d = 4.0 * ad * a_s - (1.0 + a_s ** 2) ** 2
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    # principal square roots, branch cut along the crack faces (theta = +-pi)
    zd = np.sqrt(np.where(np.abs(np.abs(theta) - np.pi) < 1e-12, -r + 0j * y, x + 1j * ad * y))
    zs = np.sqrt(np.where(np.abs(np.abs(theta) - np.pi) < 1e-12, -r + 0j * y, x + 1j * a_s * y))
    # on the faces themselves, keep the side given by theta's sign
    face = np.abs(np.abs(theta) - np.pi) < 1e-12
    if np.any(face):
        sgn = np.where(theta >= 0, 1.0, -1.0)
        zd = np.where(face, 1j * sgn * np.sqrt(r), zd)
        zs = np.where(face, 1j * sgn * np.sqrt(r), zs)
    pref = 2.0 / (mu * d * math.sqrt(2.0 * math.pi))
    fI_u = pref * ((1 + a_s ** 2) * zd.real - 2 * ad * a_s * zs.real)
    fI_v = pref * (-ad * (1 + a_s ** 2) * zd.imag + 2 * ad * zs.imag)
    fII_u = pref * (2 * a_s * zd.imag - a_s * (1 + a_s ** 2) * zs.imag)
    fII_v = pref * (2 * ad * a_s * zd.real - (1 + a_s ** 2) * zs.real)
    return fI_u, fII_u, fI_v, fII_v
