"""Pointing offsets: pair differences, single detectors behind a HWP, HWP wedge.

An offset of size ``rho`` in direction ``chi``, measured in the frame of the
detector, samples the sky at the point displaced in the direction
``alpha = psi + chi`` (for the wedge, whose deflection turns with the HWP, the
angle of the HWP on the sky plus ``chi``); the direction and the expansion to
second order are those of :mod:`sbm.conventions`.
"""

from __future__ import annotations

import numpy as np

from ..conventions import POLARIZATION_HWP, SKY_HWP_ANGLE, canonical, phase_factor
from ..signal_model import SignalModel
from ..sky import Sky
from ._registry import systematic


@systematic(data="pair", templates=[(1, 0), (3, 0)])
def diff_pointing(
    sky: Sky,
    rho_t_rad: float,
    chi_t_rad: float,
    rho_b_rad: float,
    chi_b_rad: float,
    second_order: bool = False,
) -> SignalModel:
    """Pointing offsets of the two detectors of a pair difference.

    The offsets of T and B are ``u_t = rho_t phase_factor(chi_t)`` and
    ``u_b = rho_b phase_factor(chi_b)``
    (:func:`~sbm.conventions.phase_factor`), their directions ``chi_t`` and
    ``chi_b`` measured from the same reference axis of the focal plane (not from
    the polarizer of B, at 90 degrees from that of T). With ``zeta = u_t - u_b`` and
    ``o_zeta = u_t + u_b`` the components are
    ``-zeta/4 eth I - conj(o_zeta)/8 eth_bar P`` at ``(1, 0)`` and
    ``-o_zeta/8 eth P`` at ``(3, 0)``. With ``second_order`` the O(rho^2) terms
    are added at ``(0, 0)``, ``(2, 0)`` and ``(4, 0)``.
    """
    u_t = rho_t_rad * phase_factor(chi_t_rad)
    u_b = rho_b_rad * phase_factor(chi_b_rad)
    zeta = u_t - u_b
    o_zeta = u_t + u_b
    components = {
        (1, 0): -1.0 / 4.0 * zeta * sky.eth_i
        - 1.0 / 8.0 * np.conj(o_zeta) * sky.eth_bar_p,
        (3, 0): -1.0 / 8.0 * o_zeta * sky.eth_p,
    }
    if second_order:
        so = sky.second_order
        components[(0, 0)] = (abs(u_t) ** 2 - abs(u_b) ** 2) / 8.0 * np.real(
            so["lap_i"]
        ) + 2.0 * np.real(
            (np.conj(u_t) ** 2 + np.conj(u_b) ** 2) / 32.0 * so["eth_bar2_p"]
        )
        components[(2, 0)] = (u_t**2 - u_b**2) / 16.0 * so["eth2_i"] + (
            abs(u_t) ** 2 + abs(u_b) ** 2
        ) / 16.0 * so["lap_p"]
        components[(4, 0)] = (u_t**2 + u_b**2) / 32.0 * so["eth2_p"]
    return SignalModel(components)


def _offset_components(sky, rho, chi, dn, dm, second_order):
    """Offset ``rho`` of a single detector behind a HWP, in the direction
    ``alpha = dn psi + dm phi + chi`` on the sky: ``(dn, dm)`` are the
    coefficients of ``psi`` and ``phi`` in the direction, ``(1, 0)`` for an
    offset fixed in the frame of the detector and
    :data:`~sbm.conventions.SKY_HWP_ANGLE` for the wedge. ``eth I`` sits at
    ``(dn, dm)``, and the gradients of ``P``, which sits at
    ``(pn, pm) =`` :data:`~sbm.conventions.POLARIZATION_HWP`, at
    ``(pn - dn, pm - dm)`` (``eth_bar P``) and ``(pn + dn, pm + dm)``
    (``eth P``)."""
    pn, pm = POLARIZATION_HWP
    components = {
        (dn, dm): -rho / 2.0 * phase_factor(chi) * sky.eth_i,
        (pn - dn, pm - dm): -rho / 4.0 * phase_factor(-chi) * sky.eth_bar_p,
        (pn + dn, pm + dm): -rho / 4.0 * phase_factor(chi) * sky.eth_p,
    }
    if second_order:
        so = sky.second_order
        u = rho * phase_factor(chi)
        extra = {
            (0, 0): rho**2 / 4.0 * np.real(so["lap_i"]),
            (pn, pm): rho**2 / 8.0 * so["lap_p"],
            (2 * dn, 2 * dm): u**2 / 8.0 * so["eth2_i"],
            (pn + 2 * dn, pm + 2 * dm): u**2 / 16.0 * so["eth2_p"],
            (pn - 2 * dn, pm - 2 * dm): np.conj(u) ** 2 / 16.0 * so["eth_bar2_p"],
        }
        for couple, value in extra.items():
            key, conj = canonical(*couple)
            value = np.conj(value) if conj else value
            components[key] = components[key] + value if key in components else value
    return SignalModel(components)


def _offset_templates(dn, dm):
    """The first-order couples of :func:`_offset_components`, ``eth I`` first."""
    pn, pm = POLARIZATION_HWP
    couples = [(dn, dm), (pn + dn, pm + dm), (pn - dn, pm - dm)]
    return [canonical(*c)[0] for c in couples]


@systematic(data="single_hwp", templates=_offset_templates(1, 0))
def abs_pointing(
    sky: Sky, rho_rad: float, chi_rad: float, second_order: bool = False
) -> SignalModel:
    """Pointing offset of a single detector behind a HWP.

    The offset is fixed in the frame of the detector (direction ``psi + chi``).
    With ``u = rho phase_factor(chi)`` (:func:`~sbm.conventions.phase_factor`)
    and the polarization at ``(pn, pm) =``
    :data:`~sbm.conventions.POLARIZATION_HWP`, the components are ``-u/2 eth I``
    at ``(1, 0)``, ``-u/4 eth P`` at ``(pn + 1, pm)`` and ``-conj(u)/4 eth_bar P``
    at ``(pn - 1, pm)``. With ``second_order`` the O(rho^2) terms of the expansion
    of :mod:`sbm.conventions` are added at ``(0, 0)``, ``(pn, pm)``, ``(2, 0)``
    and ``(pn +/- 2, pm)``.
    """
    return _offset_components(sky, rho_rad, chi_rad, 1, 0, second_order)


@systematic(data="single_hwp", templates=_offset_templates(*SKY_HWP_ANGLE))
def hwp_wedge(
    sky: Sky, rho_rad: float, chi_rad: float, second_order: bool = False
) -> SignalModel:
    """Deflection of the beam by a wedged HWP, for a single detector.

    The deflection turns with the HWP: on the sky it points along the angle of
    the HWP on the sky plus ``chi``, ``dn psi + dm phi + chi`` with
    ``(dn, dm) =`` :data:`~sbm.conventions.SKY_HWP_ANGLE`. With
    ``u = rho phase_factor(chi)`` and the polarization at ``(pn, pm)``, the
    components are those of :func:`abs_pointing` with ``(1, 0)`` replaced by
    ``(dn, dm)``: ``-u/2 eth I`` at ``(dn, dm)``, ``-u/4 eth P`` at
    ``(pn + dn, pm + dm)`` and ``-conj(u)/4 eth_bar P`` at ``(pn - dn, pm - dm)``,
    and with ``second_order`` the O(rho^2) terms at ``(0, 0)``, ``(pn, pm)``,
    ``(2 dn, 2 dm)`` and ``(pn +/- 2 dn, pm +/- 2 dm)``.
    """
    return _offset_components(sky, rho_rad, chi_rad, *SKY_HWP_ANGLE, second_order)


@systematic(data="single_hwp")
def hwp_beam_moments(
    sky: Sky,
    var_major: float = 0.0,
    var_minor: float = 0.0,
    axis_rad: float = 0.0,
    width_harmonics: dict | None = None,
) -> SignalModel:
    """Second moments of a beam that changes with the HWP angle, for a single
    detector behind a HWP.

    Two cases, which add up:

    * a beam that turns rigidly with the HWP (the pattern of a plate that is not
      uniform), with the variances ``var_major`` and ``var_minor`` (rad**2)
      along its axes about its centre, the major axis along the angle of the
      HWP on the sky plus ``axis_rad`` (as the deflection of
      :func:`hwp_wedge`, which holds the first moment). With
      ``s = var_major + var_minor``, ``e = (var_major - var_minor)`` times
      :func:`~sbm.conventions.phase_factor` of ``2 axis_rad``,
      ``(dn, dm) =`` :data:`~sbm.conventions.SKY_HWP_ANGLE` and the
      polarization at ``(pn, pm)``, the components are ``s/4 lap I`` at
      ``(0, 0)``, ``s/8 lap P`` at ``(pn, pm)``, ``e/8 eth^2 I`` at
      ``(2 dn, 2 dm)``, ``e/16 eth^2 P`` at ``(pn + 2 dn, pm + 2 dm)`` and
      ``conj(e)/16 eth_bar^2 P`` at ``(pn - 2 dn, pm - 2 dm)``;
    * a round beam whose variance per axis changes with the HWP angle,
      ``v(phi) = v_0 + sum_k v_k cos(k phi + theta_k)`` with
      ``width_harmonics = {k: v_k e^{i theta_k}}`` (``v_0`` real): the signal
      ``v(phi) (lap I / 2 + Re[lap P / 2 ...])`` of the widening, the product of
      the harmonics with ``lap I / 2`` at ``(0, 0)`` and ``lap P / 4`` at
      ``(pn, pm)``.

    The variances are in excess of the beam with which ``sky`` is smoothed. The
    intensity of a beam turning with the HWP sits at ``(k dn, k dm)`` for its
    moment of order ``k``: its ellipticity is separated from the polarization
    by the HWP, unlike that of a fixed beam without HWP, and reaches it only
    through the cross-linking of the scan. The expansion is of second order in
    the size of the beam times the multipoles; needs
    :attr:`sbm.Sky.second_order`. There are no fixed templates: the couples
    above absorb their terms.
    """
    so = sky.second_order
    dn, dm = SKY_HWP_ANGLE
    pn, pm = POLARIZATION_HWP
    total = var_major + var_minor
    ellipticity = (var_major - var_minor) * phase_factor(2 * axis_rad)
    model = SignalModel(
        {
            (0, 0): total / 4.0 * np.real(so["lap_i"]),
            (pn, pm): total / 8.0 * so["lap_p"],
            (2 * dn, 2 * dm): ellipticity / 8.0 * so["eth2_i"],
            (pn + 2 * dn, pm + 2 * dm): ellipticity / 16.0 * so["eth2_p"],
            (pn - 2 * dn, pm - 2 * dm): np.conj(ellipticity) / 16.0 * so["eth_bar2_p"],
        }
    )
    if width_harmonics:
        widening = SignalModel(
            {(0, 0): np.real(so["lap_i"]) / 2.0, (pn, pm): so["lap_p"] / 4.0}
        )
        # the product of the harmonics of the variance with the widening
        for k, amplitude in width_harmonics.items():
            if int(k) != k or k < 0:
                raise ValueError(f"the harmonics of the width are integers k >= 0, got {k!r}")
            amplitude = complex(amplitude)
            if int(k) == 0:
                if amplitude.imag != 0:
                    raise ValueError("the harmonic 0 of the width must be real")
                model = model + amplitude.real * widening
                continue
            factor = abs(amplitude) / 2.0 * phase_factor(np.angle(amplitude))
            shifted = {}
            for n, m in widening.couples:
                value = widening.component(n, m)
                # (0, 0) is its own conjugate: its product is one component
                signs = ((1, factor),) if (n, m) == (0, 0) else ((1, factor), (-1, np.conj(factor)))
                for sign, f in signs:
                    key, conj = canonical(n, m + sign * int(k))
                    term = np.conj(f * value) if conj else f * value
                    shifted[key] = shifted[key] + term if key in shifted else term
            model = model + SignalModel(shifted)
    return model
