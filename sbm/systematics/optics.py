"""Optics: the beam, lobes at an offset in the frame of the detector, and the
beams of a pair difference."""

from __future__ import annotations

import numpy as np

from ..beam import convolve, displace, rotate_polarizer
from ..conventions import POLARIZATION, POLARIZATION_HWP, phase_factor
from ..harmonics import SphericalHarmonics
from ..hmaps import canonical
from ..signal_model import SignalModel
from ..sky import Sky
from ._registry import systematic


@systematic(data="any")
def beam(
    sky_alm,
    beam_alm,
    nside: int,
    spin_k=(0, 2, 4),
    *,
    hwp: bool = False,
    mueller=None,
    low_ell: str = "narrow_beam",
) -> SignalModel:
    """Signal of the sky seen through an arbitrary beam (and HWP Mueller matrix).

    This is the whole signal, to be used instead of :func:`sky_signal`; see
    :func:`sbm.beam.convolve` for the arguments. ``sky_alm`` and ``beam_alm`` are
    :class:`sbm.SphericalHarmonics` (or litebird_sim's, or arrays); the beam
    comes from :func:`sbm.beam.pencil`, :func:`sbm.beam.gaussian`,
    :func:`sbm.beam.elliptical` or :meth:`sbm.SphericalHarmonics.from_maps`. The h-maps must hold the
    couples between the basis and the components, up to spin
    ``max(spin_k) + 2`` (``max(spin_k) + 4`` with the template of the ``4 psi``
    term, ``(4, 0)`` without HWP or ``(4, m)`` with the ``m`` of
    :data:`~sbm.conventions.POLARIZATION_HWP` with HWP).
    """
    maps = convolve(
        sky_alm,
        beam_alm,
        nside,
        spin_k,
        hwp=hwp,
        mueller=mueller,
        low_ell=low_ell,
    )
    components = {}
    for (n, m), value in maps.items():
        key, conj = canonical(n, m)
        if not conj and np.any(value):
            components[key] = value
    if not components:
        components[(0, 0)] = np.zeros(next(iter(maps.values())).shape)
    if (0, 0) in components:
        components[(0, 0)] = components[(0, 0)].real
    return SignalModel(components)


@systematic(data="any")
def offset_lobe(
    sky_alm,
    beam_alm,
    nside: int,
    spin_k,
    rho_rad: float,
    chi_rad: float,
    *,
    amplitude: float = 1.0,
    pol_angle_rad: float = 0.0,
    hwp: bool = False,
) -> SignalModel:
    """A copy of the sky seen at a fixed offset in the frame of the detector:
    a ghost, or the crosstalk from another detector of the focal plane.

    The lobe points at the offset ``rho_rad`` in the direction ``chi_rad``
    (measured as the direction of a pointing offset), with the beam
    ``beam_alm`` about its own axis and a polarizer at ``pol_angle_rad`` from
    the reference axis of the focal plane, and its signal enters the data of
    the detector with the factor ``amplitude`` (which can be negative). For a
    rigid focal plane its pointing and its frame are fixed functions of those
    of the detector, so its signal is a function of the pixel and of the angles
    of the detector: it is binned on the pixels of the detector, which h-maps
    of its own would not do. The function returns ``amplitude`` times the
    signal of the lobe, to be added to the model of the detector.

    Args:
        sky_alm, nside: as in :func:`beam`.
        beam_alm: the beam of the lobe about its own axis, for a polarizer on
            the reference axis (as :func:`sbm.beam.pencil` and
            :func:`sbm.beam.gaussian` with their default response).
        spin_k: crossing-angle moments to retain. The displaced beam is not
            symmetric: the moments needed grow as the largest multipole of the
            sky times ``rho_rad`` (all the moments from 0, odd ones included),
            and the h-maps must hold the couples between them and the basis.
        rho_rad, chi_rad: offset of the lobe in the frame of the detector.
        amplitude: factor of the signal of the lobe in the data.
        pol_angle_rad: polarization angle of the lobe (of the other detector).
        hwp: the lobe is seen through the ideal HWP of the detector.

    Without HWP the model is :func:`beam` of the displaced beam
    (:func:`sbm.beam.displace`), exact up to the truncation of ``spin_k``. With
    ``hwp`` it is the exact signal behind an ideal HWP, ``I`` and the
    polarization at the offset point modulated as for the detector: its
    components ``(n, m)`` at the HWP harmonic of
    :data:`~sbm.conventions.POLARIZATION_HWP` are built from three convolutions
    without HWP (the narrow-beam approximation of :func:`beam` with ``hwp`` is
    wrong by about 0.6 % of the signal per degree of offset). This needs a beam
    whose polarized response has the same direction over the beam, as those of
    :mod:`sbm.beam`. There are no templates.
    """
    co_polar = SphericalHarmonics.of(beam_alm).full()
    if not hwp:
        lobe = displace(rotate_polarizer(co_polar, pol_angle_rad), rho_rad, chi_rad)
        return amplitude * beam(sky_alm, lobe, nside, spin_k)
    if co_polar.nstokes < 3:
        raise ValueError("the beam has no polarized response")

    def part(values):
        return convolve(
            sky_alm,
            displace(SphericalHarmonics(values, co_polar.lmax), rho_rad, chi_rad),
            nside,
            spin_k,
        )

    zero = np.zeros_like(co_polar.values[:3])
    intensity, polarized = zero.copy(), zero.copy()
    intensity[0], polarized[1:] = co_polar.values[0], co_polar.values[1:3]
    f_i = part(intensity)
    f_q = part(polarized)
    f_u = part(rotate_polarizer(polarized, np.pi / 4).values)
    components = {
        (n, 0): amplitude * (value.real if n == 0 else value)
        for (n, _), value in f_i.items()
        if n >= 0
    }
    m_hwp = POLARIZATION_HWP[1]
    phase = amplitude * np.exp(2j * pol_angle_rad) / 2.0
    for n, _ in f_q:
        # the spin components of P at the offset point in the frame of the detector
        components[(n, m_hwp)] = phase * (f_q[n, 0] + 1j * f_u[n, 0])
    return SignalModel(components)


@systematic(data="pair")
def pair_beam(sky_alm, beam_t, beam_b, nside: int, spin_k=(0, 2, 4)) -> SignalModel:
    """Pair difference ``(d_T - d_B) / 2`` of two detectors with their own beams.

    This is the whole signal, half the difference of :func:`beam` of the two
    detectors, to be used instead of :func:`sky_signal`. Each beam is given in
    the frame of the focal plane with the polarized response of its detector:
    that of B is orthogonal to that of T, e.g.
    ``sbm.beam.rotate_polarizer(sbm.beam.gaussian(fwhm, lmax), np.pi / 2)``.
    Any difference between the two beams leaks the intensity into the pair
    difference: the widths at ``(0, 0)``, the ellipticities at the couple of
    the polarization (:func:`diff_beam_moments` holds these second moments),
    the sidelobes at every moment of ``spin_k``. There are no fixed templates.
    """
    return 0.5 * (
        beam(sky_alm, beam_t, nside, spin_k) - beam(sky_alm, beam_b, nside, spin_k)
    )


@systematic(data="pair", templates=[(0, 0)])
def diff_beam_moments(
    sky: Sky,
    var_major_t: float,
    var_minor_t: float,
    chi_t_rad: float,
    var_major_b: float,
    var_minor_b: float,
    chi_b_rad: float,
) -> SignalModel:
    """Second moments of the beams of the two detectors of a pair difference.

    Each beam has the variances ``var_major`` and ``var_minor`` (in rad**2)
    along its axes, the major axis at the angle ``chi`` from the reference axis
    of the focal plane (measured as the direction of a pointing offset), and
    no first moment (:func:`diff_pointing`). They are the variances in excess
    of the beam with which ``sky`` is smoothed, and can be negative: with
    ``sky`` smoothed by the mean beam only the differences are left.

    Averaging the second-order terms of the offset expansion of
    :mod:`sbm.conventions` over each beam, with ``s = var_major + var_minor``
    and ``e = (var_major - var_minor)`` times
    :func:`~sbm.conventions.phase_factor` of ``2 chi``, the components are

    * ``(s_t - s_b)/8 lap I + 2 Re[conj(e_t + e_b)/32 eth_bar^2 P]`` at ``(0, 0)``,
    * ``(e_t - e_b)/16 eth^2 I + (s_t + s_b)/16 lap P`` at
      :data:`~sbm.conventions.POLARIZATION`,
    * ``(e_t + e_b)/32 eth^2 P`` at twice its spin.

    The difference of the widths leaks the Laplacian of the intensity at
    ``(0, 0)``, which the template absorbs. The difference of the
    ellipticities leaks ``eth^2 I`` at the couple of the polarization: without
    HWP it has the same dependence on the crossing angle as the polarization
    in every pixel and no template separates it. The expansion holds for
    multipoles times widths below one; needs :attr:`sbm.Sky.second_order`.
    """
    so = sky.second_order
    s_t, s_b = var_major_t + var_minor_t, var_major_b + var_minor_b
    e_t = (var_major_t - var_minor_t) * phase_factor(2 * chi_t_rad)
    e_b = (var_major_b - var_minor_b) * phase_factor(2 * chi_b_rad)
    n = POLARIZATION[0]
    return SignalModel(
        {
            (0, 0): (s_t - s_b) / 8.0 * np.real(so["lap_i"])
            + 2.0 * np.real(np.conj(e_t + e_b) / 32.0 * so["eth_bar2_p"]),
            POLARIZATION: (e_t - e_b) / 16.0 * so["eth2_i"]
            + (s_t + s_b) / 16.0 * so["lap_p"],
            (2 * n, 0): (e_t + e_b) / 32.0 * so["eth2_p"],
        }
    )
