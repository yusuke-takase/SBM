"""Detectors: gains, bandpasses, polarization angles and efficiencies,
non-linear response and filters."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..conventions import (
    POLARIZATION,
    POLARIZATION_HWP,
    hwp_harmonic_frequency,
    phase_factor,
    phase_rate,
)
from ..signal_model import SignalModel
from ..sky import Sky
from ..spin import SpinMap
from ._registry import systematic
from .sky import _polarization


@systematic(data="pair", templates=[(0, 0)])
def diff_gain(sky: Sky, g_t: float, g_b: float) -> SignalModel:
    """Gain errors ``g_t``, ``g_b`` of the two detectors of a pair difference.

    ``d = ((1 + g_t) d_T - (1 + g_b) d_B) / 2`` adds ``(g_t - g_b) I / 2`` at
    ``(0, 0)`` and rescales the polarization by ``(g_t + g_b) / 2``.
    """
    return SignalModel(
        {(0, 0): (g_t - g_b) / 2.0 * sky.i, POLARIZATION: (g_t + g_b) / 4.0 * sky.p}
    )


@systematic(data="pair", templates=[(0, 0)])
def bandpass_mismatch(
    components: Sequence[np.ndarray],
    gamma_t: Sequence[float],
    gamma_b: Sequence[float],
    polarization: Sequence[np.ndarray] | None = None,
) -> SignalModel:
    """Bandpass mismatch of the two detectors of a pair difference
    (Hoang et al. 2017, JCAP 12, 015, Sect. 3.2).

    Each foreground temperature component ``c_i`` leaks into the pair difference
    as ``(gamma_t_i - gamma_b_i) c_i / 2`` at ``(0, 0)``.

    With ``polarization``, the maps ``P_i = Q_i + i U_i`` of the same components
    (e.g. ``Sky.p``), the same gains also rescale the polarization of each
    component: ``(gamma_t_i + gamma_b_i) P_i / 4`` is added at
    :data:`~sbm.conventions.POLARIZATION`, as in :func:`diff_gain`. The template
    absorbs the leak of the temperature, not this rescaling.
    """
    if not (len(components) == len(gamma_t) == len(gamma_b)):
        raise ValueError("components, gamma_t and gamma_b must have the same length")
    if not components:
        raise ValueError("no components")
    leak = SpinMap(np.zeros(np.shape(components[0])), 0)
    for comp, gt, gb in zip(components, gamma_t, gamma_b):
        leak = leak + 0.5 * (gt - gb) * SpinMap(comp, 0)  # temperature maps
    out = {(0, 0): leak}
    if polarization is not None:
        if len(polarization) != len(components):
            raise ValueError("polarization and components must have the same length")
        scaled = SpinMap(np.zeros(np.shape(components[0]), dtype=complex), 2)
        for pol, gt, gb in zip(polarization, gamma_t, gamma_b):
            scaled = scaled + 0.25 * (gt + gb) * SpinMap(pol, 2)
        out[POLARIZATION] = scaled
    return SignalModel(out)


@systematic(data="any")
def polarization_angle(sky: Sky, delta_rad: float, hwp: bool = False) -> SignalModel:
    """Error ``delta_rad`` on the polarization angle of the detector(s).

    ``delta_rad`` is an error on litebird_sim's ``pol_angle_rad``: without HWP
    the polarizer is seen at ``psi' + alpha``, with the crossing angle ``psi'`` of
    litebird_sim (:func:`~sbm.conventions.litebird_sim_angle`), so the
    polarization is rotated by ``e^{-2i delta}`` at
    :data:`~sbm.conventions.POLARIZATION`, for a single detector and for a pair
    difference whose two detectors share the error; behind a HWP at
    ``2 phi - alpha + psi'``, so it is rotated by ``e^{+2i delta}`` at
    :data:`~sbm.conventions.POLARIZATION_HWP`. There is no template: a rotation
    of P is not separable from P.
    """
    if hwp:
        return SignalModel(
            {POLARIZATION_HWP: (np.exp(2j * delta_rad) - 1.0) * sky.p / 2.0}
        )
    return SignalModel({POLARIZATION: (np.exp(-2j * delta_rad) - 1.0) * sky.p / 2.0})


@systematic(data="any")
def polarization_efficiency(
    sky: Sky,
    eta: float,
    hwp: bool = False,
    pol_angle_rad: float = 0.0,
    eta_b: float | None = None,
) -> SignalModel:
    """Polarization efficiency ``eta`` of the detector(s).

    A detector with a cross-polar leakage ``epsilon`` has the gain
    ``1 + epsilon`` and the polarization efficiency
    ``eta = (1 - epsilon) / (1 + epsilon)``: after the calibration of the gain on
    the intensity its data are ``I + eta (Q cos 2a + U sin 2a)``, with ``a`` the
    angle at which it sees the polarization. The perturbation is
    ``(eta - 1) P / 2`` at the couple of the polarization, with the phase of
    ``pol_angle_rad`` as in :func:`sky_signal`.

    With ``eta_b`` the data are the pair difference ``(d_T - d_B) / 2`` of two
    detectors of efficiencies ``eta`` and ``eta_b`` (without HWP): the
    polarization is scaled by their mean, and their difference leaks no
    intensity (a difference of the gains does, :func:`diff_gain`).

    There is no template: a rescaling of ``P`` is not separable from ``P``.
    Detectors with different efficiencies are solved together with one model
    each (:func:`sbm.map_make`). Behind a HWP most of the efficiency is that of
    the plate (:func:`hwp_mueller`); the same loss must not be given twice.
    """
    if eta_b is not None:
        if hwp:
            raise ValueError("pair differences are modelled without HWP")
        eta = (eta + eta_b) / 2.0
    pol, p = _polarization(sky, hwp, pol_angle_rad)
    return SignalModel({pol: (eta - 1.0) * p / 2.0})


def _powers(model: SignalModel, g1: float, g2: float) -> SignalModel:
    square = model * model
    out = g1 * square
    if g2:
        out = out + g2 * (square * model)
    return out


@systematic(data="any")
def nonlinear_response(model: SignalModel, g1: float, g2: float = 0.0) -> SignalModel:
    """Non-linear response of a detector, ``d + g1 d**2 + g2 d**3``.

    ``model`` is the complete linear signal ``d`` of one detector: the sky
    signal (with the dipole and the foregrounds, if they are in the data), the
    HWP-synchronous signal (:func:`hwp_synchronous_signal`) and any other
    systematic. The function returns the perturbation ``g1 d**2 + g2 d**3``;
    ``g1`` and ``g2`` are in the inverse units of the data and of their square.
    The spin components of the powers are the convolutions of those of ``d``
    (the product of :class:`sbm.SignalModel`), without approximation: the
    harmonics of the HWP mix with each other and with the sky.

    A constant ``A_0`` at ``(0, 0)`` (the loading) turns part of the quadratic
    term into the gain ``2 g1 A_0``, which a calibration absorbs: leave it out
    of ``model`` if ``g1`` is defined around the operating point.

    The pair difference without HWP of two detectors is half the difference of
    their two models, each with its own coefficients; two detectors behind a
    HWP are solved together in the frame of their polarizers
    (:meth:`sbm.HMaps.rotate`).

    There are no fixed templates. The terms at ``(0, k)`` are absorbed by the
    templates ``(0, k)``; the part at the couple of the polarization (a gain
    ``1 + 2 g1 I`` of the polarization, and the leaks) is not. The h-maps must
    hold ``model.required_couples(basis.full)`` of the complete model.
    """
    return _powers(model, g1, g2)


@systematic(data="any")
def filter_response(
    model: SignalModel,
    response,
    hwp_frequency_hz: float,
    assumed=None,
) -> SignalModel:
    """Response of a linear filter (detector time constant, readout) to the
    harmonics of the HWP.

    ``response(f)`` is the complex response of the filter to ``exp(2 pi i f t)``
    (``response(-f)`` is its conjugate), e.g. ``lambda f: 1 / (1 + 2j * np.pi * f
    * tau)`` for a single pole of time constant ``tau``. For a HWP turning at the
    constant frequency ``hwp_frequency_hz`` the component ``(n, m)`` of ``model``,
    the complete signal of the detector, is at the frequency
    :func:`~sbm.conventions.hwp_harmonic_frequency` and is multiplied by the
    response there; the function returns the perturbation. With ``assumed``, the
    response that the analysis deconvolves, the factor is the ratio
    ``response / assumed`` of the true to the assumed response (the error on a
    time constant).

    At the couple of the polarization behind a HWP this is a loss of amplitude
    and a rotation of the polarization, the same in every pixel. The function
    holds the zeroth order in the ratio of the rate of the scan to the frequency
    of the HWP: the delay of the sky signal along the scan and the rotation of
    the crossing angle during the delay are first-order terms that depend on the
    scan. Without HWP (``hwp_frequency_hz = 0``) only the response at zero
    frequency is left. There are no templates.
    """
    components = {}
    for n, m in model.couples:
        f = hwp_harmonic_frequency(m, hwp_frequency_hz)
        factor = complex(response(f))
        if assumed is not None:
            factor = factor / complex(assumed(f))
        if (n, m) == (0, 0):
            if abs(factor.imag) > 1e-12 * abs(factor):
                raise ValueError("the response at zero frequency must be real")
            factor = factor.real
        components[(n, m)] = (factor - 1.0) * model.component(n, m)
    return SignalModel(components)


@systematic(data="any")
def scan_delay(
    sky: Sky,
    response,
    hwp_frequency_hz: float,
    scan_speed_rad_s: float,
    scan_direction_rad: float,
    psi_rate_rad_s: float,
    hwp: bool = False,
    pol_angle_rad: float = 0.0,
    assumed=None,
    step_hz: float = 1e-3,
) -> SignalModel:
    """Delay of the sky signal along the scan by a linear filter (detector time
    constant, readout, timing offset), for a single detector.

    A filter of response ``response(f)`` (as in :func:`filter_response`) acts
    on the component ``(n, m)``, at the frequency ``f_m`` of
    :func:`~sbm.conventions.hwp_harmonic_frequency`, slowly modulated by the
    scan. To first order in the rate of the scan over the width of the filter
    the component ``S`` becomes

        H_m [ S - tau_m dS/dt ] ,   tau_m = (i / 2 pi) H'(f_m) / H_m ,

    with ``H_m = response(f_m)`` and ``dS/dt`` the rate of change of the
    component along the scan, with its factor of the crossing angle. The delay
    ``tau_m`` is ``tau H_m`` for a single pole and ``dt`` for a pure delay
    ``exp(-2 pi i f dt)``; it is complex at the harmonics of the HWP. This
    function returns the term in ``tau_m`` for the sky signal, to be added to
    ``sky_signal`` and to :func:`filter_response` (the term ``H_m - 1``):

    * the sky is sampled at the point displaced by ``tau_m`` times the velocity
      of the scan, against its direction: the gradients ``eth I`` at ``(1, 0)``
      and ``eth P``, ``eth_bar P`` at the couples next to that of the
      polarization, as for a pointing offset but with the same complex factor
      on both gradients of ``P`` (:func:`abs_pointing` has a factor and its
      conjugate);
    * the crossing angle turns during the delay: the polarization is
      multiplied by a phase proportional to ``psi_rate_rad_s`` times ``tau_m``.

    The velocity of the scan and the rate of the crossing angle are taken
    constant in the frame of the detector:

    Args:
        sky: the sky, with its first derivatives.
        response, assumed: the response of the filter and, if the analysis
            deconvolves one, the assumed response (the ratio is then used).
        hwp_frequency_hz: rotation frequency of the HWP (ignored without HWP).
        scan_speed_rad_s: angular speed of the pointing on the sky.
        scan_direction_rad: direction of the motion of the pointing, measured
            from the reference axis of the focal plane as the direction of a
            pointing offset.
        psi_rate_rad_s: rate of change of the crossing angle.
        hwp, pol_angle_rad: as in :func:`sky_signal`.
        step_hz: step of the central difference that gives ``H'``.

    For a scan whose velocity and rate change with time (a spinning and
    precessing satellite) the mean values leave out the varying part; the
    exact projection needs orientation functions weighted by the velocity and
    by the rate. The next order is the square of the rate of the scan over
    the width of the filter. There are no fixed templates.
    """

    def transfer(f):
        value = complex(response(f))
        return value / complex(assumed(f)) if assumed is not None else value

    def delay(m):  # H_m tau_m
        f = hwp_harmonic_frequency(m, hwp_frequency_hz if hwp else 0.0)
        slope = (transfer(f + step_hz) - transfer(f - step_hz)) / (2 * step_hz)
        return 1j / (2 * np.pi) * slope

    pol, p = _polarization(sky, hwp, pol_angle_rad)
    phase = np.exp((2j if hwp else -2j) * pol_angle_rad) if pol_angle_rad else 1.0
    n, m = pol
    lag_i, lag_p = delay(0), delay(m)
    if abs(lag_i.imag) > 1e-9 * max(abs(lag_i), np.finfo(float).tiny):
        raise ValueError("the response must be the conjugate of itself at -f")
    lag_i = lag_i.real
    along = scan_speed_rad_s * phase_factor(scan_direction_rad)
    against = scan_speed_rad_s * phase_factor(-scan_direction_rad)
    # the rate of change of the factor of the crossing angle of the component
    turn = phase_rate(n, psi_rate_rad_s)
    components = {
        (1, 0): lag_i * along / 2.0 * sky.eth_i,
        (n + 1, m): lag_p * along / 4.0 * phase * sky.eth_p,
        (n - 1, m): lag_p * against / 4.0 * phase * sky.eth_bar_p,
        (n, m): -lag_p * turn * p / 2.0,
    }
    if (n - 1, m) == (1, 0):  # without HWP the two terms share the couple
        shared = components.pop((n - 1, m))
        components = {**components, (1, 0): lag_i * along / 2.0 * sky.eth_i + shared}
    return SignalModel(components)
