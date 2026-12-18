"""Every signal model of sbm.systematics against TOD simulated in real space.

Each function of ``sbm.systematics.ALL`` (the sky signal and every systematic) has
one or more cases in ``CASES``:
the full signal model and the TOD of the same signal written without the spin
decomposition (a Taylor expansion of the sky at the offset pointing, the gains,
litebird_sim's Mueller chain, ...). The tests check, for every case, that the
map-maker of the model is the least-squares fit of the TOD in several bases,
that the templates of the systematic absorb its first-order perturbation, that
no function of ``ALL`` lacks a case, and that the documentation lists all of them.

To add a systematic, add its cases here (see "Adding a systematic" in the docs).
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from sbm import systematics as sy
from sbm.basis import Basis
from sbm.hmaps import HMaps
from sbm.map_making import map_make
from sbm.signal_model import SignalModel
from sbm.testing import RealSky, assert_matches_tod, random_samples, tod_from_components

from .test_hwp_convolution import (
    LMAX,
    pencil_beam,
    point_response,
    random_alms,
    sky_maps,
)

NSIDE = 2
NO_HWP_BASES = [
    Basis.qu(hwp=False),
    Basis.iqu(hwp=False),
    Basis.qu(hwp=False).extend([(1, 0), (3, 0)]),
]
HWP_BASES = [
    Basis.iqu(hwp=True),
    Basis.iqu(hwp=True).extend([(1, 0), (3, 4), (1, 4)]),
    Basis.iqu(hwp=True).extend([(1, 1), (3, 5), (1, 3), (0, 4), (0, 2)]),
]


# --------------------------------------------------------------------- #
# Reference TOD written independently of SBM's spin components


def lbs_rotation(angle):
    """litebird_sim's rotation of the Stokes parameters by 2 angle."""
    c, s = np.cos(2 * angle), np.sin(2 * angle)
    return np.array([[1, 0, 0, 0], [0, c, s, 0], [0, -s, c, 0], [0, 0, 0, 1]])


def lbs_mueller_tod(
    real, pixels, psi, phi, harmonics, pol_angle=0.0, pre=None, post=None, detector=None
):
    """litebird_sim's chain det R(chi)^T M(chi) R(chi) R(psi) S, with chi = phi and
    det = (1, cos 2 pol_angle, sin 2 pol_angle, 0); with fixed matrices,
    det post R(chi)^T M(chi) R(chi) pre R(psi) S."""
    if detector is None:
        detector = np.array([1.0, np.cos(2 * pol_angle), np.sin(2 * pol_angle), 0.0])
    pre = np.eye(4) if pre is None else pre
    post = np.eye(4) if post is None else post
    out = np.empty(pixels.size)
    for j, (p, a, b) in enumerate(zip(pixels, psi, phi)):
        mueller = np.zeros((4, 4))
        for k, m_k in harmonics.items():
            mueller += np.real(m_k) if k == 0 else 2 * np.real(m_k * np.exp(1j * k * b))
        stokes = np.array([real.x["I"][p], real.x["Q"][p], real.x["U"][p], 0.0])
        chain = lbs_rotation(b).T @ mueller @ lbs_rotation(b) @ pre @ lbs_rotation(a)
        out[j] = detector @ post @ chain @ stokes
    return out


def lbs_polarizer_tod(real, pixels, angle):
    """Detector seeing the polarization at litebird_sim's angle ``angle``."""
    i, q, u = (real.x[s][pixels] for s in "IQU")
    return i + q * np.cos(2 * angle) + u * np.sin(2 * angle)


def lbs_polarization_tod(real, pixels, angle):
    """The polarized part of :func:`lbs_polarizer_tod`."""
    q, u = real.x["Q"][pixels], real.x["U"][pixels]
    return q * np.cos(2 * angle) + u * np.sin(2 * angle)


def harmonics_tod(phi, harmonics, shift=0.0):
    """``sum_k A_k cos(k phi + theta_k + shift)`` for ``{k: A_k e^{i theta_k}}``."""
    return sum(
        abs(a) * np.cos(k * phi + np.angle(a) + shift) for k, a in harmonics.items()
    )


# --------------------------------------------------------------------- #
# Cases: (systematic, the full model, its TOD)


@dataclass
class Case:
    systematic: Callable
    name: str
    hwp: bool
    build: Callable  # () -> (full SignalModel, tod(pixels, psi, phi))
    absorbed: Callable | None = (
        None  # () -> (base, base + perturbation the templates absorb)
    )

    def __str__(self):
        return self.name


def _pair(real, pixels, psi, gain_t=0.0, gain_b=0.0, **offsets):
    rho_t, chi_t = offsets.get("rho_t", 0.0), offsets.get("chi_t", 0.0)
    rho_b, chi_b = offsets.get("rho_b", 0.0), offsets.get("chi_b", 0.0)
    so = offsets.get("second_order", False)
    psi_b = psi + np.pi / 2
    d_t = real.detector(pixels, psi, rho=rho_t, alpha=psi + chi_t, second_order=so)
    # both offsets from the reference axis of the focal plane, that of T
    d_b = real.detector(pixels, psi_b, rho=rho_b, alpha=psi + chi_b, second_order=so)
    return ((1 + gain_t) * d_t - (1 + gain_b) * d_b) / 2


def cases():
    real = RealSky(NSIDE, seed=1)
    sky = real.sky()
    pair = sy.sky_signal(sky, pair_difference=True)
    single = sy.sky_signal(sky)
    single_hwp = sy.sky_signal(sky, hwp=True)
    out = []

    def add(fn, name, hwp, model, tod, absorbed=None):
        out.append(Case(fn, name, hwp, lambda: (model, tod), absorbed))

    add(
        sy.sky_signal,
        "sky_signal-single",
        False,
        single,
        lambda px, ps, ph: real.detector(px, ps),
    )
    add(
        sy.sky_signal,
        "sky_signal-pair",
        False,
        pair,
        lambda px, ps, ph: _pair(real, px, ps),
    )
    add(
        sy.sky_signal,
        "sky_signal-hwp",
        True,
        single_hwp,
        lambda px, ps, ph: real.detector(px, ps, ph),
    )

    # a polarization angle xi of the detector(s)
    xi = 0.37
    add(
        sy.sky_signal,
        "sky_signal-single-xi",
        False,
        sy.sky_signal(sky, pol_angle_rad=xi),
        lambda px, ps, ph: lbs_polarizer_tod(real, px, ps + xi),
    )
    add(
        sy.sky_signal,
        "sky_signal-pair-xi",
        False,
        sy.sky_signal(sky, pair_difference=True, pol_angle_rad=xi),
        lambda px, ps, ph: (
            lbs_polarizer_tod(real, px, ps + xi)
            - lbs_polarizer_tod(real, px, ps + xi + np.pi / 2)
        )
        / 2,
    )
    add(
        sy.sky_signal,
        "sky_signal-hwp-xi",
        True,
        sy.sky_signal(sky, hwp=True, pol_angle_rad=xi),
        lambda px, ps, ph: lbs_polarizer_tod(real, px, 2 * ph - xi + ps),
    )

    g_t, g_b = 0.013, -0.021
    add(
        sy.diff_gain,
        "diff_gain",
        False,
        pair + sy.diff_gain(sky, g_t, g_b),
        lambda px, ps, ph: _pair(real, px, ps, g_t, g_b),
        lambda: (pair, pair + sy.diff_gain(sky, 0.01, -0.01)),
    )

    comps = [np.random.default_rng(2).standard_normal(real.npix) for _ in range(2)]
    gamma_t, gamma_b = [0.1, -0.03], [0.04, 0.02]

    def bandpass_tod(px, ps, ph):
        leak = sum((gt - gb) * c[px] for gt, gb, c in zip(gamma_t, gamma_b, comps)) / 2
        return _pair(real, px, ps) + leak

    bandpass = pair + sy.bandpass_mismatch(comps, gamma_t, gamma_b)
    add(
        sy.bandpass_mismatch,
        "bandpass_mismatch",
        False,
        bandpass,
        bandpass_tod,
        lambda: (pair, bandpass),
    )

    offsets = {"rho_t": 0.03, "chi_t": 0.4, "rho_b": 0.02, "chi_b": -1.3}
    for so in (False, True):
        model = pair + sy.diff_pointing(sky, 0.03, 0.4, 0.02, -1.3, second_order=so)
        add(
            sy.diff_pointing,
            f"diff_pointing-so{int(so)}",
            False,
            model,
            lambda px, ps, ph, so=so: _pair(real, px, ps, second_order=so, **offsets),
            None if so else (lambda model=model: (pair, model)),
        )

    for fn, direction in (
        (sy.abs_pointing, lambda ps, ph: ps),
        (sy.hwp_wedge, lambda ps, ph: ps + ph),
    ):
        for so in (False, True):
            model = single_hwp + fn(sky, 0.03, 0.7, second_order=so)
            add(
                fn,
                f"{fn.__name__}-so{int(so)}",
                True,
                model,
                lambda px, ps, ph, so=so, d=direction: real.detector(
                    px, ps, ph, rho=0.03, alpha=d(ps, ph) + 0.7, second_order=so
                ),
                None if so else (lambda model=model: (single_hwp, model)),
            )

    ip = single_hwp + sy.hwp_ip(sky, 2e-3, 0.8)
    add(
        sy.hwp_ip,
        "hwp_ip",
        True,
        ip,
        lambda px, ps, ph: real.detector(px, ps, ph)
        + 2e-3 * real.x["I"][px] * np.cos(4 * ph + 0.8),
        lambda: (single_hwp, ip),
    )

    rng = np.random.default_rng(3)
    harmonics = {
        0: sy.IDEAL_HWP + 0.02 * rng.standard_normal((4, 4)),
        2: 0.01 * (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))),
        4: 0.01 * (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))),
    }
    add(
        sy.hwp_mueller,
        "hwp_mueller",
        True,
        single_hwp + sy.hwp_mueller(sky, harmonics),
        lambda px, ps, ph: lbs_mueller_tod(real, px, ps, ph, harmonics),
    )
    add(
        sy.hwp_mueller,
        "hwp_mueller-xi",
        True,
        sy.sky_signal(sky, hwp=True, pol_angle_rad=xi)
        + sy.hwp_mueller(sky, harmonics, pol_angle_rad=xi),
        lambda px, ps, ph: lbs_mueller_tod(real, px, ps, ph, harmonics, xi),
    )

    # ----------------------------------------------------------------- #
    # HWP-synchronous signal, seen by a detector at the polarization angle xi
    npix = real.npix
    unpolarized = {0: 0.4, 2: 0.3 * np.exp(0.5j), 4: 0.2 * np.exp(-1.1j)}
    polarized = {2: 0.25 * np.exp(0.9j), 4: 0.1 * np.exp(0.2j), -1: 0.05 * np.exp(1.3j)}
    single_hwp_xi = sy.sky_signal(sky, hwp=True, pol_angle_rad=xi)
    hwpss = sy.hwp_synchronous_signal(npix, unpolarized, polarized, pol_angle_rad=xi)

    def hwpss_tod(ph):
        return harmonics_tod(ph, unpolarized) + harmonics_tod(ph, polarized, -2 * xi)

    def linear_tod(px, ps, ph):  # the sky and the HWP-synchronous signal
        return lbs_polarizer_tod(real, px, 2 * ph - xi + ps) + hwpss_tod(ph)

    linear = single_hwp_xi + hwpss
    add(sy.hwp_synchronous_signal, "hwp_synchronous_signal", True, linear, linear_tod)

    # non-linear response of the complete linear signal
    g1, g2 = -0.05, 0.02
    add(
        sy.nonlinear_response,
        "nonlinear_response-hwp",
        True,
        linear + sy.nonlinear_response(linear, g1, g2),
        lambda px, ps, ph: (
            lambda d: d + g1 * d**2 + g2 * d**3
        )(linear_tod(px, ps, ph)),
    )
    add(
        sy.nonlinear_response,
        "nonlinear_response-single",
        False,
        single + sy.nonlinear_response(single, g1),
        lambda px, ps, ph: (lambda d: d + g1 * d**2)(real.detector(px, ps)),
    )
    # a pair difference: each detector has its own coefficient
    d_t = sy.sky_signal(sky, pol_angle_rad=xi)
    d_b = sy.sky_signal(sky, pol_angle_rad=xi + np.pi / 2)
    g1_b = 0.03
    add(
        sy.nonlinear_response,
        "nonlinear_response-pair",
        False,
        0.5
        * (
            (d_t + sy.nonlinear_response(d_t, g1))
            - (d_b + sy.nonlinear_response(d_b, g1_b))
        ),
        lambda px, ps, ph: (
            (lambda d: d + g1 * d**2)(lbs_polarizer_tod(real, px, ps + xi))
            - (lambda d: d + g1_b * d**2)(
                lbs_polarizer_tod(real, px, ps + xi + np.pi / 2)
            )
        )
        / 2,
    )

    # gain synchronous with the HWP
    gains = {0: 0.01, 1: 0.02 * np.exp(0.3j), 2: 0.03 * np.exp(-0.7j), 4: 0.015 * np.exp(1.1j)}
    add(
        sy.hwp_synchronous_gain,
        "hwp_synchronous_gain",
        True,
        single_hwp + sy.hwp_synchronous_gain(single_hwp, gains),
        lambda px, ps, ph: (1 + harmonics_tod(ph, gains)) * real.detector(px, ps, ph),
    )

    # error of the HWP angle: the data are those at the true angle phi + epsilon(phi)
    angle_error = {0: 0.02, 1: 0.03 * np.exp(0.4j), 3: 0.01 * np.exp(-0.9j)}
    eps_ip, phase_ip = 2e-3, 0.8
    with_ip = linear + sy.hwp_ip(sky, eps_ip, phase_ip)

    def with_ip_tod(px, ps, ph):
        return linear_tod(px, ps, ph) + eps_ip * real.x["I"][px] * np.cos(
            4 * ph + phase_ip
        )

    add(
        sy.hwp_angle_error,
        "hwp_angle_error",
        True,
        with_ip + sy.hwp_angle_error(with_ip, angle_error),
        lambda px, ps, ph: with_ip_tod(px, ps, ph + harmonics_tod(ph, angle_error)),
    )
    # the mean over a Gaussian jitter of the angle: each harmonic k of the HWP
    # angle is multiplied by exp(-k^2 sigma^2 / 2)
    sigma = 0.05

    def damped(harmonics):
        return {k: a * np.exp(-0.5 * (k * sigma) ** 2) for k, a in harmonics.items()}

    add(
        sy.hwp_angle_error,
        "hwp_angle_error-jitter",
        True,
        linear + sy.hwp_angle_error(linear, jitter_rms_rad=sigma),
        lambda px, ps, ph: (
            real.x["I"][px]
            + np.exp(-8 * sigma**2) * lbs_polarization_tod(real, px, 2 * ph - xi + ps)
            + harmonics_tod(ph, damped(unpolarized))
            + harmonics_tod(ph, damped(polarized), -2 * xi)
        ),
    )

    # a single-pole filter: each harmonic k of the HWP angle is at the frequency
    # k f_hwp, where the filter has the gain 1 / sqrt(1 + w^2) and the phase lag
    # atan(w), with w = 2 pi k f_hwp tau
    tau, tau_assumed, f_hwp = 5e-3, 4e-3, 1.3

    def pole(t):
        return lambda f: 1.0 / (1.0 + 2j * np.pi * f * t)

    def filtered_tod(px, ps, ph, lag_gain):
        def lagged(harmonics):
            out = {}
            for k, a in harmonics.items():
                lag, gain = lag_gain(abs(k))
                out[k] = a * gain * np.exp(-1j * np.sign(k) * lag)
            return out

        lag, gain = lag_gain(4)
        return (
            real.x["I"][px]
            + gain * lbs_polarization_tod(real, px, 2 * ph - xi + ps - lag / 2)
            + harmonics_tod(ph, lagged(unpolarized))
            + harmonics_tod(ph, lagged(polarized), -2 * xi)
        )

    def true_filter(k):
        w = 2 * np.pi * k * f_hwp * tau
        return np.arctan(w), 1 / np.sqrt(1 + w**2)

    def ratio_of_filters(k):
        w, w_a = 2 * np.pi * k * f_hwp * tau, 2 * np.pi * k * f_hwp * tau_assumed
        return np.arctan(w) - np.arctan(w_a), np.sqrt((1 + w_a**2) / (1 + w**2))

    add(
        sy.filter_response,
        "filter_response",
        True,
        linear + sy.filter_response(linear, pole(tau), f_hwp),
        lambda px, ps, ph: filtered_tod(px, ps, ph, true_filter),
    )
    add(
        sy.filter_response,
        "filter_response-assumed",
        True,
        linear + sy.filter_response(linear, pole(tau), f_hwp, assumed=pole(tau_assumed)),
        lambda px, ps, ph: filtered_tod(px, ps, ph, ratio_of_filters),
    )
    add(
        sy.filter_response,
        "filter_response-no-hwp",
        False,
        single + sy.filter_response(single, lambda f: 0.97 / (1.0 + 2j * np.pi * f * tau), 0.0),
        lambda px, ps, ph: 0.97 * real.detector(px, ps),
    )

    # polarization efficiency
    eta, eta_b = 0.93, 0.97
    add(
        sy.polarization_efficiency,
        "polarization_efficiency-single",
        False,
        sy.sky_signal(sky, pol_angle_rad=xi)
        + sy.polarization_efficiency(sky, eta, pol_angle_rad=xi),
        lambda px, ps, ph: real.x["I"][px]
        + eta * lbs_polarization_tod(real, px, ps + xi),
    )
    add(
        sy.polarization_efficiency,
        "polarization_efficiency-hwp",
        True,
        single_hwp_xi + sy.polarization_efficiency(sky, eta, hwp=True, pol_angle_rad=xi),
        lambda px, ps, ph: real.x["I"][px]
        + eta * lbs_polarization_tod(real, px, 2 * ph - xi + ps),
    )
    add(
        sy.polarization_efficiency,
        "polarization_efficiency-pair",
        False,
        sy.sky_signal(sky, pair_difference=True, pol_angle_rad=xi)
        + sy.polarization_efficiency(sky, eta, pol_angle_rad=xi, eta_b=eta_b),
        lambda px, ps, ph: (
            eta * lbs_polarization_tod(real, px, ps + xi)
            - eta_b * lbs_polarization_tod(real, px, ps + xi + np.pi / 2)
        )
        / 2,
    )

    # fixed Mueller matrices before and after the HWP, and a general detector
    pre = np.eye(4) + 0.03 * rng.standard_normal((4, 4))
    post = np.eye(4) + 0.03 * rng.standard_normal((4, 4))
    response = np.array([1.02, 0.9 * np.cos(2 * xi), 0.9 * np.sin(2 * xi), 0.05])
    add(
        sy.hwp_mueller,
        "hwp_mueller-pre-post",
        True,
        single_hwp_xi + sy.hwp_mueller(sky, harmonics, pol_angle_rad=xi, pre=pre, post=post),
        lambda px, ps, ph: lbs_mueller_tod(
            real, px, ps, ph, harmonics, xi, pre=pre, post=post
        ),
    )
    add(
        sy.hwp_mueller,
        "hwp_mueller-detector",
        True,
        single_hwp_xi
        + sy.hwp_mueller(
            sky, harmonics, pol_angle_rad=xi, pre=pre, post=post, detector=response
        ),
        lambda px, ps, ph: lbs_mueller_tod(
            real, px, ps, ph, harmonics, pre=pre, post=post, detector=response
        ),
    )

    # bandpass mismatch with polarized components: each component is seen with
    # the gains 1 + gamma_t and 1 + gamma_b by the two detectors
    reals = [RealSky(NSIDE, seed=20 + k) for k in range(2)]
    skies = [r.sky() for r in reals]
    polarized_bandpass = (
        pair
        + sum(sy.sky_signal(s, pair_difference=True) for s in skies)
        + sy.bandpass_mismatch(
            [s.i for s in skies], gamma_t, gamma_b, polarization=[s.p for s in skies]
        )
    )
    add(
        sy.bandpass_mismatch,
        "bandpass_mismatch-polarization",
        False,
        polarized_bandpass,
        lambda px, ps, ph: _pair(real, px, ps)
        + sum(_pair(r, px, ps, gt, gb) for r, gt, gb in zip(reals, gamma_t, gamma_b)),
    )

    # start of the example of docs/source/adding_systematics.rst
    delta = 0.05
    add(
        sy.polarization_angle,
        "polarization_angle-single",
        False,
        single + sy.polarization_angle(sky, delta),
        lambda px, ps, ph: lbs_polarizer_tod(real, px, ps + delta),
    )
    # end of the example
    add(
        sy.polarization_angle,
        "polarization_angle-pair",
        False,
        pair + sy.polarization_angle(sky, delta),
        lambda px, ps, ph: (
            lbs_polarizer_tod(real, px, ps + delta)
            - lbs_polarizer_tod(real, px, ps + np.pi / 2 + delta)
        )
        / 2,
    )
    add(
        sy.polarization_angle,
        "polarization_angle-hwp",
        True,
        single_hwp + sy.polarization_angle(sky, delta, hwp=True),
        lambda px, ps, ph: lbs_polarizer_tod(real, px, 2 * ph - delta + ps),
    )

    # beam: a pencil beam behind a HWP of general Mueller matrix (see test_hwp_convolution)
    alm = random_alms(30)
    matrix = np.array(
        [
            [0.9, 0.04, -0.03, 0.02],
            [0.06, 0.8, -0.07, 0.03],
            [-0.02, 0.05, -0.7, -0.04],
            [0.01, -0.03, 0.02, -0.8],
        ]
    )
    detector = np.array([1.0, 1.0, 0.0, 0.0])
    maps = sky_maps(alm)
    beam_model = sy.beam(
        alm, pencil_beam(detector), NSIDE, range(LMAX + 1), hwp=True, mueller=matrix
    )
    add(
        sy.beam,
        "beam-hwp",
        True,
        beam_model,
        lambda px, ps, ph: np.array(
            [
                point_response(maps[:, p : p + 1], detector, matrix, [a], [b])[0]
                for p, a, b in zip(px, ps, ph)
            ]
        ),
    )
    # pair of detectors with their own beams: pencil beams with different
    # responses, T (g, g eta, 0, 0) and B (1, -1, 0, 0)
    gain, efficiency = 1.1, 0.9
    add(
        sy.pair_beam,
        "pair_beam",
        False,
        sy.pair_beam(
            alm[:3],
            pencil_beam((gain, gain * efficiency, 0.0, 0.0)),
            pencil_beam((1.0, -1.0, 0.0, 0.0)),
            NSIDE,
        ),
        lambda px, ps, ph: (
            (gain - 1) * maps[0][px]
            + (gain * efficiency + 1)
            * (maps[1][px] * np.cos(2 * ps) + maps[2][px] * np.sin(2 * ps))
        )
        / 2,
    )
    # a lobe at zero offset: the crosstalk of a detector at another polarization angle
    add(
        sy.offset_lobe,
        "offset_lobe-hwp",
        True,
        sy.beam(alm[:3], pencil_beam()[:3], NSIDE, (0, 2), hwp=True)
        + sy.offset_lobe(
            alm[:3], pencil_beam()[:3], NSIDE, (0, 2), 0.0, 0.0,
            amplitude=-0.02, pol_angle_rad=xi, hwp=True,
        ),
        lambda px, ps, ph: (
            maps[0][px]
            + maps[1][px] * np.cos(2 * ps + 4 * ph)
            + maps[2][px] * np.sin(2 * ps + 4 * ph)
        )
        - 0.02
        * (
            maps[0][px]
            + maps[1][px] * np.cos(2 * ps + 4 * ph - 2 * xi)
            + maps[2][px] * np.sin(2 * ps + 4 * ph - 2 * xi)
        ),
    )

    # second moments of the beams of a pair: each beam is four points at
    # +/- a along its major axis and +/- b along its minor axis (variances
    # a^2 / 2 and b^2 / 2, no first moment), with the second-order expansion
    def four_points(px, ps, polarizer, a, b, chi):
        return sum(
            real.detector(px, polarizer, rho=r, alpha=ps + chi + turn, second_order=True)
            for r, turn in ((a, 0.0), (a, np.pi), (b, np.pi / 2), (b, -np.pi / 2))
        ) / 4

    a_t, b_t, c_t, a_b, b_b, c_b = 0.04, 0.03, 0.5, 0.035, 0.02, -0.9
    moments = sy.diff_beam_moments(
        sky, a_t**2 / 2, b_t**2 / 2, c_t, a_b**2 / 2, b_b**2 / 2, c_b
    )
    add(
        sy.diff_beam_moments,
        "diff_beam_moments",
        False,
        pair + moments,
        lambda px, ps, ph: (
            four_points(px, ps, ps, a_t, b_t, c_t)
            - four_points(px, ps, ps + np.pi / 2, a_b, b_b, c_b)
        )
        / 2,
        # round beams of opposite excess widths: only the Laplacian of I is left
        lambda: (pair, pair + sy.diff_beam_moments(sky, 1e-3, 1e-3, 0.0, -1e-3, -1e-3, 0.0)),
    )
    # delay along the scan by a filter. The polarization is the envelope
    # z = P e^{-2i psi_pol} times the carrier of the HWP; a filter of response H at
    # the frequency f_c of the carrier gives H (z - tau_c dz/dt), with
    # tau_c = (i / 2 pi) H'(f_c) / H, and the intensity I - tau_0 dI/dt. dz/dt is
    # written with the gradient of the sky along the scan and the rate of psi.
    speed, direction, psi_rate = 0.02, 0.7, 0.3

    def delayed_tod(px, ps, ph, hwp, h_and_lag):
        alpha = ps + direction
        vx, vy = speed * np.cos(alpha), speed * np.sin(alpha)

        def rate(s):  # d/dt along the scan
            return vx * real.d[s, "x"][px] + vy * real.d[s, "y"][px]

        h_0, lag_0 = h_and_lag(0.0)
        f_c = -4 * f_hwp if hwp else 0.0  # the carrier is e^{-4i phi}
        h_c, lag_c = h_and_lag(f_c)
        polarizer = ps - xi if hwp else ps + xi
        factor = np.exp(-2j * polarizer)
        z = (real.x["Q"][px] + 1j * real.x["U"][px]) * factor
        dz = (rate("Q") + 1j * rate("U")) * factor - 2j * psi_rate * z
        carrier = np.exp(-4j * ph) if hwp else 1.0
        return np.real(h_0 * (real.x["I"][px] - lag_0 * rate("I"))) + np.real(
            h_c * (z - lag_c * dz) * carrier
        )

    def pole_and_lag(f):  # single pole: tau_c = tau H
        h = 1.0 / (1.0 + 2j * np.pi * f * tau)
        return h, tau * h

    def offset_and_lag(f):  # pure delay of 3 ms
        return np.exp(-2j * np.pi * f * 3e-3), 3e-3

    for name, hwp, h_and_lag in (
        ("scan_delay-hwp", True, pole_and_lag),
        ("scan_delay-single", False, pole_and_lag),
        ("scan_delay-timing-offset", True, offset_and_lag),
    ):
        base = sy.sky_signal(sky, hwp=hwp, pol_angle_rad=xi)

        def filt(f, h_and_lag=h_and_lag):
            return h_and_lag(f)[0]

        add(
            sy.scan_delay,
            name,
            hwp,
            base
            + sy.filter_response(base, filt, f_hwp if hwp else 0.0)
            + sy.scan_delay(
                sky, filt, f_hwp, speed, direction, psi_rate, hwp=hwp, pol_angle_rad=xi
            ),
            lambda px, ps, ph, hwp=hwp, h_and_lag=h_and_lag: delayed_tod(
                px, ps, ph, hwp, h_and_lag
            ),
        )
    # a beam turning with the HWP: four points at +/- a along its major axis and
    # +/- b along its minor axis, the major axis at psi + phi + axis on the sky
    def turning_beam(px, ps, ph, a, b, axis):
        return sum(
            real.detector(px, ps, ph, rho=r, alpha=ps + ph + axis + turn, second_order=True)
            for r, turn in ((a, 0.0), (a, np.pi), (b, np.pi / 2), (b, -np.pi / 2))
        ) / 4

    add(
        sy.hwp_beam_moments,
        "hwp_beam_moments",
        True,
        single_hwp + sy.hwp_beam_moments(sky, 0.04**2 / 2, 0.025**2 / 2, 0.6),
        lambda px, ps, ph: turning_beam(px, ps, ph, 0.04, 0.025, 0.6),
    )
    # a round beam whose variance per axis follows the HWP angle
    widths = {0: 4e-4, 2: 2e-4 * np.exp(0.7j), 1: 1e-4 * np.exp(-0.4j)}
    add(
        sy.hwp_beam_moments,
        "hwp_beam_moments-width",
        True,
        single_hwp + sy.hwp_beam_moments(sky, width_harmonics=widths),
        lambda px, ps, ph: (
            lambda r: turning_beam(px, ps, ph, r, r, 0.0)
        )(np.sqrt(2 * harmonics_tod(ph, widths))),
    )
    return out


CASES = cases()


@pytest.mark.parametrize("case", CASES, ids=str)
def test_model_matches_tod(case):
    model, tod = case.build()
    samples = random_samples(NSIDE, 60 if case.hwp else 40, seed=7)
    data = tod(*samples)
    for basis in HWP_BASES if case.hwp else NO_HWP_BASES:
        assert_matches_tod(model, data, samples, basis)


@pytest.mark.parametrize("case", CASES, ids=str)
def test_model_is_the_tod_sample_by_sample(case):
    # The model is the expansion of the TOD in the angles: summed with the
    # factors of the convention it gives the TOD of every sample, whatever the
    # scan and the map-maker.
    model, tod = case.build()
    pixels, psi, phi = random_samples(NSIDE, 12, seed=17)
    components = {couple: model.component(*couple) for couple in model.couples}
    data = tod(pixels, psi, phi)
    np.testing.assert_allclose(
        tod_from_components(components, pixels, psi, phi),
        data,
        rtol=1e-9,
        atol=1e-9 * np.max(np.abs(data)),
    )


@pytest.mark.parametrize("case", [c for c in CASES if not c.hwp], ids=str)
def test_models_without_hwp_have_no_hwp_harmonic(case):
    model, _ = case.build()
    assert all(m == 0 for _, m in model.couples), model.couples


@pytest.mark.parametrize("case", [c for c in CASES if c.absorbed is not None], ids=str)
def test_templates_absorb_the_first_order_perturbation(case):
    base, full = case.absorbed()
    templates = case.systematic.templates
    assert templates, f"{case.systematic.__name__} declares no templates"
    samples = random_samples(NSIDE, 60 if case.hwp else 40, seed=8)
    basis = (Basis.iqu(hwp=True) if case.hwp else Basis.qu(hwp=False)).extend(templates)
    couples = (
        full.required_couples(basis.full)
        | base.required_couples(basis.full)
        | {(a[0] - b[0], a[1] - b[1]) for a in basis.full for b in basis.full}
    )
    hm = HMaps.from_samples(NSIDE, *samples, couples=couples)
    with_systematic = map_make((hm, full), basis)
    without = map_make((hm, base), basis)
    np.testing.assert_allclose(with_systematic.iqu[1:], without.iqu[1:], atol=1e-12)


def test_every_exported_function_is_a_registered_systematic():
    exported = {
        getattr(sy, name)
        for name in sy.__all__
        if callable(getattr(sy, name)) and name != "systematic"
    }
    assert exported == set(sy.ALL)
    assert len(sy.ALL) == len(set(sy.ALL))


def test_all_follows_the_path_of_the_signal():
    # The imports of sbm/systematics/__init__.py set this order (Ruff does not sort them).
    assert [f.__name__ for f in sy.ALL] == [
        "sky_signal",
        "diff_pointing",
        "abs_pointing",
        "hwp_wedge",
        "hwp_beam_moments",
        "beam",
        "offset_lobe",
        "pair_beam",
        "diff_beam_moments",
        "hwp_synchronous_signal",
        "hwp_synchronous_gain",
        "hwp_angle_error",
        "hwp_ip",
        "hwp_mueller",
        "diff_gain",
        "bandpass_mismatch",
        "polarization_angle",
        "polarization_efficiency",
        "nonlinear_response",
        "filter_response",
        "scan_delay",
    ]


def test_every_systematic_has_a_case():
    covered = {c.systematic for c in CASES}
    missing = [f.__name__ for f in sy.ALL if f not in covered]
    assert not missing, f"add cases for {missing} to tests/test_systematics.py"
    absorbed = {c.systematic for c in CASES if c.absorbed is not None}
    lacking = [f.__name__ for f in sy.ALL if f.templates and f not in absorbed]
    assert not lacking, f"add a case with `absorbed` for the templates of {lacking}"


def test_every_systematic_is_documented():
    # the table of docs/source/systematics.rst is built from ALL; every function
    # needs its page in the API reference
    text = (Path(__file__).parents[1] / "docs" / "source" / "reference.rst").read_text()
    missing = [
        f.__name__ for f in sy.ALL if f"sbm.systematics.{f.__name__}" not in text
    ]
    assert not missing, f"list {missing} in docs/source/reference.rst"


def test_declaring_a_systematic_again_replaces_it():
    # e.g. when its module is reloaded: same module and qualified name
    before = list(sy.ALL)

    def declare():
        @sy.systematic(data="any")
        def probe(sky):
            return sky

        return probe

    try:
        first, second = declare(), declare()
        assert second in sy.ALL and first not in sy.ALL
        assert len(sy.ALL) == len(before) + 1
    finally:
        sy.ALL[:] = before


def test_declarations():
    for f in sy.ALL:
        assert f.data in sy.DATA
        assert all(isinstance(t, tuple) and len(t) == 2 for t in f.templates)
    assert sy.abs_pointing.templates == ((1, 0), (3, 4), (1, 4))
    assert sy.hwp_wedge.templates == ((1, 1), (3, 5), (1, 3))
    with pytest.raises(ValueError, match="data"):
        sy.systematic(data="unknown")
    with pytest.raises(ValueError, match="couples"):
        sy.systematic(data="any", templates=(0, 4))  # one couple, not a list of couples


# --------------------------------------------------------------------- #
# Relations between the models


@pytest.mark.parametrize(
    "hwp,pair", [(False, False), (False, True), (True, False)], ids=["single", "pair", "hwp"]
)
def test_polarization_angle_is_the_change_of_the_angle_of_the_detector(hwp, pair):
    sky = RealSky(NSIDE, seed=13).sky()
    delta = 0.21
    change = sy.sky_signal(sky, hwp, pair, pol_angle_rad=delta) - sy.sky_signal(
        sky, hwp, pair
    )
    error = sy.polarization_angle(sky, delta, hwp=hwp)
    for c in error.couples:
        np.testing.assert_allclose(change.component(*c), error.component(*c), atol=1e-15)


@pytest.mark.parametrize("xi", [0.0, 0.3, -1.1])
def test_hwp_mueller_of_a_constant_matrix_has_closed_forms(xi):
    # a, b, c, d of the docstring of hwp_mueller; P = Q + iU
    sky = RealSky(NSIDE, seed=14).sky()
    rng = np.random.default_rng(15)
    i, p = np.asarray(sky.i), np.asarray(sky.p)

    def full(matrix):
        return sy.sky_signal(sky, hwp=True, pol_angle_rad=xi) + sy.hwp_mueller(
            sky, {0: matrix}, pol_angle_rad=xi
        )

    m = sy.IDEAL_HWP + 0.05 * rng.standard_normal((4, 4))
    a = (m[1, 1] + m[2, 2]) / 2 + 0.5j * (m[2, 1] - m[1, 2])
    b = (m[1, 1] - m[2, 2]) / 2 + 0.5j * (m[2, 1] + m[1, 2])
    c, d = m[1, 0] + 1j * m[2, 0], m[0, 1] + 1j * m[0, 2]
    expected = {
        (0, 0): m[0, 0] * i,
        (2, 4): np.conj(b) / 2 * np.exp(2j * xi) * p,
        (2, 0): a / 2 * np.exp(-2j * xi) * p,
        (2, 2): np.conj(d) / 2 * p,
        (0, 2): np.conj(c) / 2 * np.exp(2j * xi) * i,
    }
    model = full(m)
    assert sorted(model.couples) == sorted(expected)
    for couple, value in expected.items():
        np.testing.assert_allclose(model.component(*couple), value, atol=1e-15)
    # the ideal HWP and no HWP (the identity)
    ideal = full(sy.IDEAL_HWP)
    assert ideal.couples == sy.sky_signal(sky, hwp=True).couples
    np.testing.assert_allclose(
        ideal.component(2, 4), sy.sky_signal(sky, hwp=True, pol_angle_rad=xi).component(2, 4)
    )
    identity = full(np.eye(4))  # the sum keeps the vanishing polarization behind a HWP
    without = sy.sky_signal(sky, pol_angle_rad=xi)
    for couple in set(identity.couples) | set(without.couples):
        expected = without.component(*couple) if couple in without.couples else 0.0
        np.testing.assert_allclose(identity.component(*couple), expected, atol=1e-15)
    # the TOD of the components with their conjugates is real
    pixels, psi, phi = random_samples(NSIDE, 5, seed=16)
    tod = sum(
        c.map[pixels] * np.exp(-1j * (c.n * psi + c.m * phi)) for c in model.components()
    )
    np.testing.assert_allclose(tod.imag, 0.0, atol=1e-14)


def test_hwp_ip_is_a_case_of_hwp_mueller():
    # The 4f IP in the focal plane, M_QI = eps cos(4 a + phase) and
    # M_UI = eps sin(4 a + phase) (Patanchon et al. 2024), taken to the frame of
    # the HWP, M_hwp(a) = R(a) M_fp(a) R(a)^T, and expanded in harmonics of a.
    sky = RealSky(NSIDE, seed=9).sky()
    eps, phase = 3e-3, 0.7
    alpha = 2 * np.pi * np.arange(64) / 64
    m_fp = np.zeros((alpha.size, 4, 4))
    m_fp[:, 1, 0] = eps * np.cos(4 * alpha + phase)
    m_fp[:, 2, 0] = eps * np.sin(4 * alpha + phase)
    c, s = np.cos(2 * alpha), np.sin(2 * alpha)
    rot = np.zeros((alpha.size, 4, 4))
    rot[:, 0, 0] = rot[:, 3, 3] = 1.0
    rot[:, 1, 1], rot[:, 1, 2], rot[:, 2, 1], rot[:, 2, 2] = c, s, -s, c
    m_hwp = rot @ m_fp @ np.swapaxes(rot, 1, 2)
    harmonics = np.einsum("a,aij->ij", np.exp(-2j * alpha), m_hwp) / alpha.size
    assert np.allclose(np.einsum("a,aij->ij", np.exp(-6j * alpha), m_hwp), 0)
    general, ip = sy.hwp_mueller(sky, {2: harmonics}), sy.hwp_ip(sky, eps, phase)
    assert general.couples == ip.couples == [(0, 4)]
    np.testing.assert_allclose(general.component(0, 4), ip.component(0, 4), atol=1e-17)
    assert sy.hwp_mueller(sky, {0: sy.IDEAL_HWP}).couples == [(0, 0)]
    assert not np.any(sy.hwp_mueller(sky, {0: sy.IDEAL_HWP}).component(0, 0))


def test_hwp_spins_are_consistent():
    # The HWP-IP, the polarization and the temperature term of the wedge are
    # functions of the same angles: IP = 2 pol + 4 wedge_T between spins.
    sky = RealSky(NSIDE, seed=10).sky()
    (ip,) = sy.hwp_ip(sky, 1.0, 0.0).couples
    wedge_t = (1, 1)
    assert sy.hwp_wedge(sky, 1.0, 0.0).component(*wedge_t).any()
    pol = Basis.iqu(hwp=True).polarization
    combination = (2 * pol[0] - 4 * wedge_t[0], 2 * pol[1] - 4 * wedge_t[1])
    assert ip in (combination, (-combination[0], -combination[1]))


def test_product_of_models_is_the_product_of_signals():
    real = RealSky(NSIDE, seed=11)
    sky = real.sky()
    a = sy.sky_signal(sky, hwp=True) + sy.hwp_ip(sky, 0.1, 0.3)
    b = sy.sky_signal(sky) + sy.diff_pointing(sky, 0.1, 0.2, 0.0, 0.0)
    pixels, psi, phi = random_samples(NSIDE, 5, seed=12)

    def tod(model):
        comps = {
            (c.n, c.m): c.map for c in model.components() if (c.n, c.m) in model.couples
        }
        return tod_from_components(comps, pixels, psi, phi)

    np.testing.assert_allclose(tod(a * b), tod(a) * tod(b), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(tod(a * a), tod(a) ** 2, rtol=1e-12, atol=1e-12)


def test_models_add_up():
    sky = RealSky(NSIDE, seed=13).sky()
    both = sy.diff_gain(sky, 0.01, 0.0) + sy.diff_gain(sky, 0.0, -0.01)
    np.testing.assert_allclose(
        both.component(0, 0), sy.diff_gain(sky, 0.01, -0.01).component(0, 0)
    )
    with pytest.raises(ValueError, match="without HWP"):
        sy.sky_signal(sky, hwp=True, pair_difference=True)


# --------------------------------------------------------------------- #
# The systematics that act on a complete model, and their limits


def _assert_same_model(a, b, atol=1e-13):
    for couple in set(a.couples) | set(b.couples):
        np.testing.assert_allclose(
            a.component(*couple), b.component(*couple), atol=atol, err_msg=str(couple)
        )


def test_perturbations_vanish_at_zero_error():
    sky = RealSky(NSIDE, seed=30).sky()
    d = sy.sky_signal(sky, hwp=True) + sy.hwp_synchronous_signal(
        sky.npix, {2: 0.3}, {4: 0.1j}
    )
    zero = SignalModel({(0, 0): np.zeros(sky.npix)})
    for perturbation in (
        sy.hwp_synchronous_signal(sky.npix),
        sy.hwp_synchronous_gain(d, {}),
        sy.hwp_angle_error(d),
        sy.hwp_angle_error(d, {0: 0.0, 2: 0.0}),
        sy.nonlinear_response(d, 0.0),
        sy.filter_response(d, lambda f: 1.0, 1.0),
        sy.filter_response(d, lambda f: 1 / (1 + 0.1j * f), 1.0, lambda f: 1 / (1 + 0.1j * f)),
        sy.polarization_efficiency(sky, 1.0, hwp=True),
        sy.polarization_efficiency(sky, 1.0, eta_b=1.0),
        sy.hwp_mueller(sky, {0: sy.IDEAL_HWP}, pre=np.eye(4), post=np.eye(4)),
    ):
        _assert_same_model(perturbation, zero)


def test_invalid_arguments_raise():
    sky = RealSky(NSIDE, seed=30).sky()
    d = sy.sky_signal(sky, hwp=True)
    with pytest.raises(ValueError, match="real"):
        sy.hwp_synchronous_signal(sky.npix, {0: 1j})
    with pytest.raises(ValueError, match="integers"):
        sy.hwp_synchronous_signal(sky.npix, {-2: 1.0})
    with pytest.raises(ValueError, match="integers"):
        sy.hwp_synchronous_gain(d, {1.5: 0.1})
    with pytest.raises(ValueError, match="real"):
        sy.hwp_angle_error(d, {0: 0.1j})
    with pytest.raises(ValueError, match="without HWP"):
        sy.polarization_efficiency(sky, 0.9, hwp=True, eta_b=0.8)
    with pytest.raises(ValueError, match="zero frequency"):
        sy.filter_response(d, lambda f: 1j, 1.0)
    with pytest.raises(ValueError, match="4x4"):
        sy.hwp_mueller(sky, {0: sy.IDEAL_HWP}, pre=np.eye(3))
    with pytest.raises(ValueError, match="four"):
        sy.hwp_mueller(sky, {0: sy.IDEAL_HWP}, detector=[1.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="same length"):
        sy.bandpass_mismatch([sky.i], [0.1], [0.2], polarization=[sky.p, sky.p])


def test_a_constant_hwp_angle_offset_rotates_the_polarization():
    # the HWP at phi + e modulates the polarization at 4 e further: for the sky
    # alone this is an error -2 e on the polarization angle of the detector
    sky = RealSky(NSIDE, seed=31).sky()
    d, offset = sy.sky_signal(sky, hwp=True), 0.04
    _assert_same_model(
        sy.hwp_angle_error(d, {0: offset}),
        sy.polarization_angle(sky, -2 * offset, hwp=True),
    )


def test_the_4f_gain_leaks_the_intensity_like_the_hwp_ip():
    sky = RealSky(NSIDE, seed=32).sky()
    amplitude, phase = 4e-3, 0.6
    gain = sy.hwp_synchronous_gain(
        sy.sky_signal(sky, hwp=True), {4: amplitude * np.exp(1j * phase)}
    )
    np.testing.assert_allclose(
        gain.component(0, 4), sy.hwp_ip(sky, amplitude, phase).component(0, 4), atol=1e-16
    )


def test_fixed_matrices_are_an_effective_hwp_matrix():
    # R(phi)^T R(phi) = 1: the fixed matrices move into the matrix of the HWP,
    # M_eff(phi) = R post R^T M(phi) R pre R^T, whose harmonics are computed here
    # on a grid of phi and given to the chain without fixed matrices
    sky = RealSky(NSIDE, seed=33).sky()
    rng = np.random.default_rng(34)
    pre = np.eye(4) + 0.05 * rng.standard_normal((4, 4))
    post = np.eye(4) + 0.05 * rng.standard_normal((4, 4))
    harmonics = {
        0: sy.IDEAL_HWP + 0.02 * rng.standard_normal((4, 4)),
        2: 0.01 * (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))),
    }
    size = 64
    phi = 2 * np.pi * np.arange(size) / size
    effective = np.empty((size, 4, 4))
    for j, b in enumerate(phi):
        mueller = harmonics[0] + 2 * np.real(harmonics[2] * np.exp(2j * b))
        r = lbs_rotation(b)
        effective[j] = r @ post @ r.T @ mueller @ r @ pre @ r.T
    moved = {
        k: np.einsum("a,aij->ij", np.exp(-1j * k * phi), effective) / size
        for k in range(11)
    }
    moved[0] = moved[0].real
    _assert_same_model(
        sy.hwp_mueller(sky, harmonics, pol_angle_rad=0.3, pre=pre, post=post),
        sy.hwp_mueller(sky, moved, pol_angle_rad=0.3),
    )


def test_limits_of_the_fixed_matrices_and_of_the_detector_response():
    sky = RealSky(NSIDE, seed=35).sky()
    xi, delta, eta = 0.3, 0.07, 0.94
    ideal = {0: sy.IDEAL_HWP}
    # a rotation after the HWP is an error on the polarization angle of the detector
    _assert_same_model(
        sy.hwp_mueller(sky, ideal, pol_angle_rad=xi, post=lbs_rotation(delta)),
        sy.sky_signal(sky, hwp=True, pol_angle_rad=xi + delta)
        - sy.sky_signal(sky, hwp=True, pol_angle_rad=xi),
    )
    # a depolarization after the HWP, or in the response of the detector, is a
    # polarization efficiency
    efficiency = sy.polarization_efficiency(sky, eta, hwp=True, pol_angle_rad=xi)
    _assert_same_model(
        sy.hwp_mueller(sky, ideal, pol_angle_rad=xi, post=np.diag([1, eta, eta, eta])),
        efficiency,
    )
    response = [1.0, eta * np.cos(2 * xi), eta * np.sin(2 * xi), 0.0]
    _assert_same_model(
        sy.hwp_mueller(sky, ideal, pol_angle_rad=xi, detector=response), efficiency
    )
    # a cross-polar leakage epsilon: the gain 1 + epsilon and the efficiency
    # (1 - epsilon) / (1 + epsilon)
    eps = 0.02
    leaky = np.array([1.0, np.cos(2 * xi), np.sin(2 * xi), 0.0]) + eps * np.array(
        [1.0, -np.cos(2 * xi), -np.sin(2 * xi), 0.0]
    )
    full = sy.sky_signal(sky, hwp=True, pol_angle_rad=xi)
    _assert_same_model(
        full + sy.hwp_mueller(sky, ideal, pol_angle_rad=xi, detector=leaky),
        (1 + eps)
        * (
            full
            + sy.polarization_efficiency(
                sky, (1 - eps) / (1 + eps), hwp=True, pol_angle_rad=xi
            )
        ),
    )


def test_the_mean_over_a_jitter_of_the_hwp_angle():
    # Monte Carlo of the TOD with a Gaussian error of the HWP angle against the
    # model of its mean effect
    sky = RealSky(NSIDE, seed=36).sky()
    sigma, n = 0.1, 20000
    d = sy.sky_signal(sky, hwp=True) + sy.hwp_synchronous_signal(sky.npix, {2: 0.5, 4: 0.3j})
    mean = d + sy.hwp_angle_error(d, jitter_rms_rad=sigma)
    rng = np.random.default_rng(37)
    pixels = np.full(n, 5)
    for psi, phi in ((0.3, 1.1), (-2.0, 0.4)):
        draws = tod_from_components(
            {c: d.component(*c) for c in d.couples},
            pixels,
            np.full(n, psi),
            phi + sigma * rng.standard_normal(n),
        )
        expected = tod_from_components(
            {c: mean.component(*c) for c in mean.couples},
            pixels[:1],
            np.array([psi]),
            np.array([phi]),
        )[0]
        assert abs(draws.mean() - expected) < 5 * draws.std() / np.sqrt(n)


def test_templates_absorb_the_hwp_synchronous_signal():
    # the couples (0, k) of its harmonics absorb it exactly, and without them the
    # polarization changes
    real = RealSky(NSIDE, seed=38)
    sky = real.sky()
    base = sy.sky_signal(sky, hwp=True)
    full = base + sy.hwp_synchronous_signal(sky.npix, {0: 0.2, 2: 0.3, 4: 0.1j}, {2: 0.2})
    samples = random_samples(NSIDE, 60, seed=39)
    for templates, absorbed in (([(0, 2), (0, 4)], True), ([], False)):
        basis = Basis.iqu(hwp=True).extend(templates)
        couples = full.required_couples(basis.full) | {
            (a[0] - b[0], a[1] - b[1]) for a in basis.full for b in basis.full
        }
        hm = HMaps.from_samples(NSIDE, *samples, couples=couples)
        change = map_make((hm, full), basis).iqu[1:] - map_make((hm, base), basis).iqu[1:]
        assert (np.max(np.abs(change)) < 1e-12) == absorbed
