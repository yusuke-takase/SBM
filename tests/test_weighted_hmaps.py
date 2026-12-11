"""Data of the form ``w(t) d``: weighted orientation functions.

A quantity ``w`` of each sample (a gain that changes with time or with the
phase of the spin, the velocity of the scan) times a signal model is projected
with the orientation functions weighted by ``w``, which enter only the
right-hand side of the map-maker. The reference is the least-squares fit of the
TOD written sample by sample.
"""

import numpy as np
import pytest

from sbm import systematics as sy
from sbm.basis import Basis
from sbm.hmaps import HMaps
from sbm.map_making import MapMaker, map_make, orientation_matrix
from sbm.testing import RealSky, least_squares, random_samples

NSIDE = 2
XI = 0.3


def couples_of(models, basis):
    out = {(a[0] - b[0], a[1] - b[1]) for a in basis.full for b in basis.full}
    for model in models:
        out |= model.required_couples(basis.full)
    return out


def assert_solution(result, tod, samples, basis, npix):
    expected = least_squares(tod, *samples, basis.couples, npix)
    for couple in basis.couples:
        np.testing.assert_allclose(
            result.component(*couple), expected[couple], rtol=1e-9, atol=1e-9
        )


def test_weighted_h_maps_are_weighted_averages():
    pixels, psi, phi = random_samples(NSIDE, 10, seed=1)
    w = np.random.default_rng(2).standard_normal(pixels.size)
    hm = HMaps.from_samples(NSIDE, pixels, psi, phi, couples=[(2, 4), (0, 4)], weights=w)
    assert hm.weighted and not HMaps.from_samples(NSIDE, pixels, psi).weighted
    for p in (0, 17):
        sel = pixels == p
        np.testing.assert_allclose(hm.h(0, 0)[p], w[sel].mean())
        np.testing.assert_allclose(
            hm.h(2, 4)[p], np.mean(w[sel] * np.exp(1j * (2 * psi[sel] + 4 * phi[sel])))
        )
        np.testing.assert_allclose(hm.h(-2, -4)[p], np.conj(hm.h(2, 4)[p]))
    assert hm.rotate(0.2).weighted
    with pytest.raises(ValueError, match="weighted"):
        orientation_matrix(hm, Basis.iqu(hwp=True))
    with pytest.raises(ValueError, match="unweighted"):
        map_make((hm, sy.sky_signal(RealSky(NSIDE, 1).sky(), hwp=True)), Basis.iqu(hwp=True))
    with pytest.raises(ValueError, match="combined"):
        HMaps.combine([hm, hm])
    with pytest.raises(ValueError, match="one value per sample"):
        HMaps.from_samples(NSIDE, pixels, psi, weights=w[:-1])
    assert MapMaker.__init__  # MapMaker takes the unweighted h-maps only


@pytest.mark.parametrize("hwp", [False, True], ids=["no-hwp", "hwp"])
def test_gain_modulated_with_the_phase_of_the_spin(hwp):
    real = RealSky(NSIDE, seed=3)
    sky = real.sky()
    basis = Basis.iqu(hwp=hwp)
    samples = random_samples(NSIDE, 40, seed=4)
    pixels, psi, phi = samples
    rng = np.random.default_rng(5)
    # the phase of the spin covers a range that depends on the pixel
    spin_phase = 0.1 * pixels + rng.uniform(0, 1.5, pixels.size)
    gain = 0.03 * np.cos(spin_phase + 0.4) - 0.02 * np.cos(2 * spin_phase)
    d = sy.sky_signal(sky, hwp=hwp)
    tod = (1 + gain) * real.detector(pixels, psi, phi if hwp else None)
    couples = couples_of([d], basis)
    hm = HMaps.from_samples(NSIDE, *samples, couples=couples)
    weighted = HMaps.from_samples(NSIDE, *samples, couples=couples, weights=gain)
    assert_solution(map_make([(hm, d), (weighted, d)], basis), tod, samples, basis, real.npix)
    # the mean gain of each pixel is not enough: the gain is correlated with the angles
    mean = map_make((hm, d), basis)
    scaled = (1 + weighted.h(0, 0).real) * mean.component(*basis.polarization)
    exact = map_make([(hm, d), (weighted, d)], basis).component(*basis.polarization)
    assert np.max(np.abs(scaled - exact)) > 1e-3


def test_gains_of_periods_of_observation():
    # three periods with their own gain: one weight, or one h-map per period
    real = RealSky(NSIDE, seed=6)
    sky, basis = real.sky(), Basis.iqu(hwp=False)
    d = sy.sky_signal(sky)
    gains = (0.01, -0.02, 0.03)
    chunks = [random_samples(NSIDE, 12, seed=7 + k) for k in range(3)]
    samples = tuple(np.concatenate([c[k] for c in chunks]) for k in range(3))
    gain = np.concatenate([np.full(c[0].size, g) for c, g in zip(chunks, gains)])
    tod = (1 + gain) * real.detector(samples[0], samples[1])
    couples = couples_of([d], basis)
    hm = HMaps.from_samples(NSIDE, *samples, couples=couples)
    weighted = HMaps.from_samples(NSIDE, *samples, couples=couples, weights=gain)
    by_weight = map_make([(hm, d), (weighted, d)], basis)
    assert_solution(by_weight, tod, samples, basis, real.npix)
    by_period = map_make(
        [
            (HMaps.from_samples(NSIDE, *c, couples=couples), (1 + g) * d)
            for c, g in zip(chunks, gains)
        ],
        basis,
    )
    np.testing.assert_allclose(by_period.solution, by_weight.solution, atol=1e-12)


def test_delay_along_a_scan_whose_velocity_changes():
    # the velocity of the scan, in the frame of the detector, and the rate of the
    # crossing angle change from sample to sample: weights v cos(chi), v sin(chi)
    # and the rate, with the models of the unit velocities and of the unit rate
    real = RealSky(NSIDE, seed=10)
    sky, basis = real.sky(), Basis.iqu(hwp=True)
    samples = random_samples(NSIDE, 60, seed=11)
    pixels, psi, phi = samples
    rng = np.random.default_rng(12)
    speed = 0.02 * (1 + 0.5 * rng.uniform(-1, 1, pixels.size))
    direction = 0.7 + rng.uniform(-1, 1, pixels.size)
    psi_rate = 0.3 * rng.standard_normal(pixels.size)
    tau, f_hwp = 5e-3, 1.3

    def pole(f):
        return 1.0 / (1.0 + 2j * np.pi * f * tau)

    # the envelope z = P e^{-2i (psi - xi)} on the carrier e^{-4i phi}, at -4 f_hwp:
    # H (z - tau_c dz/dt) with tau_c = tau H for a single pole; I - tau dI/dt
    alpha = psi + direction
    vx, vy = speed * np.cos(alpha), speed * np.sin(alpha)

    def rate(s):
        return vx * real.d[s, "x"][pixels] + vy * real.d[s, "y"][pixels]

    h_c = pole(-4 * f_hwp)
    factor = np.exp(-2j * (psi - XI))
    z = (real.x["Q"][pixels] + 1j * real.x["U"][pixels]) * factor
    dz = (rate("Q") + 1j * rate("U")) * factor - 2j * psi_rate * z
    tod = (real.x["I"][pixels] - tau * rate("I")) + np.real(
        h_c * (z - tau * h_c * dz) * np.exp(-4j * phi)
    )

    base = sy.sky_signal(sky, hwp=True, pol_angle_rad=XI)
    response = base + sy.filter_response(base, pole, f_hwp)

    def unit(speed, direction, rate):
        return sy.scan_delay(
            sky, pole, f_hwp, speed, direction, rate, hwp=True, pol_angle_rad=XI
        )

    terms = [
        (speed * np.cos(direction), unit(1.0, 0.0, 0.0)),
        (speed * np.sin(direction), unit(1.0, np.pi / 2, 0.0)),
        (psi_rate, unit(0.0, 0.0, 1.0)),
    ]
    couples = couples_of([response] + [m for _, m in terms], basis)
    hm = HMaps.from_samples(NSIDE, *samples, couples=couples)
    data = [(hm, response)] + [
        (HMaps.from_samples(NSIDE, *samples, couples=couples, weights=w), m)
        for w, m in terms
    ]
    exact = map_make(data, basis)
    assert_solution(exact, tod, samples, basis, real.npix)
    # the mean velocity and rate in the frame of the detector leave a residual
    mean = response + sy.scan_delay(
        sky, pole, f_hwp, 0.02, 0.7, 0.0, hwp=True, pol_angle_rad=XI
    )
    approximate = map_make((hm, mean), basis)
    ideal = map_make((hm, response), basis)
    change = np.max(np.abs(exact.component(2, 4) - ideal.component(2, 4)))
    error = np.max(np.abs(approximate.component(2, 4) - exact.component(2, 4)))
    assert change > 0 and error > 0.02 * change
