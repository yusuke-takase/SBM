"""Band averages against the sum over frequencies of the TOD.

The reference TOD are those of each frequency, written in litebird_sim's
angles, summed with the weights of the bandpass and of the spectrum of each
component of the sky.
"""

import numpy as np
import pytest

from sbm import systematics as sy
from sbm.bandpass import band_average, effective_polarization_angle
from sbm.basis import Basis
from sbm.testing import RealSky, assert_matches_tod, random_samples

from .test_systematics import lbs_mueller_tod, lbs_polarization_tod, lbs_rotation

NSIDE = 2
NU = np.linspace(85.0, 115.0, 31)  # a 30 % band
TAU = 1.0 + 0.2 * np.cos(2 * np.pi * (NU - 85.0) / 9.0)  # a rippled bandpass
SPECTRA = [np.ones_like(NU), (NU / 100.0) ** 3.5, (NU / 100.0) ** -3.0]


def weights(spectrum):
    w = TAU * spectrum
    step = np.gradient(NU)
    step[[0, -1]] /= 2  # trapezoidal rule on the uniform grid
    return w * step / np.sum(w * step)


@pytest.fixture(scope="module")
def components():
    return [RealSky(NSIDE, seed=40 + k) for k in range(len(SPECTRA))]


def test_band_average_of_a_constant_and_of_a_flat_band():
    matrix = np.arange(16.0).reshape(4, 4)
    constant = np.broadcast_to(matrix, (NU.size, 4, 4))
    np.testing.assert_allclose(band_average(constant, NU, TAU, SPECTRA[1]), matrix)
    np.testing.assert_allclose(
        band_average(NU, NU, np.ones_like(NU), np.ones_like(NU)), 100.0
    )
    for spectrum in SPECTRA:
        np.testing.assert_allclose(
            band_average(NU**2, NU, TAU, spectrum), np.sum(weights(spectrum) * NU**2)
        )
    with pytest.raises(ValueError, match="increasing"):
        band_average(NU, NU[::-1], TAU, SPECTRA[0])
    with pytest.raises(ValueError, match="zero"):
        band_average(NU, NU, TAU, 0 * NU)
    with pytest.raises(ValueError, match="first axis"):
        band_average(NU[:5], NU, TAU, SPECTRA[0])


def test_mueller_matrix_that_changes_with_frequency(components):
    # a HWP whose retardance and 2f harmonic change across the band: one
    # averaged matrix per component of the sky, not one for all
    rng = np.random.default_rng(1)
    x = (NU - 100.0) / 15.0
    m0 = sy.IDEAL_HWP + 0.05 * x[:, None, None] * rng.standard_normal((4, 4))
    m2 = 0.02 * (1 + x)[:, None, None] * (
        rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    )
    samples = random_samples(NSIDE, 60, seed=2)

    def tod(px, ps, ph):
        return sum(
            w * lbs_mueller_tod(real, px, ps, ph, {0: m0[j], 2: m2[j]})
            for real, spectrum in zip(components, SPECTRA)
            for j, w in enumerate(weights(spectrum))
        )

    def model(spectra):
        return sum(
            sy.sky_signal(real.sky(), hwp=True)
            + sy.hwp_mueller(
                real.sky(),
                {0: band_average(m0, NU, TAU, s), 2: band_average(m2, NU, TAU, s)},
            )
            for real, s in zip(components, spectra)
        )

    data = tod(*samples)
    assert_matches_tod(model(SPECTRA), data, samples, Basis.iqu(hwp=True))
    with pytest.raises(AssertionError):  # the same matrix for every component
        assert_matches_tod(model([SPECTRA[0]] * 3), data, samples, Basis.iqu(hwp=True))


@pytest.mark.parametrize("hwp", [False, True], ids=["no-hwp", "hwp"])
def test_polarization_angle_that_changes_with_frequency(components, hwp):
    # the average of the phase factor is an effective angle and an efficiency
    xi = 0.3
    delta = np.radians(5.0) * np.sin(2 * np.pi * (NU - 85.0) / 12.0) + 0.02 * (NU - 100.0) / 15
    samples = random_samples(NSIDE, 60 if hwp else 40, seed=3)

    def seen(ps, ph, angle):  # litebird_sim: psi + xi, or 2 phi - xi + psi
        return 2 * ph - angle + ps if hwp else ps + angle

    def tod(px, ps, ph):
        return sum(
            real.x["I"][px]
            + sum(
                w * lbs_polarization_tod(real, px, seen(ps, ph, xi + delta[j]))
                for j, w in enumerate(weights(spectrum))
            )
            for real, spectrum in zip(components, SPECTRA)
        )

    def model(with_efficiency):
        out = []
        for real, spectrum in zip(components, SPECTRA):
            sky = real.sky()
            angle, eta = effective_polarization_angle(delta, NU, TAU, spectrum)
            assert eta < 1
            term = sy.sky_signal(sky, hwp=hwp, pol_angle_rad=xi + angle)
            if with_efficiency:
                term = term + sy.polarization_efficiency(
                    sky, eta, hwp=hwp, pol_angle_rad=xi + angle
                )
            out.append(term)
        return sum(out)

    data = tod(*samples)
    assert_matches_tod(model(True), data, samples, Basis.iqu(hwp=hwp))
    with pytest.raises(AssertionError):  # the angle alone misses the efficiency
        assert_matches_tod(model(False), data, samples, Basis.iqu(hwp=hwp))


def test_a_rotation_after_the_hwp_averaged_as_a_matrix(components):
    # the same angle given as a matrix after the HWP is averaged exactly, since
    # the data are linear in the matrix
    delta = np.radians(5.0) * np.sin(2 * np.pi * (NU - 85.0) / 12.0)
    real, sky = components[1], components[1].sky()
    rotations = np.array([lbs_rotation(d) for d in delta])
    angle, eta = effective_polarization_angle(delta, NU, TAU, SPECTRA[1])
    by_matrix = sy.hwp_mueller(
        sky, {0: sy.IDEAL_HWP}, post=band_average(rotations, NU, TAU, SPECTRA[1])
    )
    by_angle = (
        sy.sky_signal(sky, hwp=True, pol_angle_rad=angle)
        + sy.polarization_efficiency(sky, eta, hwp=True, pol_angle_rad=angle)
        - sy.sky_signal(sky, hwp=True)
    )
    for couple in by_angle.couples:
        np.testing.assert_allclose(
            by_matrix.component(*couple), by_angle.component(*couple), atol=1e-13
        )
    assert real.npix == sky.npix
