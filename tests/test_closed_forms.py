"""Closed forms derived by hand, for cases simple enough to be solved on paper.

The reference TOD of the other tests are written by the same rules as the
models they check. Here the expected values are formulas that do not go through
a TOD: the transfer function of a Gaussian beam for a sky of a single
multipole, the least squares of a scan with a few crossing angles solved by
hand, and the powers of a pure sinusoid.
"""

import healpy as hp
import numpy as np
import pytest

from sbm import beam as sbm_beam
from sbm import conventions as cv
from sbm import systematics as sy
from sbm.basis import Basis
from sbm.hmaps import HMaps
from sbm.map_making import map_make
from sbm.sky import Sky
from sbm.testing import RealSky

NSIDE = 8


def single_multipole_alm(ell, seed):
    lmax = ell
    rng = np.random.default_rng(seed)
    size = hp.Alm.getsize(lmax)
    alm = rng.standard_normal((3, size)) + 1j * rng.standard_normal((3, size))
    degree, order = hp.Alm.getlm(lmax)
    alm[:, order == 0] = alm[:, order == 0].real
    alm[:, degree != ell] = 0
    return alm


@pytest.mark.parametrize("ell", [2, 5, 9])
def test_the_widening_of_a_round_beam_on_a_single_multipole(ell):
    # A round Gaussian beam of variance sigma^2 per axis multiplies the multipole
    # ell of the intensity by exp(-x), x = ell (ell + 1) sigma^2 / 2, and that of
    # the polarization by exp(-x_p), x_p = (ell (ell + 1) - 4) sigma^2 / 2. The
    # second moments keep the first order, -x and -x_p; the difference with the
    # convolution is the rest of the exponential, x^2 / 2 at leading order.
    alm = single_multipole_alm(ell, seed=ell)
    sky = Sky.from_alm(alm, NSIDE)
    i, half_p = np.asarray(sky.i), np.asarray(sky.p) / 2
    pol = Basis.iqu(hwp=True).polarization
    for sigma in (2e-3, 1e-2, 3e-2):
        x = ell * (ell + 1) * sigma**2 / 2
        x_p = (ell * (ell + 1) - 4) * sigma**2 / 2
        moments = sy.hwp_beam_moments(sky, sigma**2, sigma**2)
        for couple in set(moments.couples) - {(0, 0), pol}:  # no ellipticity
            assert not np.any(moments.component(*couple))
        np.testing.assert_allclose(moments.component(0, 0), -x * i, atol=1e-12)
        np.testing.assert_allclose(moments.component(*pol), -x_p * half_p, atol=1e-12)

        fwhm = sigma * np.sqrt(8 * np.log(2.0))
        convolved = sy.beam(alm, sbm_beam.gaussian(fwhm, ell), NSIDE, (0, 2), hwp=True)
        np.testing.assert_allclose(convolved.component(0, 0), np.exp(-x) * i, atol=1e-12)
        np.testing.assert_allclose(
            convolved.component(*pol), np.exp(-x_p) * half_p, atol=1e-12
        )
        # what the expansion leaves out, relative to the signal
        left_out = np.exp(-x) - (1 - x)
        np.testing.assert_allclose(left_out, x**2 / 2, rtol=x)


@pytest.mark.parametrize("angles", [(0.3,), (0.3, 1.0), (-0.4, 0.9, 2.2), (0.7, 0.7 + np.pi / 2)])
def test_the_leak_of_a_4f_signal_for_a_scan_solved_by_hand(angles):
    # Every pixel is seen at the crossing angles psi_j, each with the HWP angles
    # of a full turn. With u = 2 psi + 4 phi the regressors 1, cos u and sin u are
    # orthogonal, of norms 1, 1/2 and 1/2, so the least squares are projections:
    # a signal A cos(4 phi + theta) = A cos(u + theta - 2 psi) adds
    #   Q = A mean_j cos(theta - 2 psi_j),  U = -A mean_j sin(theta - 2 psi_j),
    # i.e. P = A e^{-i theta} mean_j e^{2 i psi_j}, and nothing to I. Two
    # orthogonal crossing angles cancel it.
    real = RealSky(2, seed=40)
    sky = real.sky()
    amplitude, theta = 0.7, 0.45
    turn = 2 * np.pi * np.arange(12) / 12
    psi, phi = (a.ravel() for a in np.meshgrid(np.array(angles), turn, indexing="ij"))
    pixels = np.repeat(np.arange(sky.npix), psi.size)
    psi, phi = np.tile(psi, sky.npix), np.tile(phi, sky.npix)

    basis = Basis.iqu(hwp=True)
    base = sy.sky_signal(sky, hwp=True)
    full = base + sy.hwp_synchronous_signal(
        sky.npix, {4: amplitude * np.exp(1j * theta)}
    )
    hm = HMaps.from_samples(
        2, pixels, psi, phi, couples=full.required_couples(basis.full)
    )
    change = map_make((hm, full), basis).iqu - map_make((hm, base), basis).iqu
    expected = amplitude * np.exp(-1j * theta) * np.mean(np.exp(2j * np.array(angles)))
    np.testing.assert_allclose(change[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(change[1], expected.real, atol=1e-12)
    np.testing.assert_allclose(change[2], expected.imag, atol=1e-12)
    if len(angles) == 2 and np.isclose(angles[1] - angles[0], np.pi / 2):
        assert abs(expected) < 1e-15


def test_the_powers_of_a_pure_sinusoid():
    # d = A cos x, x = 2 phi + a:
    #   d^2 = A^2 / 2 + A^2 / 2 cos 2x,
    #   d^3 = 3 A^3 / 4 cos x + A^3 / 4 cos 3x.
    # A term B cos(k phi + b) is B / 2 times the phase factor of b at (0, k).
    npix, amplitude, a, g1, g2 = 12, 0.8, 0.6, -0.05, 0.02
    line = sy.hwp_synchronous_signal(npix, {2: amplitude * np.exp(1j * a)})
    model = sy.nonlinear_response(line, g1, g2)
    expected = {
        (0, 0): g1 * amplitude**2 / 2,
        (0, 4): g1 * amplitude**2 / 4 * cv.phase_factor(2 * a),
        (0, 2): g2 * 3 * amplitude**3 / 8 * cv.phase_factor(a),
        (0, 6): g2 * amplitude**3 / 8 * cv.phase_factor(3 * a),
    }
    assert set(model.couples) == set(expected)
    for couple, value in expected.items():
        np.testing.assert_allclose(model.component(*couple), value, atol=1e-15)
