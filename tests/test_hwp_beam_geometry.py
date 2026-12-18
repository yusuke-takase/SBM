"""A beam turning with the HWP against the sky sampled at its points.

The beam is two points at +/- rho along an axis that turns with the HWP; the
reference TOD sample a band-limited sky at the two points, displaced along
geodesics with the polarization in the transported frame (see
``test_pointing_geometry``). The model keeps the second moments: the odd orders
cancel between the two points and the residual is of fourth order in rho.
"""

import healpy as hp
import numpy as np
import pytest

from sbm import systematics as sy
from sbm.sky import Sky

from .test_pointing_geometry import LMAX, band_limited_alm, evaluate, iqu_displaced

pytest.importorskip("ducc0")

NSIDE = 16
AXIS = 0.6


def residuals(rho):
    alm = band_limited_alm(4)
    rng = np.random.default_rng(5)
    pixels = np.repeat(np.arange(hp.nside2npix(NSIDE)), 2)
    theta, phi_sky = hp.pix2ang(NSIDE, pixels)
    psi, phi = rng.uniform(-np.pi, np.pi, (2, pixels.size))
    tod = 0.0
    for turn in (0.0, np.pi):  # the axis is at psi + phi + AXIS on the sky
        i, q, u = iqu_displaced(alm, theta, phi_sky, psi + phi + AXIS + turn, rho)
        tod = tod + (i + q * np.cos(2 * psi + 4 * phi) + u * np.sin(2 * psi + 4 * phi)) / 2
    sky = Sky.from_alm(alm, NSIDE)
    ideal = sy.sky_signal(sky, hwp=True)
    model = ideal + sy.hwp_beam_moments(sky, rho**2, 0.0, AXIS)
    wrong = ideal + sy.hwp_beam_moments(sky, rho**2, 0.0, AXIS + np.pi / 2)
    return [
        np.max(np.abs(tod - evaluate(m, pixels, psi, phi))) for m in (ideal, model, wrong)
    ]


def test_the_second_moments_of_a_beam_turning_with_the_hwp():
    large, small = residuals(4e-2), residuals(2e-2)
    assert large[1] < 0.05 * large[0] and large[2] > large[0]
    np.testing.assert_allclose(large[0] / small[0], 4.0, rtol=0.1)
    np.testing.assert_allclose(large[1] / small[1], 16.0, rtol=0.2)
    assert LMAX * 4e-2 < 1
