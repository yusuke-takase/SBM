"""Lobes at a fixed offset in the frame of the detector (ghosts, crosstalk)
against the sky sampled at the offset point.

The reference TOD sample a band-limited sky at the point displaced along the
geodesic, with the polarization in the transported frame, read by a polarizer
at the polarization angle of the lobe (see ``test_pointing_geometry``); they do
not use the beam convolution. The truncation of the crossing-angle moments is
the only approximation of the model: the residual must fall as they are added.
"""

from itertools import pairwise

import healpy as hp
import numpy as np
import pytest

from sbm import beam as sbm_beam
from sbm import systematics as sy

from .test_pointing_geometry import LMAX, band_limited_alm, evaluate, iqu_displaced

pytest.importorskip("ducc0")

NSIDE = 4
CHI, XI = 0.6, 0.35


@pytest.fixture(scope="module")
def scan():
    rng = np.random.default_rng(1)
    pixels = np.repeat(np.arange(hp.nside2npix(NSIDE)), 6)
    theta, phi_sky = hp.pix2ang(NSIDE, pixels)
    psi, phi = rng.uniform(-np.pi, np.pi, (2, pixels.size))
    return pixels, theta, phi_sky, psi, phi


def lobe_tod(alm, scan, rho, hwp):
    _, theta, phi_sky, psi, phi = scan
    i, q, u = iqu_displaced(alm, theta, phi_sky, psi + CHI, rho)
    # the polarizer of the lobe: psi + xi without HWP, 2 phi - xi + psi behind it
    angle = 2 * phi - XI + psi if hwp else psi + XI
    return i + q * np.cos(2 * angle) + u * np.sin(2 * angle)


def residual(alm, scan, rho, hwp, kmax, amplitude=1.0):
    model = sy.offset_lobe(
        alm, sbm_beam.pencil(LMAX), NSIDE, range(kmax + 1), rho, CHI,
        amplitude=amplitude, pol_angle_rad=XI, hwp=hwp,
    )
    tod = amplitude * lobe_tod(alm, scan, rho, hwp)
    pixels, _, _, psi, phi = scan
    return np.max(np.abs(tod - evaluate(model, pixels, psi, phi))) / np.max(np.abs(tod))


@pytest.mark.parametrize("hwp", [False, True], ids=["no-hwp", "hwp"])
def test_the_lobe_is_the_sky_at_the_offset_point(scan, hwp):
    alm = band_limited_alm(2)
    for rho_deg in (0.0, 2.0, 5.0):
        assert residual(alm, scan, np.radians(rho_deg), hwp, LMAX, amplitude=-0.3) < 1e-9
    # the moments needed grow with the offset times the multipoles of the sky
    rho = np.radians(10.0)
    errors = [residual(alm, scan, rho, hwp, k) for k in (2, 4, 6, 8)]
    assert errors[0] > 1e-2 and errors[-1] < 1e-4
    assert all(b < 0.3 * a for a, b in pairwise(errors))


def test_the_narrow_beam_approximation_is_not_enough_behind_a_hwp(scan):
    # beam(hwp=True) of the displaced beam shifts the beam with the HWP harmonic:
    # its error grows with the offset, that of offset_lobe does not
    alm = band_limited_alm(2)
    pixels, _, _, psi, phi = scan
    detector = (1.0, np.cos(2 * XI), np.sin(2 * XI), 0.0)
    errors = []
    for rho_deg in (1.0, 2.0, 4.0):
        rho = np.radians(rho_deg)
        narrow = sy.beam(
            alm, sbm_beam.displace(sbm_beam.pencil(LMAX, detector), rho, CHI),
            NSIDE, range(LMAX + 1), hwp=True,
        )
        tod = lobe_tod(alm, scan, rho, True)
        errors.append(np.max(np.abs(tod - evaluate(narrow, pixels, psi, phi))))
    assert errors[0] > 1e-4
    np.testing.assert_allclose(np.array(errors) / errors[0], [1, 2, 4], rtol=0.2)


def test_rotating_the_polarizer_of_a_pencil_beam():
    for angle in (0.3, -1.2):
        expected = sbm_beam.pencil(LMAX, (1.0, np.cos(2 * angle), np.sin(2 * angle), 0.0))
        rotated = sbm_beam.rotate_polarizer(sbm_beam.pencil(LMAX), angle)
        np.testing.assert_allclose(rotated.values, expected.values, atol=1e-15)
    with pytest.raises(ValueError, match="polarized"):
        sbm_beam.rotate_polarizer(sbm_beam.pencil(LMAX).values[:1], 0.1)


def test_crosstalk_from_the_orthogonal_detector_of_the_pair(scan):
    # zero offset, orthogonal polarizer, amplitude eps: the gain 1 + eps and the
    # polarization efficiency (1 - eps) / (1 + eps)
    alm = band_limited_alm(3)
    eps = 0.01
    main = sy.beam(alm, sbm_beam.pencil(LMAX), NSIDE, (0, 2))
    lobe = sy.offset_lobe(
        alm, sbm_beam.pencil(LMAX), NSIDE, (0, 2), 0.0, 0.0,
        amplitude=eps, pol_angle_rad=np.pi / 2,
    )
    eta = (1 - eps) / (1 + eps)
    expected = (1 + eps) * sy.beam(
        alm, sbm_beam.pencil(LMAX, (1.0, eta, 0.0, 0.0)), NSIDE, (0, 2)
    )
    total = main + lobe
    for couple in expected.couples:
        np.testing.assert_allclose(
            total.component(*couple), expected.component(*couple), atol=1e-13
        )
