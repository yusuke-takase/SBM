"""The second moments of the beams of a pair against the convolution with the beams.

``pair_beam`` convolves the sky with the two beams; ``diff_beam_moments`` keeps
their second moments. With the sky smoothed by the mean beam, the difference of
the two must fall faster than the leak itself as the beams get closer.
"""

import healpy as hp
import numpy as np

from sbm import beam as sbm_beam
from sbm import systematics as sy
from sbm.sky import Sky

from .test_pointing_geometry import band_limited_alm

NSIDE = 16
LMAX = 12
FWHM = np.radians(4.0)
TO_SIGMA = 1.0 / np.sqrt(8 * np.log(2.0))


def smoothed(alm, fwhm):
    bl = hp.gauss_beam(fwhm, lmax=LMAX, pol=True)
    ell = hp.Alm.getlm(LMAX)[0]
    out = alm.copy()
    out[0] *= bl[ell, 0]
    out[1:] *= bl[ell, 1]
    return out


def gaussian_pair(alm, fwhm_t, fwhm_b):
    return sy.pair_beam(
        alm,
        sbm_beam.gaussian(fwhm_t, LMAX),
        sbm_beam.rotate_polarizer(sbm_beam.gaussian(fwhm_b, LMAX), np.pi / 2),
        NSIDE,
    )


def test_equal_beams_give_the_pair_difference_of_the_smoothed_sky():
    alm = band_limited_alm(1)
    exact = gaussian_pair(alm, FWHM, FWHM)
    ideal = sy.sky_signal(Sky.from_alm(smoothed(alm, FWHM), NSIDE), pair_difference=True)
    assert np.max(np.abs(exact.component(0, 0))) < 1e-13
    np.testing.assert_allclose(exact.component(2, 0), ideal.component(2, 0), atol=1e-12)


def test_the_difference_of_the_widths_leaks_the_laplacian_of_the_intensity():
    alm = band_limited_alm(2)
    errors = []
    for fraction in (0.08, 0.04, 0.02):
        fwhm_t, fwhm_b = FWHM * (1 + fraction), FWHM * (1 - fraction)
        var_t, var_b = (fwhm_t * TO_SIGMA) ** 2, (fwhm_b * TO_SIGMA) ** 2
        mean = np.sqrt((fwhm_t**2 + fwhm_b**2) / 2)  # the beam of the mean variance
        sky = Sky.from_alm(smoothed(alm, mean), NSIDE)
        excess_t, excess_b = (var_t - var_b) / 2, (var_b - var_t) / 2
        moments = sy.diff_beam_moments(sky, excess_t, excess_t, 0.0, excess_b, excess_b, 0.0)
        leak = gaussian_pair(alm, fwhm_t, fwhm_b).component(0, 0)
        assert np.max(np.abs(leak)) > 0
        errors.append(
            np.max(np.abs(leak - moments.component(0, 0))) / np.max(np.abs(leak))
        )
    # the leak is first order in the difference of the variances, the rest third
    assert errors[0] < 0.02
    np.testing.assert_allclose(np.array(errors) / errors[0], [1, 0.25, 0.0625], rtol=0.15)


def test_the_ellipticity_leaks_the_intensity_at_the_couple_of_the_polarization():
    # a beam of T elongated along the reference axis and a round beam of B: the
    # leak eth^2 I of the model against the convolution with an elliptical beam
    alm = band_limited_alm(3)
    alm[1:] = 0  # the intensity alone
    errors = []
    for q in (0.9, 0.95):
        sigma = FWHM * TO_SIGMA
        var_major, var_minor = sigma**2, (q * sigma) ** 2
        fwhm_b = FWHM * np.sqrt((1 + q**2) / 2)  # round, with the same mean variance
        exact = sy.pair_beam(
            alm,
            sbm_beam.elliptical(FWHM, q, LMAX, nside=256),
            sbm_beam.rotate_polarizer(sbm_beam.gaussian(fwhm_b, LMAX), np.pi / 2),
            NSIDE,
        )
        sky = Sky.from_alm(smoothed(alm, fwhm_b), NSIDE)
        half = (var_major - var_minor) / 2
        leaks = []
        for chi in (0.0, np.pi / 2):  # the axis of the beam file is one of the two
            moments = sy.diff_beam_moments(sky, half, -half, chi, 0.0, 0.0, 0.0)
            leaks.append(
                np.max(np.abs(exact.component(2, 0) - moments.component(2, 0)))
                / np.max(np.abs(exact.component(2, 0)))
            )
        errors.append(leaks)
    errors = np.array(errors)
    # the major axis of sbm.beam.elliptical is at pi/2 from the reference axis; the
    # other choice has the opposite sign. The rest is the pixelization of the beam.
    assert np.all(errors[:, 1] < 1e-4) and np.all(errors[:, 0] > 1.5)
