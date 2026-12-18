"""Detectors with different polarization angles solved together.

The h-maps do not hold the polarization angle of a detector. Its data are
written with the crossing angle of its own polarizer (``HMaps.rotate``), in
which the ideal signal of every detector is the same model, so that the systems
of several detectors can be summed. The reference is the least-squares fit of
the TOD of all the detectors together, written in litebird_sim's angles.
"""

import numpy as np
import pytest

from sbm import conventions as cv
from sbm import systematics as sy
from sbm.basis import Basis
from sbm.hmaps import HMaps
from sbm.map_making import map_make
from sbm.testing import RealSky, random_samples

from .test_systematics import lbs_polarizer_tod

NSIDE = 2
ANGLES = [0.0, 0.4, -1.1, 2.3]


def polarizer_angle(psi, phi, xi, hwp):
    """Angle at which a detector of polarization angle xi sees the polarization
    (litebird_sim): psi + xi without HWP, 2 phi - xi + psi behind a HWP."""
    return 2 * phi - xi + psi if hwp else psi + xi


def joint_least_squares(tods, samples, angles, hwp, npix):
    """I, Q, U fitted in every pixel to the TOD of all the detectors."""
    pixels = np.concatenate([s[0] for s in samples])
    seen = np.concatenate(
        [polarizer_angle(s[1], s[2], xi, hwp) for s, xi in zip(samples, angles)]
    )
    data = np.concatenate(tods)
    out = np.empty((3, npix))
    for p in range(npix):
        sel = pixels == p
        design = np.array([np.ones(sel.sum()), np.cos(2 * seen[sel]), np.sin(2 * seen[sel])])
        out[:, p] = np.linalg.lstsq(design.T, data[sel], rcond=None)[0]
    return out


def couples_of(model, basis):
    return model.required_couples(basis.full) | {
        (a[0] - b[0], a[1] - b[1]) for a in basis.full for b in basis.full
    }


@pytest.mark.parametrize("hwp", [False, True], ids=["no-hwp", "hwp"])
def test_rotated_h_maps_are_those_of_the_shifted_crossing_angle(hwp):
    pixels, psi, phi = random_samples(NSIDE, 20, seed=1)
    couples = [(2, 0), (2, 4), (1, 3), (4, 8), (0, 4), (3, 0)]
    hm = HMaps.from_samples(NSIDE, pixels, psi, phi, couples=couples, name="a")
    angle = cv.polarizer_frame_angle(0.37, hwp)
    shifted = HMaps.from_samples(NSIDE, pixels, psi + angle, phi, couples=couples)
    rotated = hm.rotate(angle)
    assert rotated.couples == hm.couples and rotated.name == "a"
    np.testing.assert_array_equal(rotated.hits, hm.hits)
    for couple in couples:
        np.testing.assert_allclose(rotated.h(*couple), shifted.h(*couple), atol=1e-14)
    # the polarizer of the detector is seen at the crossing angle of that frame
    np.testing.assert_allclose(
        polarizer_angle(psi, phi, 0.37, hwp),
        polarizer_angle(psi + angle, phi, 0.0, hwp),
    )


@pytest.mark.parametrize("hwp", [False, True], ids=["no-hwp", "hwp"])
def test_the_signal_in_the_frame_of_the_polarizer_has_no_phase(hwp):
    # sky_signal with the polarization angle xi on the h-maps of the file is the
    # ideal signal on the h-maps of the frame of the polarizer
    real = RealSky(NSIDE, seed=2)
    sky, xi = real.sky(), 0.37
    samples = random_samples(NSIDE, 30, seed=3)
    basis = Basis.iqu(hwp=hwp)
    with_angle = sy.sky_signal(sky, hwp=hwp, pol_angle_rad=xi)
    hm = HMaps.from_samples(NSIDE, *samples, couples=couples_of(with_angle, basis))
    frame = hm.rotate(cv.polarizer_frame_angle(xi, hwp))
    both = [map_make((hm, with_angle), basis), map_make((frame, sy.sky_signal(sky, hwp=hwp)), basis)]
    pol = Basis.iqu(hwp=hwp).polarization
    n = pol[0]
    # the amplitude solved in the frame of the file carries the phase of xi
    phase = cv.synthesis_phase(n, 0, cv.polarizer_frame_angle(xi, hwp), 0.0)
    np.testing.assert_allclose(both[0].component(*pol), phase * np.asarray(sky.p), atol=1e-12)
    np.testing.assert_allclose(both[1].component(*pol), np.asarray(sky.p), atol=1e-12)


@pytest.mark.parametrize("hwp", [False, True], ids=["no-hwp", "hwp"])
def test_detectors_with_different_polarization_angles_solved_together(hwp):
    real = RealSky(NSIDE, seed=4)
    sky = real.sky()
    basis = Basis.iqu(hwp=hwp)
    model = sy.sky_signal(sky, hwp=hwp)
    # few samples per detector: the cross-linking is poor and each detector
    # alone would mix I, Q and U differently
    samples = [random_samples(NSIDE, 6, seed=10 + k) for k in range(len(ANGLES))]
    tods = [
        lbs_polarizer_tod(real, s[0], polarizer_angle(s[1], s[2], xi, hwp))
        for s, xi in zip(samples, ANGLES)
    ]
    data = [
        (
            HMaps.from_samples(NSIDE, *s, couples=couples_of(model, basis)).rotate(
                cv.polarizer_frame_angle(xi, hwp)
            ),
            model,
        )
        for s, xi in zip(samples, ANGLES)
    ]
    result = map_make(data, basis)
    expected = joint_least_squares(tods, samples, ANGLES, hwp, real.npix)
    np.testing.assert_allclose(result.iqu, expected, atol=1e-10)
    np.testing.assert_allclose(result.iqu, [real.x[s] for s in "IQU"], atol=1e-10)


def test_models_with_different_angles_on_the_same_h_maps_are_not_summed():
    # an orthogonal pair behind a HWP with the same pointing: with the angle in
    # the signal the two right-hand sides cancel and the polarization is lost
    sky = RealSky(NSIDE, seed=5).sky()
    basis = Basis.iqu(hwp=True)
    hm = HMaps.from_samples(
        NSIDE, *random_samples(NSIDE, 30, seed=6), couples=[(2, 4), (4, 8)]
    )
    xi = 0.2
    wrong = map_make(
        [(hm, sy.sky_signal(sky, hwp=True, pol_angle_rad=a)) for a in (xi, xi + np.pi / 2)],
        basis,
    )
    assert np.max(np.abs(wrong.component(2, 4))) < 1e-12
    right = map_make(
        [
            (hm.rotate(cv.polarizer_frame_angle(a, True)), sy.sky_signal(sky, hwp=True))
            for a in (xi, xi + np.pi / 2)
        ],
        basis,
    )
    np.testing.assert_allclose(right.component(2, 4), np.asarray(sky.p), atol=1e-12)


def _pair_solution(models, hm, xi, basis):
    frames = [hm.rotate(cv.polarizer_frame_angle(a, True)) for a in (xi, xi + np.pi / 2)]
    return map_make(list(zip(frames, models)), basis).component(2, 4)


def test_an_orthogonal_pair_cancels_the_unpolarized_4f_signal_only():
    # Two orthogonal detectors with the same pointing behind a HWP. A 4f signal
    # with the same phase for both (unpolarized) leaks into the polarization of
    # each with opposite signs and cancels; a polarized one, seen with opposite
    # signs, does not. The models are written in the frame of each polarizer,
    # where the phases of the HWP harmonics keep their dependence on xi.
    sky = RealSky(NSIDE, seed=7).sky()
    basis, xi = Basis.iqu(hwp=True), 0.2
    samples = random_samples(NSIDE, 8, seed=8)
    base = sy.sky_signal(sky, hwp=True)
    hm = HMaps.from_samples(NSIDE, *samples, couples=couples_of(
        base + sy.hwp_synchronous_signal(sky.npix, {4: 1.0}), basis))
    clean = _pair_solution([base, base], hm, xi, basis)

    def leak(kind):
        models = [
            base + sy.hwp_synchronous_signal(sky.npix, **{kind: {4: 0.3 * np.exp(0.5j)}},
                                             pol_angle_rad=a)
            for a in (xi, xi + np.pi / 2)
        ]
        single = map_make((hm.rotate(cv.polarizer_frame_angle(xi, True)), models[0]), basis)
        return (
            np.max(np.abs(_pair_solution(models, hm, xi, basis) - clean)),
            np.max(np.abs(single.component(2, 4) - np.asarray(sky.p))),
        )

    pair, single = leak("unpolarized")
    assert single > 1e-2 and pair < 1e-12
    pair, single = leak("polarized")
    assert single > 1e-2 and pair > 1e-2


def test_the_up_converted_2f_line_cancels_for_equal_nonlinearities():
    # g1 A_2^2 cos^2 2(phi - xi) has a 4f term with the same sign for the two
    # detectors of an orthogonal pair: it cancels for equal g1 and remains in
    # proportion to their difference
    npix = 12 * NSIDE**2
    basis, xi, g1 = Basis.iqu(hwp=True), 0.2, -0.05
    samples = random_samples(NSIDE, 8, seed=9)
    lines = [
        sy.hwp_synchronous_signal(npix, polarized={2: 0.8}, pol_angle_rad=a)
        for a in (xi, xi + np.pi / 2)
    ]
    hm = HMaps.from_samples(
        NSIDE, *samples, couples=couples_of(lines[0] + lines[0] * lines[0], basis)
    )
    linear = _pair_solution(lines, hm, xi, basis)  # the 2f line itself does not cancel

    def change(g1_t, g1_b):
        models = [d + sy.nonlinear_response(d, g) for d, g in zip(lines, (g1_t, g1_b))]
        return np.max(np.abs(_pair_solution(models, hm, xi, basis) - linear))

    assert change(g1, g1) < 1e-12
    difference = change(g1, 0.5 * g1)
    assert difference > 1e-3
    np.testing.assert_allclose(change(g1, 0.0), 2 * difference, rtol=1e-9)
