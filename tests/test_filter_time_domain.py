"""The first-order model of a filter against TOD filtered in the time domain.

A detector behind a HWP scans a band-limited sky along the equator at a constant
rate, its crossing angle turning at a constant rate, on a closed path: the TOD
are periodic and a single-pole filter is applied to them exactly with a Fourier
transform. The model keeps, for the intensity and for the envelope
``z = P exp(-2 i psi)`` of the polarization on the carrier of the HWP,

    H (z - tau_c dz/dt) ,   tau_c = (i / 2 pi) H'(f_c) / H ,

the expression that ``tests/test_systematics.py`` compares with
``filter_response`` and ``scan_delay`` sample by sample. Here ``dz/dt`` is the
derivative of the exact envelope, so that the test is that of the expansion
itself: with the response of each harmonic alone the residual is first order in
the rate of the scan, with the delay and the rotation of the crossing angle
second order.
"""

import numpy as np
import pytest

from .test_pointing_geometry import band_limited_alm, iqu_at

pytest.importorskip("ducc0")

TAU, F_HWP, N = 5e-3, 1.0, 1 << 14


def residuals(period_s):
    alm = band_limited_alm(5)
    t = period_s * np.arange(N) / N
    rate = 2 * np.pi / period_s
    i, q, u = iqu_at(alm, np.full(N, np.pi / 2), rate * t)
    psi = 0.4 + 3 * rate * t  # three turns of the crossing angle per period
    phi = 2 * np.pi * F_HWP * t
    freq = np.fft.fftfreq(N, period_s / N)

    def pole(f):
        return 1.0 / (1.0 + 2j * np.pi * f * TAU)

    def ddt(x):
        return np.fft.ifft(2j * np.pi * freq * np.fft.fft(x))

    z = (q + 1j * u) * np.exp(-2j * psi)
    carrier = np.exp(-4j * phi)  # at the frequency -4 f_hwp
    filtered = np.fft.ifft(pole(freq) * np.fft.fft(i + np.real(z * carrier))).real
    h_c = pole(-4 * F_HWP)
    lag_c = TAU * h_c
    order_0 = i + np.real(h_c * z * carrier)
    order_1 = (i - TAU * ddt(i).real) + np.real(h_c * (z - lag_c * ddt(z)) * carrier)
    unfiltered = i + np.real(z * carrier)
    scale = np.max(np.abs(filtered))
    return [
        np.max(np.abs(filtered - model)) / scale
        for model in (unfiltered, order_0, order_1)
    ]


def test_the_orders_of_the_expansion_of_a_filter():
    slow, fast = residuals(128.0), residuals(64.0)
    # without the filter in the model the error is that of the 4f carrier
    assert fast[0] > 0.05 and slow[0] > 0.05
    # each order gains a factor of the rate of the scan times the time constant
    assert fast[1] < 0.05 * fast[0] and fast[2] < 0.05 * fast[1]
    np.testing.assert_allclose(fast[1] / slow[1], 2.0, rtol=0.1)
    np.testing.assert_allclose(fast[2] / slow[2], 4.0, rtol=0.1)
