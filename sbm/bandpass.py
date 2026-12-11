"""Averages of the response of the instrument over a frequency band.

Within a band the response of the instrument (the Mueller matrix of the HWP,
the beam, the polarization angle) changes with frequency, and the sky is a sum
of components with different spectra. The data are linear in the sky, so the
model is the sum over the components ``c`` of the systematics evaluated with
the response averaged with the spectrum of each,

    <R>_c = int R(nu) tau(nu) s_c(nu) dnu / int tau(nu) s_c(nu) dnu ,

with ``tau`` the bandpass and ``s_c`` the spectrum of the component in the
units of the data (:func:`band_average`)::

    model = sum(
        sy.sky_signal(sky_c, hwp=True)
        + sy.hwp_mueller(sky_c, {k: band_average(m_k, nu, tau, s_c) for k, m_k in m.items()})
        for sky_c, s_c in components
    )

``R`` must be a quantity in which the data are linear: the harmonics of a
Mueller matrix or the coefficients of a beam, not an angle
(:func:`effective_polarization_angle`), and the average of a product of two
responses that vary together (a beam and a Mueller matrix) is not the product
of their averages. In that case, and when the spectrum of a component changes
over the sky, sum the models of frequency bins instead, each with the map of the
sky and the response at its frequency.
"""

from __future__ import annotations

import numpy as np


def _weights(frequencies, bandpass, spectrum):
    frequencies = np.asarray(frequencies, dtype=float)
    weight = np.asarray(bandpass, dtype=float) * np.asarray(spectrum, dtype=float)
    if frequencies.ndim != 1 or weight.shape != frequencies.shape:
        raise ValueError("frequencies, bandpass and spectrum must be 1-d, of the same size")
    if frequencies.size < 2 or np.any(np.diff(frequencies) <= 0):
        raise ValueError("frequencies must be increasing, at least two")
    # trapezoidal rule
    step = np.zeros_like(frequencies)
    step[:-1] += np.diff(frequencies) / 2
    step[1:] += np.diff(frequencies) / 2
    weight = weight * step
    total = weight.sum()
    if total == 0:
        raise ValueError("the bandpass times the spectrum integrates to zero")
    return weight / total


def band_average(response, frequencies, bandpass, spectrum) -> np.ndarray:
    """Average of ``response`` (its first axis runs over ``frequencies``) with
    the weight ``bandpass * spectrum``, integrated with the trapezoidal rule."""
    weight = _weights(frequencies, bandpass, spectrum)
    response = np.asarray(response)
    if response.shape[:1] != weight.shape:
        raise ValueError("the first axis of response must run over the frequencies")
    return np.tensordot(weight, response, axes=(0, 0))


def effective_polarization_angle(angle_rad, frequencies, bandpass, spectrum):
    """Effective polarization angle and polarization efficiency of a detector
    whose polarization angle ``angle_rad`` changes with frequency.

    The data depend on the angle ``delta`` through ``exp(2 i delta)`` (or its
    conjugate), whose average is ``eta exp(2 i delta_eff)``: the function
    returns ``(delta_eff, eta)``, with ``eta <= 1``. For a component of the
    sky seen by a detector of nominal angle ``xi`` the perturbation is that of
    the angle ``xi + delta_eff`` and of the efficiency ``eta`` at that angle,
    e.g. ``polarization_efficiency(sky, eta, pol_angle_rad=xi + delta_eff)``;
    the average of the angle alone misses the efficiency.
    """
    mean = band_average(np.exp(2j * np.asarray(angle_rad)), frequencies, bandpass, spectrum)
    return float(np.angle(mean) / 2), float(abs(mean))
