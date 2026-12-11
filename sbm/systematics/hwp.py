"""The half-wave plate."""

from __future__ import annotations

import numpy as np

from ..beam import IDEAL_HWP
from ..conventions import (
    canonical,
    fourier_coefficients,
    litebird_sim_angle,
    phase_factor,
    stokes_rotation,
    synthesis_phase,
)
from ..signal_model import SignalModel
from ..sky import Sky
from ..spin import SpinMap
from ._registry import systematic


def _harmonic(amplitude: complex) -> complex:
    """The component of ``A cos(k phi + theta)`` at ``(0, k)`` for the complex
    amplitude ``A e^{i theta}``: ``A / 2`` times
    :func:`~sbm.conventions.phase_factor` of ``theta``."""
    amplitude = complex(amplitude)
    return abs(amplitude) / 2.0 * phase_factor(np.angle(amplitude))


def _hwp_harmonics(npix: int, harmonics, what: str) -> dict:
    """Constant maps ``{(0, k): value}`` of ``sum_k A_k cos(k phi + theta_k)`` for
    ``harmonics = {k: A_k e^{i theta_k}}`` with ``k >= 0`` (``k = 0`` real)."""
    out = {}
    for k, amplitude in (harmonics or {}).items():
        if int(k) != k or k < 0:
            raise ValueError(f"the harmonics of {what} are integers k >= 0, got {k!r}")
        k, amplitude = int(k), complex(amplitude)
        if k == 0:
            if amplitude.imag != 0:
                raise ValueError(f"the harmonic 0 of {what} must be real")
            value = amplitude.real
        else:
            value = _harmonic(amplitude)
        out[(0, k)] = out.get((0, k), 0.0) + value
    return out


def _constant_model(npix: int, values: dict) -> SignalModel:
    """Model of components that do not depend on the pixel (spin weight 0)."""
    if not values:
        values = {(0, 0): 0.0}
    return SignalModel(
        {
            couple: SpinMap(
                np.full(npix, np.real(value) if couple == (0, 0) else value), 0
            )
            for couple, value in values.items()
        }
    )


@systematic(data="single_hwp")
def hwp_synchronous_signal(
    npix: int,
    unpolarized: dict | None = None,
    polarized: dict | None = None,
    pol_angle_rad: float = 0.0,
) -> SignalModel:
    """HWP-synchronous signal that does not depend on the sky, for a single detector.

    The signal that reaches the detector is a Stokes vector in the frame of the
    focal plane that depends only on the HWP angle ``phi``,

        I_h(phi) = A_0 + sum_{k > 0} A_k cos(k phi + theta_k) ,
        Q_h(phi) + i U_h(phi) = sum_k B_k e^{i (k phi + beta_k)} ,

    and a detector of polarization angle ``xi`` sees
    ``I_h + Q_h cos 2 xi + U_h sin 2 xi``:

        d = A_0 + sum_k A_k cos(k phi + theta_k)
              + sum_k B_k cos(k phi + beta_k - 2 xi) .

    An unpolarized harmonic (a transmission or a loading that changes with the
    HWP angle) has the same phase for every detector; a polarized one (the
    emission of a plate with different emissivities along its two axes, at
    ``k = 2``, or light polarized in front of the plate, at ``k = 4``) is seen
    with opposite signs by two orthogonal detectors.

    Args:
        npix: number of pixels of the maps of the model.
        unpolarized: ``{k: A_k e^{i theta_k}}`` for ``k >= 0``; ``A_0`` is real.
        polarized: ``{k: B_k e^{i beta_k}}`` for any integer ``k``.
        pol_angle_rad: the polarization angle ``xi`` of the detector, as in
            :func:`sky_signal`.

    The model is the signal itself, to be added to :func:`sky_signal` in the
    units of the data: constant maps at ``(0, k)`` (a term ``A cos(k phi + a)``
    is ``A / 2`` times :func:`~sbm.conventions.phase_factor` of ``a``). The
    templates are the couples ``(0, k)`` of the harmonics given, which absorb
    the signal exactly: ``Basis.iqu(hwp=True).extend([(0, k), ...])``. Without
    them the harmonic 4 reaches the polarization through ``h̃_{2,0}``, the
    cross-linking of the scan, and the others through ``h̃_{2,4-k}`` and
    ``h̃_{2,4+k}``. The part of the HWP-synchronous signal proportional to the
    intensity of the sky is that of :func:`hwp_mueller` and :func:`hwp_ip`.
    A signal that changes with time is not described.
    """
    values = _hwp_harmonics(npix, unpolarized, "the unpolarized signal")
    for k, amplitude in (polarized or {}).items():
        if int(k) != k:
            raise ValueError(f"the harmonics of the polarized signal are integers, got {k!r}")
        k = int(k)
        seen = complex(amplitude) * np.exp(-2j * pol_angle_rad)
        # for k < 0, Re[z e^{-i |k| phi}] is Re[conj(z) e^{i |k| phi}]
        value = seen.real if k == 0 else _harmonic(seen if k > 0 else np.conj(seen))
        values[(0, abs(k))] = values.get((0, abs(k)), 0.0) + value
    return _constant_model(npix, values)


@systematic(data="single_hwp")
def hwp_synchronous_gain(model: SignalModel, harmonics: dict) -> SignalModel:
    """Gain modulated in synchrony with the HWP, for a single detector.

    The data are ``g(phi) d`` with

        g(phi) = 1 + g_0 + sum_{k > 0} g_k cos(k phi + theta_k) ,

    ``harmonics = {k: g_k e^{i theta_k}}`` (``g_0`` real, a constant gain error)
    and ``d`` the complete linear signal ``model`` of the detector. The function
    returns the perturbation ``(g - 1) d``, the product of the model of ``g - 1``
    (constant maps at ``(0, k)``) with ``model``, without approximation: the
    polarization is copied from its couple ``(n, m)`` to ``(n, m + k)`` and
    ``(n, m - k)``, and the intensity to ``(0, k)``. For ``k = 4`` the intensity
    leaks like the instrumental polarization of :func:`hwp_ip`.

    The gain of a non-linear detector that follows the HWP-synchronous signal
    is already in :func:`nonlinear_response`; this function is for requirements
    on the gain without a model of the detector, and the two must not be added
    for the same mechanism. There are no fixed templates: the leak of the
    intensity is absorbed by the templates ``(0, k)``, the copies of the
    polarization are not.
    """
    gain = _constant_model(model.npix, _hwp_harmonics(model.npix, harmonics, "the gain"))
    return gain * model


def _angle_error_series(m: int, harmonics: dict, rtol: float) -> dict:
    """Coefficients ``{j: c_j}`` of the factor of the component ``(n, m)`` at the
    HWP angle ``phi + epsilon(phi)`` over its factor at ``phi``,
    ``synthesis_phase(0, m, 0, epsilon(phi)) = sum_j c_j synthesis_phase(0, j, 0, phi)``."""
    offset = float(np.real(harmonics.get(0, 0.0)))
    periodic = {int(k): complex(c) for k, c in harmonics.items() if int(k) != 0}
    if not periodic:
        return {0: synthesis_phase(0, m, 0.0, offset)}
    kmax = max(periodic)
    swing = abs(m) * sum(abs(c) for c in periodic.values())
    size = 1 << int(np.ceil(np.log2(16 * kmax * (swing + 4.0))))
    phi = 2 * np.pi * np.arange(size) / size
    epsilon = offset + sum(
        np.real(c * np.exp(1j * k * phi)) for k, c in periodic.items()
    )
    coeff = fourier_coefficients(synthesis_phase(0, m, 0.0, epsilon)[None, :])[0]
    keep = np.flatnonzero(np.abs(coeff) > rtol * np.max(np.abs(coeff)))
    return {int(j if j <= size // 2 else j - size): coeff[j] for j in keep}


@systematic(data="single_hwp")
def hwp_angle_error(
    model: SignalModel,
    harmonics: dict | None = None,
    jitter_rms_rad: float = 0.0,
    rtol: float = 1e-12,
) -> SignalModel:
    """Error of the HWP angle used by the map-maker, for a single detector.

    The true angle of the HWP is ``phi + epsilon(phi)`` when the map-maker uses
    ``phi``, with

        epsilon(phi) = e_0 + sum_{k > 0} e_k cos(k phi + theta_k) ,

    ``harmonics = {k: e_k e^{i theta_k}}`` in radians: ``e_0`` (real) is a
    constant offset (the zero of the encoder, or a delay ``2 pi f_HWP dt``
    between the clocks of the encoder and of the detectors), the others an error
    that repeats every turn (the slits of an encoder, the eccentricity of the
    rotor). An error written on the true angle, ``phi_used = phi_true +
    eta(phi_true)``, is ``epsilon = -eta`` at first order.

    The data are ``d(psi, phi + epsilon(phi))`` with ``d`` the complete linear
    signal ``model`` of the detector, which must hold everything that depends
    on the HWP angle: the sky signal, the HWP-synchronous signal
    (:func:`hwp_synchronous_signal`), whose spread over the neighbouring
    harmonics does not depend on the sky and is usually the largest term, and
    the terms of :func:`hwp_ip` and :func:`hwp_mueller`. The function returns
    the perturbation, without expansion in ``epsilon``: the component
    ``(n, m)`` is spread over ``(n, m + j)`` with the Fourier coefficients of
    its phase, computed on a grid and kept above ``rtol`` times the largest.

    ``jitter_rms_rad`` adds a Gaussian error of that standard deviation,
    independent from sample to sample: its mean effect multiplies the component
    ``(n, m)`` by ``exp(-m**2 sigma**2 / 2)`` (a loss of polarization efficiency
    behind a HWP); the noise it adds is not described here.

    For the sky signal alone a constant offset is
    ``polarization_angle(sky, -2 e_0, hwp=True)``. There are no templates.
    """
    harmonics = dict(harmonics or {})
    for k, value in harmonics.items():
        if int(k) != k or k < 0:
            raise ValueError(f"the harmonics of the angle error are integers k >= 0, got {k!r}")
        if int(k) == 0 and np.imag(value) != 0:
            raise ValueError("the harmonic 0 of the angle error (the offset) must be real")
    out: dict = {}
    series: dict = {}
    for n, m in model.couples:
        value = model.component(n, m)
        if m not in series:
            series[m] = _angle_error_series(m, harmonics, rtol)
        damping = np.exp(-0.5 * (m * jitter_rms_rad) ** 2)
        for j, c in series[m].items():
            key, conj = canonical(n, m + j)
            term = damping * c * value
            if key == (0, 0):  # the component and its conjugate both land here
                term = term.real if (n, m) == (0, 0) else 2.0 * term.real
            elif conj:
                term = np.conj(term)
            out[key] = out[key] + term if key in out else term
    return SignalModel(out) - model


@systematic(data="single_hwp", templates=[(0, 4)])
def hwp_ip(sky: Sky, epsilon: float, phase_rad: float) -> SignalModel:
    """Instrumental polarization of the HWP at 4f, for a single detector.

    ``d = epsilon I cos(4 phi + phase)``: the 4f elements
    ``M_QI = epsilon cos(4 alpha + phase)`` and ``M_UI = epsilon sin(4 alpha + phase)``
    of the HWP Mueller matrix in the focal plane, as functions of the HWP angle
    ``alpha`` in the focal plane (Patanchon et al. 2024, with ``phase = phi_QI``,
    ``phi_UI = phi_QI - pi/2`` and equal amplitudes), seen by a detector at
    polarization angle 0. Their chain is that of :func:`hwp_mueller`, with
    ``alpha = phi``. The leakage depends only on the HWP angle and sits at spin
    ``(0, 4)``.
    """
    return SignalModel({(0, 4): epsilon / 2.0 * phase_factor(phase_rad) * sky.i})


@systematic(data="single_hwp")
def hwp_mueller(
    sky: Sky,
    harmonics: dict,
    rtol: float = 1e-12,
    pol_angle_rad: float = 0.0,
    *,
    pre=None,
    post=None,
    detector=None,
) -> SignalModel:
    """Non-ideal HWP Mueller matrix, for a single detector.

    The Mueller matrix in the frame of the HWP depends on the HWP angle ``phi``
    through its harmonics,

        M(phi) = M_0 + sum_{k > 0} (M_k e^{i k phi} + conj(M_k) e^{-i k phi}) ,

    and the data are those of litebird_sim's chain
    ``d = (1, cos 2xi, sin 2xi, 0) . R(phi)^T M(phi) R(phi) R(psi') (I, Q, U, 0)``,
    with its crossing angle ``psi'``, the polarization angle ``xi`` of the detector
    and the rotations of :func:`~sbm.conventions.stokes_rotation`. The function
    returns the perturbation with respect to the ideal HWP (:data:`IDEAL_HWP`), to
    be added to ``sky_signal(sky, hwp=True, pol_angle_rad=xi)``; the spins are
    computed exactly from the chain sampled on a grid of ``psi`` and ``phi``.

    For a Mueller matrix that does not depend on the HWP angle (``{0: M}``),
    with ``a = (m_QQ + m_UU)/2 + i (m_UQ - m_QU)/2``,
    ``b = (m_QQ - m_UU)/2 + i (m_UQ + m_QU)/2``, ``c = m_QI + i m_UI`` and
    ``d = m_IQ + i m_IU``, the full model is ``m_II I`` at ``(0, 0)``,
    ``conj(b)/2 e^{2i xi} P`` at :data:`~sbm.conventions.POLARIZATION_HWP`,
    ``a/2 e^{-2i xi} P`` at :data:`~sbm.conventions.POLARIZATION` and
    ``conj(c)/2 e^{2i xi} I`` and ``conj(d)/2 P`` at the couples ``(0, 2)`` and
    ``(2, 2)`` of the convention: the ideal HWP is ``b = 1``, ``a = c = d = 0``,
    and the identity matrix (no HWP) ``a = 1``, ``b = c = d = 0``.

    Args:
        sky: the sky (only I, Q and U are used).
        harmonics: ``{k: M_k}`` for ``k >= 0``; ``M_0`` is the real 4x4 Mueller
            matrix of the HWP, ``M_k`` complex 4x4 matrices.
        rtol: components smaller than ``rtol`` times the largest are dropped.
        pol_angle_rad: the polarization angle ``xi`` of the detector, as in
            :func:`sky_signal`.
        pre, post: real 4x4 Mueller matrices fixed in the focal plane, before
            (sky side) and after the HWP; the identity by default.
        detector: Stokes response of the detector, four numbers; by default
            that of an ideal polarizer at ``xi``.

    Optical elements that do not turn with the HWP enter as fixed Mueller
    matrices in the frame of the focal plane: ``pre`` on the sky side of the
    HWP (e.g. the instrumental polarization of a structure in front of the
    plate, which the HWP modulates) and ``post`` between the HWP and the
    detector (mirrors, lenses, filters, the horn), and the Stokes response
    ``detector = (d_I, d_Q, d_U, d_V)`` replaces ``(1, cos 2xi, sin 2xi, 0)``
    (a polarization efficiency, a cross-polar response, a sensitivity to
    circular polarization):

        d = detector . post . R(phi)^T M(phi) R(phi) . pre . R(psi') (I, Q, U, 0) .

    The perturbation is still that with respect to the ideal detector behind
    the ideal HWP, ``sky_signal(sky, hwp=True, pol_angle_rad=xi)``, so with
    ``detector`` give also the ``pol_angle_rad`` of the ideal detector it stands
    for. A matrix after the HWP only changes the response of the detector
    (``detector . post``); both fixed matrices are also equivalent to an
    effective matrix of the HWP, ``R post R^T M R pre R^T``, with harmonics
    shifted by up to 4 each.

    :func:`hwp_ip` is the case of the harmonics ``k = 2`` of ``M_QI`` and ``M_UI``.
    The templates depend on the harmonics: the intensity leaks at ``(0, k)``
    through ``M_II`` and at ``(0, k + 2)`` and ``(0, k - 2)`` through ``M_QI`` and
    ``M_UI``.
    """
    general = pre is not None or post is not None or detector is not None
    fixed = {}
    for name, matrix in (("pre", pre), ("post", post)):
        matrix = np.eye(4) if matrix is None else np.asarray(matrix, dtype=float)
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError(f"{name} must be a finite real 4x4 matrix")
        fixed[name] = matrix
    ideal = np.array([1.0, np.cos(2 * pol_angle_rad), np.sin(2 * pol_angle_rad), 0.0])
    if detector is None:
        response = ideal
    else:
        response = np.asarray(detector, dtype=float)
        if response.shape != (4,) or not np.all(np.isfinite(response)):
            raise ValueError("detector must be four finite numbers")
    delta = {}
    for k, matrix in harmonics.items():
        k = int(k)
        matrix = np.asarray(matrix)
        if k < 0 or matrix.shape != (4, 4):
            raise ValueError("harmonics must map k >= 0 to 4x4 matrices")
        if k == 0:
            if np.iscomplexobj(matrix) and np.any(matrix.imag != 0):
                raise ValueError("M_0 must be real")
            # without fixed matrices the chain is linear in M: take the difference
            # with the ideal HWP here; otherwise the ideal chain is subtracted below
            matrix = matrix.real - (0.0 if general else IDEAL_HWP)
        delta[k] = np.asarray(matrix, dtype=complex)
    kmax = max(delta) if delta else 0
    n_psi, n_phi = 8, 4 * (kmax + 4)
    psi = 2 * np.pi * np.arange(n_psi) / n_psi
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    m_phi = np.zeros((n_phi, 4, 4))
    for k, matrix in delta.items():
        if k == 0:
            m_phi += matrix.real
        else:
            m_phi += 2 * np.real(matrix[None] * np.exp(1j * k * phi)[:, None, None])
    r_phi = np.moveaxis(stokes_rotation(phi), -1, 0)  # (n_phi, 4, 4)
    r_psi = np.moveaxis(stokes_rotation(litebird_sim_angle(psi)), -1, 0)  # (n_psi, 4, 4)

    def chain(row, matrices):
        # row . R(phi)^T M(phi) R(phi), for every phi: (n_phi, 4)
        return np.einsum("i,lji,ljk,lkm->lm", row, r_phi, matrices, r_phi)

    # row vector of the chain for every (psi, phi): w[j, l, s]
    if general:
        row = chain(response @ fixed["post"], m_phi) @ fixed["pre"]
        row = row - chain(ideal, np.broadcast_to(IDEAL_HWP, m_phi.shape))
    else:
        row = chain(response, m_phi)
    w = np.einsum("lm,jms->jls", row, r_psi)  # (n_psi, n_phi, 4)
    coeff = fourier_coefficients(w, axes=(0, 1))
    stokes = (sky.i, sky.q, sky.u)
    scale = np.max(np.abs(coeff[..., :3])) if coeff.size else 0.0
    components = {}
    for n in range(3):
        for m in range(-(kmax + 4), kmax + 5):
            if n == 0 and m < 0:
                continue
            c = coeff[n % n_psi, m % n_phi, :3]
            if scale == 0 or np.max(np.abs(c)) <= rtol * scale:
                continue
            value = c[0] * stokes[0] + c[1] * stokes[1] + c[2] * stokes[2]
            components[(n, m)] = value.real if (n, m) == (0, 0) else value
    if not components:
        components[(0, 0)] = np.zeros(sky.npix)
    return SignalModel(components)
