"""Map-making in spin space.

For a detector with orientation functions ``h̃`` (:class:`.HMaps`) and signal
model ``S`` (:class:`.SignalModel`), the binned map-maker that fits the
components of a :class:`.Basis` to the time-ordered data solves, in each pixel,

    A y = b ,   A_ij = w_i w_j h̃_{n_i - n_j, m_i - m_j} ,
                b_i = w_i sum_k h̃_{n_i - n_k, m_i - m_k} S_k ,

with ``w = 1`` for ``(0, 0)`` and ``1/2`` otherwise. ``y`` holds ``I`` and the
amplitudes ``Z_{n,m}`` (``P`` at the polarization couple). With several
detectors, their systems weighted by the hit counts are summed before solving.
"""

from __future__ import annotations

import contextlib
import warnings
from dataclasses import dataclass

import numpy as np

from .basis import Basis
from .hmaps import HMaps
from .signal_model import SignalModel

#: Pixels whose system has a reciprocal condition number below this value are
#: not solved by default.
RCOND_MIN = 1e-12

#: Number of pixels whose condition number and inverse are computed at once.
CHUNK = 262144


def orientation_matrix(hmaps: HMaps, basis: Basis) -> np.ndarray:
    """Matrix ``A`` of the map-making system in every pixel, shape ``(npix, k, k)``."""
    if hmaps.weighted:
        raise ValueError(
            "weighted orientation functions project a signal; the matrix of the "
            "map-maker is that of the unweighted ones"
        )
    full = basis.full
    w = basis.weights
    missing = sorted(
        {
            (ni - nj, mi - mj)
            for ni, mi in full
            for nj, mj in full
            if not hmaps.has(ni - nj, mi - mj)
        }
    )
    if missing:
        raise KeyError(f"the h-maps lack the couples {missing} needed by {basis}")
    a = np.empty((hmaps.npix, len(full), len(full)), dtype=complex)
    for i, (ni, mi) in enumerate(full):
        for j, (nj, mj) in enumerate(full):
            a[:, i, j] = w[i] * w[j] * hmaps.h(ni - nj, mi - mj)
    return a


def _rhs(hmaps: HMaps, model: SignalModel, basis: Basis) -> np.ndarray:
    needed = model.required_couples(basis.full)
    missing = sorted(c for c in needed if not hmaps.has(*c))
    if missing:
        raise KeyError(
            f"the h-maps lack the couples {missing} needed to project {model} on {basis}"
        )
    # model.project for every couple of the basis, with each component and its
    # conjugate computed once
    bt = np.zeros((len(basis.full), hmaps.npix), dtype=complex)
    for comp in model.components():
        for i, (n, m) in enumerate(basis.full):
            bt[i] += hmaps.h(n - comp.n, m - comp.m) * comp.map
    return np.ascontiguousarray((basis.weights[:, None] * bt).T)


@dataclass(frozen=True, eq=False)
class MapMakingResult:
    """Solution of the map-maker.

    Attributes:
        basis: the solved basis.
        solution: ``(k, npix)`` complex amplitudes, in the order of
            ``basis.full``; ``NaN`` in the pixels that were not solved.
        mask: pixels that were solved.
    """

    basis: Basis
    solution: np.ndarray
    mask: np.ndarray

    def component(self, n: int, m: int) -> np.ndarray:
        """Solved amplitude at ``(n, m)`` (``I`` at ``(0, 0)``)."""
        return self.solution[self.basis.full.index((int(n), int(m)))]

    @property
    def iqu(self) -> np.ndarray:
        """``(3, npix)`` maps of I, Q and U. I is zero if the basis has no ``(0, 0)``."""
        if self.basis.polarization is None:
            raise ValueError(f"{self.basis} has no polarization couple")
        p = self.component(*self.basis.polarization)
        if (0, 0) in self.basis.couples:
            i = self.component(0, 0).real
        else:
            i = np.where(self.mask, 0.0, np.nan)
        return np.array([i, p.real, p.imag])


def _as_pairs(data) -> list[tuple[HMaps, SignalModel]]:
    if isinstance(data, tuple) and len(data) == 2 and isinstance(data[0], HMaps):
        return [data]
    pairs = list(data)
    for pair in pairs:
        if not (
            isinstance(pair, tuple) and len(pair) == 2 and isinstance(pair[0], HMaps)
        ):
            raise TypeError("map_make takes (HMaps, SignalModel) or a list of them")
    if not pairs:
        raise ValueError("map_make needs at least one (HMaps, SignalModel)")
    return pairs


def _solve(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> np.ndarray:
    x = np.full(b.shape, complex(np.nan, np.nan), dtype=complex)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return x
    try:
        x[idx] = np.linalg.solve(a[idx], b[idx, :, None])[..., 0]
    except np.linalg.LinAlgError:
        for i in idx:
            with contextlib.suppress(np.linalg.LinAlgError):
                x[i] = np.linalg.solve(a[i], b[i])
    return x


def solvable(
    a: np.ndarray,
    hits: np.ndarray,
    rcond_min: float = RCOND_MIN,
    among=None,
    chunk: int = CHUNK,
) -> np.ndarray:
    """Observed pixels whose system has a reciprocal condition number above
    ``rcond_min`` (among the pixels ``among``, all by default), computed for
    ``chunk`` pixels at a time."""
    ok = hits > 0
    if among is not None:
        ok &= np.asarray(among, dtype=bool)
    idx = np.flatnonzero(ok)
    for start in range(0, idx.size, chunk):
        sel = idx[start : start + chunk]
        with np.errstate(divide="ignore", invalid="ignore"):
            rcond = 1.0 / np.linalg.cond(a[sel])
        ok[sel] = np.isfinite(rcond) & (rcond > rcond_min)
    return ok


def _selection(a: np.ndarray, hits: np.ndarray, mask, chunk: int = CHUNK) -> np.ndarray:
    """Pixels to solve: ``mask`` (by default all) restricted to :func:`solvable`."""
    if mask is None:
        return solvable(a, hits, chunk=chunk)
    mask = np.asarray(mask, dtype=bool) & (hits > 0)
    ok = solvable(a, hits, among=mask, chunk=chunk)
    dropped = int((mask & ~ok).sum())
    if dropped:
        warnings.warn(
            f"{dropped} pixels of the mask have an ill-conditioned system "
            "and are not solved"
        )
    return mask & ok


def map_make(data, basis: Basis, mask=None) -> MapMakingResult:
    """Solve the map-making system.

    Args:
        data: ``(HMaps, SignalModel)``, or a list of them, one per detector.
            The amplitudes of the basis must mean the same for every detector
            of a list: detectors with different polarization angles are given
            in the frame of their polarizer (:meth:`.HMaps.rotate`, with
            ``pol_angle_rad = 0`` in their models), not as models with
            different ``pol_angle_rad`` on h-maps of the same frame, whose
            polarizations would be summed with different phases.

            A pair whose h-maps are weighted (``HMaps.from_samples(...,
            weights=w)``, from the samples of one of the detectors) adds the
            data ``w(t) d`` of its model ``d`` to that detector: it enters only
            the right-hand side. The data ``sum_j w_j(t) d_j`` describe a gain
            that changes with time (``w = g(t) - 1`` with the model of the
            detector, for a drift, steps between periods of observation or a
            modulation with the phase of the spin of a satellite) and the terms
            proportional to the velocity of the scan
            (:func:`sbm.systematics.scan_delay`), without approximation.
        basis: the components to solve for.
        mask: pixels to solve, among the observed pixels whose system is well
            conditioned (:func:`solvable`); all of these by default. To reproduce
            the selection of SBM 0.4 without HWP pass
            ``hmaps.crosslink_mask(threshold)``.

    Returns:
        :class:`MapMakingResult`; the pixels that are not solved are ``NaN``.
    """
    pairs = _as_pairs(data)
    plain = [pair for pair in pairs if not pair[0].weighted]
    if not plain:
        raise ValueError("map_make needs the unweighted h-maps of a detector")
    if len(pairs) == 1:
        hmaps, model = pairs[0]
        a = orientation_matrix(hmaps, basis)
        b = _rhs(hmaps, model, basis)
        hits = hmaps.hits
    else:
        npix = pairs[0][0].npix
        a = np.zeros((npix, basis.dimension, basis.dimension), dtype=complex)
        b = np.zeros((npix, basis.dimension), dtype=complex)
        hits = np.zeros(npix)
        for hmaps, model in pairs:
            weight = hmaps.hits
            b += weight[:, None] * _rhs(hmaps, model, basis)
            if not hmaps.weighted:
                a += weight[:, None, None] * orientation_matrix(hmaps, basis)
                hits = hits + hmaps.hits
    mask = _selection(a, hits, mask)
    x = _solve(a, b, mask)
    unsolved = mask & np.any(np.isnan(x), axis=1)
    if np.any(unsolved):
        warnings.warn(
            f"{int(unsolved.sum())} pixels of the mask have a singular system"
        )
        mask = mask & ~unsolved
    return MapMakingResult(basis=basis, solution=x.T.copy(), mask=mask)


class MapMaker:
    """Map-maker for fixed h-maps and basis, reused for many signal models.

    The system matrix depends only on the scan and the basis: it is inverted
    once in the solved pixels, and each model costs one product with its
    right-hand side. The result is that of :func:`map_make` for the same
    arguments, up to rounding errors.

    Args:
        hmaps: the h-maps of the detector (not weighted ones).
        basis: the components to solve for.
        mask: pixels to solve, as in :func:`map_make`.
        chunk: number of pixels whose condition number and inverse are computed
            at once; this bounds the working memory of these steps, while the
            matrices of every pixel, ``(npix, k, k)``, and the inverses of the
            solved pixels are held in memory.
    """

    def __init__(self, hmaps: HMaps, basis: Basis, mask=None, chunk: int = CHUNK):
        self.hmaps = hmaps
        self.basis = basis
        a = orientation_matrix(hmaps, basis)
        mask = _selection(a, hmaps.hits, mask, chunk)
        idx = np.flatnonzero(mask)
        inverse = np.empty((idx.size, basis.dimension, basis.dimension), dtype=complex)
        ok = np.ones(idx.size, dtype=bool)
        for start in range(0, idx.size, chunk):
            block = a[idx[start : start + chunk]]
            try:
                inverse[start : start + chunk] = np.linalg.inv(block)
            except np.linalg.LinAlgError:
                for j in range(block.shape[0]):
                    try:
                        inverse[start + j] = np.linalg.inv(block[j])
                    except np.linalg.LinAlgError:
                        ok[start + j] = False
        if not ok.all():
            warnings.warn(
                f"{int((~ok).sum())} pixels of the mask have a singular system"
            )
            mask = mask.copy()
            mask[idx[~ok]] = False
        self.mask = mask
        self._idx = idx[ok]
        self._inverse = inverse[ok]

    def __call__(self, model: SignalModel) -> MapMakingResult:
        b = _rhs(self.hmaps, model, self.basis)[self._idx]
        x = np.full(
            (self.basis.dimension, self.hmaps.npix),
            complex(np.nan, np.nan),
            dtype=complex,
        )
        x[:, self._idx] = np.einsum("pij,pj->ip", self._inverse, b)
        return MapMakingResult(basis=self.basis, solution=x, mask=self.mask)


# ---------------------------------------------------------------------- #
# White noise


def noise_covariance(
    hmaps: HMaps,
    basis: Basis,
    net_ukrts: float,
    sampling_rate_hz: float,
    mask=None,
) -> np.ndarray:
    """Covariance of the solved amplitudes for white noise, shape ``(npix, k, k)``.

    With a noise variance ``sigma^2 = NET^2 f_s`` per sample and ``N`` hits,
    ``Cov(y) = sigma^2 / N A^{-1}``. ``net_ukrts`` is the NET of the data that
    enter the map-maker: for a pair difference ``(d_T - d_B) / 2`` of two
    detectors with the same NET it is ``NET / sqrt(2)``. The covariance is
    ``NaN`` in the pixels that are not solved (as in :func:`map_make`).
    """
    a = orientation_matrix(hmaps, basis)
    mask = _selection(a, hmaps.hits, mask)
    cov = np.full(a.shape, complex(np.nan, np.nan), dtype=complex)
    idx = np.flatnonzero(mask)
    sigma2 = net_ukrts**2 * sampling_rate_hz
    cov[idx] = np.linalg.inv(a[idx]) * (sigma2 / hmaps.hits[idx])[:, None, None]
    return cov


def _real_transform(basis: Basis) -> np.ndarray:
    """Matrix T with ``y = T r`` from the real unknowns r = (I, Re Z, Im Z, ...)."""
    k = basis.dimension
    t = np.zeros((k, k), dtype=complex)
    i = 0
    for n, m in basis.couples:
        if (n, m) == (0, 0):
            t[i, i] = 1.0
            i += 1
        else:
            t[i, i], t[i, i + 1] = 1.0, 1j
            t[i + 1, i], t[i + 1, i + 1] = 1.0, -1j
            i += 2
    return t


def noise_maps(
    hmaps: HMaps,
    basis: Basis,
    net_ukrts: float,
    sampling_rate_hz: float,
    rng: np.random.Generator,
    mask=None,
) -> MapMakingResult:
    """A realization of white noise in the solved amplitudes, with the
    correlations of :func:`noise_covariance` (I-P, Q-U and templates)."""
    cov = noise_covariance(hmaps, basis, net_ukrts, sampling_rate_hz, mask)
    mask = ~np.isnan(cov[:, 0, 0])
    t = _real_transform(basis)
    t_inv = np.linalg.inv(t)
    idx = np.flatnonzero(mask)
    cov_r = np.einsum("ij,pjk,lk->pil", t_inv, cov[idx], t_inv.conj()).real
    cov_r = 0.5 * (cov_r + np.swapaxes(cov_r, 1, 2))
    chol = np.linalg.cholesky(cov_r)
    z = rng.standard_normal((idx.size, basis.dimension))
    r = np.einsum("pij,pj->pi", chol, z)
    y = np.full((hmaps.npix, basis.dimension), complex(np.nan, np.nan), dtype=complex)
    y[idx] = r @ t.T
    return MapMakingResult(basis=basis, solution=y.T.copy(), mask=mask)
