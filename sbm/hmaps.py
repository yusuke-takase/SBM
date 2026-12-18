"""Orientation functions (h-maps) of a detector.

SBM describes the scanning strategy through the orientation functions
``h̃_{n,m}(p)``, the averages over the samples falling in pixel ``p`` of the
factor of :mod:`sbm.conventions` (:func:`~sbm.conventions.projection_parts`),
with the crossing angle ``psi`` of the detector and the HWP angle ``phi``.
``h̃_{-n,-m}`` is the complex conjugate of ``h̃_{n,m}`` and ``h̃_{0,0} = 1``.

The h-map files of litebird_sim and Falcons.jl hold the same functions at the
couples of :func:`~sbm.conventions.litebird_sim_couple`; :meth:`HMaps.load`
and :meth:`HMaps.save` convert between the two.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import h5py
import healpy as hp
import numpy as np

from .conventions import (
    Couple,
    canonical,
    from_0_4,
    litebird_sim_couple,
    projection_parts,
)


class HMaps:
    """Orientation functions and hit counts of one detector (or of a set of
    detectors with the same signal model).

    Args:
        h: maps of ``h̃_{n,m}`` indexed by ``(n, m)``. A couple and its opposite
            are the same information; only one of them is needed.
        hits: number of samples per pixel.
        duration_s, sampling_rate_hz, coordinate_system, name: metadata of the
            observation, kept when the maps are saved.
        mean: for weighted orientation functions, the average of the weight in
            every pixel (the function at ``(0, 0)``).

    The maps are not modified after construction. Unobserved pixels have
    ``hits == 0`` and ``h̃ == 0``.

    Weighted orientation functions (``HMaps.from_samples(..., weights=w)``) are
    the averages of a real quantity ``w`` of each sample times the same factor,
    ``<w e^{i(n psi + m phi)}>``. They project data of the form ``w(t) d``, with
    ``d`` a signal model: a gain that changes with time or with the phase of
    the spin of a satellite, the velocity of the scan (see :func:`sbm.map_make`).
    """

    def __init__(
        self,
        h: dict,
        hits,
        *,
        duration_s: float | None = None,
        sampling_rate_hz: float | None = None,
        coordinate_system: str | None = None,
        name: str | None = None,
        mean=None,
    ):
        hits = np.array(hits, dtype=float)  # a copy: it is made read-only
        self.nside = hp.npix2nside(hits.size)
        self.hits = hits
        self.hits.setflags(write=False)
        self._h = {}
        for (n, m), value in h.items():
            key, conj = canonical(n, m)
            if key == (0, 0):
                continue
            value = np.asarray(value, dtype=complex)
            if value.shape != hits.shape:
                raise ValueError(
                    f"h_{{{n},{m}}} has shape {value.shape}, expected {hits.shape}"
                )
            value = np.conj(value) if conj else value.copy()
            value.setflags(write=False)
            self._h.setdefault(key, value)
        self.duration_s = duration_s
        self.sampling_rate_hz = sampling_rate_hz
        self.coordinate_system = coordinate_system
        self.name = name
        self._mean = None
        if mean is not None:
            mean = np.array(mean, dtype=complex)
            if mean.shape != hits.shape:
                raise ValueError(f"mean has shape {mean.shape}, expected {hits.shape}")
            mean.setflags(write=False)
            self._mean = mean

    @property
    def npix(self) -> int:
        return self.hits.size

    @property
    def weighted(self) -> bool:
        """Whether these are weighted orientation functions."""
        return self._mean is not None

    @property
    def couples(self) -> list[Couple]:
        """Canonical couples available (``(0, 0)`` is always available)."""
        return sorted(self._h)

    def has(self, n: int, m: int) -> bool:
        key, _ = canonical(n, m)
        return key == (0, 0) or key in self._h

    def h(self, n: int, m: int) -> np.ndarray:
        """Return ``h̃_{n,m}`` (``h̃_{0,0} = 1`` in every pixel)."""
        key, conj = canonical(n, m)
        if key == (0, 0):
            if self._mean is not None:
                return self._mean
            return np.ones(self.npix, dtype=complex)
        try:
            value = self._h[key]
        except KeyError:
            raise KeyError(
                f"h_{{{n},{m}}} is not in these h-maps; available couples "
                f"(and their conjugates): {self.couples}"
            ) from None
        return np.conj(value) if conj else value

    def crosslink_mask(self, threshold: float) -> np.ndarray:
        """Observed pixels with ``|h̃_{2,0}| < threshold``.

        This is the pixel selection of the map-maker of SBM 0.4 without HWP,
        whose ``xlink_threshold`` was 1 by default.
        """
        return (self.hits > 0) & (np.abs(self.h(2, 0)) < threshold)

    def rotate(self, angle_rad: float) -> HMaps:
        """The h-maps of the same samples with the crossing angle ``psi + angle_rad``.

        ``h̃_{n,m}`` is multiplied by the factor of
        :func:`~sbm.conventions.projection_parts` at the angle ``n angle_rad``;
        the hits and the metadata are kept.

        With ``angle_rad =`` :func:`~sbm.conventions.polarizer_frame_angle`
        ``(xi, hwp)`` these are the h-maps of a detector of polarization angle
        ``xi`` in the frame of its own polarizer, in which its ideal signal is
        ``sky_signal(sky, hwp)`` with ``pol_angle_rad = 0``. Detectors with
        different polarization angles are solved together in this frame
        (:func:`sbm.map_make` with one ``(HMaps, SignalModel)`` per detector):
        the amplitude at the couple of the polarization is then ``P`` for each
        of them. Angles of the model measured from the reference axis of the
        focal plane, such as the direction ``chi`` of a pointing offset, become
        ``chi - angle_rad`` in the rotated frame; phases that depend only on the
        HWP angle do not change.
        """
        h = {}
        for (n, m), value in self._h.items():
            re, im = projection_parts(n, 0, angle_rad, 0.0)
            h[(n, m)] = (re + 1j * im) * value
        return HMaps(
            h,
            self.hits,
            duration_s=self.duration_s,
            sampling_rate_hz=self.sampling_rate_hz,
            coordinate_system=self.coordinate_system,
            name=self.name,
            mean=self._mean,
        )

    # ------------------------------------------------------------------ #
    # Construction

    @classmethod
    def from_samples(
        cls,
        nside: int,
        pixels,
        psi,
        phi=None,
        couples: Iterable[Couple] = (),
        weights=None,
        **metadata,
    ) -> HMaps:
        """Compute the orientation functions of a set of samples.

        Args:
            nside: HEALPix resolution.
            pixels: pixel index of each sample.
            psi: crossing angle of each sample, in the SBM convention (radians).
            phi: HWP angle of each sample (radians); zero if omitted.
            couples: the ``(n, m)`` to compute.
            weights: a real quantity of each sample; the result is then the
                weighted orientation functions ``<w e^{i(n psi + m phi)}>``
                (averages over all the samples of the pixel), with ``<w>`` at
                ``(0, 0)``.
        """
        pixels = np.asarray(pixels)
        psi = np.asarray(psi, dtype=float)
        phi = np.zeros_like(psi) if phi is None else np.asarray(phi, dtype=float)
        npix = hp.nside2npix(nside)
        hits = np.bincount(pixels, minlength=npix).astype(float)
        seen = hits > 0
        if weights is not None:
            weights = np.asarray(weights, dtype=float)
            if weights.shape != pixels.shape:
                raise ValueError("weights must have one value per sample")
            mean = np.bincount(pixels, weights=weights, minlength=npix)
            mean[seen] /= hits[seen]
            metadata["mean"] = mean
        h = {}
        for n, m in couples:
            key, _ = canonical(n, m)
            if key == (0, 0) or key in h:
                continue
            re, im = projection_parts(key[0], key[1], psi, phi)
            if weights is not None:
                re, im = weights * re, weights * im
            value = np.zeros(npix, dtype=complex)
            value.real = np.bincount(pixels, weights=re, minlength=npix)
            value.imag = np.bincount(pixels, weights=im, minlength=npix)
            value[seen] /= hits[seen]
            h[key] = value
        return cls(h, hits, **metadata)

    @staticmethod
    def combine(hmaps: Sequence[HMaps]) -> HMaps:
        """Hit-weighted combination of the h-maps of several detectors.

        Map-making with the combination is the same as map-making with each
        detector when they share the same signal model. The h-maps do not hold
        the polarization angle of the detectors, which changes their signal
        model: combine only detectors with the same polarization angle, or
        h-maps taken to the frame of the polarizer of each detector
        (:meth:`rotate`).
        """
        hmaps = list(hmaps)
        if not hmaps:
            raise ValueError("no h-maps to combine")
        if any(hm.weighted for hm in hmaps):
            raise ValueError("weighted orientation functions are not combined")
        couples = set(hmaps[0].couples)
        for other in hmaps[1:]:
            if other.nside != hmaps[0].nside:
                raise ValueError("the h-maps have different nside")
            couples &= set(other.couples)
        hits = np.sum([hm.hits for hm in hmaps], axis=0)
        seen = hits > 0
        h = {}
        for key in sorted(couples):
            value = np.sum([hm.hits * hm.h(*key) for hm in hmaps], axis=0)
            value[seen] /= hits[seen]
            value[~seen] = 0.0
            h[key] = value
        durations = [hm.duration_s for hm in hmaps]
        return HMaps(
            h,
            hits,
            duration_s=max(durations) if None not in durations else None,
            sampling_rate_hz=hmaps[0].sampling_rate_hz,
            coordinate_system=hmaps[0].coordinate_system,
            name=None,
        )

    # ------------------------------------------------------------------ #
    # Files

    @classmethod
    def load(cls, path) -> HMaps:
        """Read an h-map file of litebird_sim or Falcons.jl (``h_maps_det_<name>.h5``).

        The ``(0, 0)`` group holds the hit counts. The couples are converted with
        :func:`~sbm.conventions.litebird_sim_couple`.
        """
        with h5py.File(path, "r") as f:
            groups = {}
            for key in f:
                couple = _parse_couple(key)
                if couple is not None:  # other groups or datasets are ignored
                    groups[couple] = f[key]
            if (0, 0) not in groups:
                raise ValueError(f"{path} has no (0, 0) group with the hit counts")
            hits = np.asarray(groups[(0, 0)]["Re"][()], dtype=float)
            h = {}
            for (n, m), group in groups.items():
                if (n, m) == (0, 0):
                    continue
                value = group["Re"][()] + 1j * group["Im"][()]
                key, conj = canonical(*litebird_sim_couple(n, m))
                h.setdefault(key, np.conj(value) if conj else value)
            attrs = dict(f.attrs)
        return cls(
            h,
            hits,
            duration_s=_float_or_none(attrs.get("duration_s")),
            sampling_rate_hz=_float_or_none(attrs.get("sampling_rate_Hz")),
            coordinate_system=_str_or_none(attrs.get("coordinate_system")) or None,
            name=_str_or_none(attrs.get("det")) or None,
        )

    @classmethod
    def load_legacy(cls, path) -> HMaps:
        """Read a cross-link file in the format of SBM 0.4 (``h``, ``hitmap``,
        ``toml/spin_n``, ``toml/spin_m``, ``ss``), as written by Falcons.jl 1.0.

        The values are those that ``ScanFields.get_xlink`` returned, in the
        convention of SBM 0.4: the ``n = 0`` couples are the conjugates of the
        stored ``(0, -m)``. Each couple of the file is converted with
        :func:`~sbm.conventions.from_0_4`.
        """
        with h5py.File(path, "r") as f:
            hits = np.asarray(f["hitmap"][()], dtype=float)
            stored = f["h"][()]
            spins_n = [int(n) for n in f["toml"]["spin_n"][()]]
            spins_m = [int(m) for m in f["toml"]["spin_m"][()]]
            ss = {key: f["ss"][key][()] for key in f["ss"] if key != "quat"}
        stored = np.where(np.isnan(stored), 0.0, stored)
        h = {}
        for i_n, n in enumerate(spins_n):
            for i_m, m in enumerate(spins_m):
                # the stored (0, m > 0) are not used, as in ScanFields.get_xlink
                if n > 0 or (n == 0 and m < 0):
                    key, conj = canonical(*from_0_4(n, m))
                    value = stored[:, i_m, i_n]
                    h[key] = np.conj(value) if conj else value
        name = ss.get("name")
        if isinstance(name, np.ndarray):
            name = name[0] if name.size else None
        return cls(
            h,
            hits,
            duration_s=_float_or_none(ss.get("duration")),
            sampling_rate_hz=_float_or_none(ss.get("sampling_rate")),
            coordinate_system=_str_or_none(ss.get("coord")),
            name=_str_or_none(name),
        )

    def save(self, path) -> Path:
        """Write the maps as an h-map file of litebird_sim and Falcons.jl.

        Every couple is written in their convention
        (:func:`~sbm.conventions.litebird_sim_couple`), with ``n >= 0``; the ``(0, 0)`` group holds the hit counts. The coordinate
        system must be known, ``"Galactic"`` or ``"Ecliptic"`` (or ``"G"``,
        ``"E"``): set :attr:`coordinate_system` first for maps computed with
        :meth:`from_samples`.
        """
        if self.weighted:
            raise ValueError("weighted orientation functions have no file format")
        frame = _LBS_COORDINATES.get(self.coordinate_system, self.coordinate_system)
        if frame not in _LBS_COORDINATES.values():
            raise ValueError(
                f"the coordinate system of the h-maps is {self.coordinate_system!r}: "
                "set hmaps.coordinate_system to 'Galactic' or 'Ecliptic' before "
                "saving (the files of litebird_sim and Falcons.jl need one of them)"
            )
        path = Path(path)
        with h5py.File(path, "w") as f:
            f.attrs["coordinate_system"] = frame
            f.attrs["det"] = self.name or ""
            f.attrs["detector_split"] = "full"
            f.attrs["time_split"] = "full"
            # litebird_sim reads both attributes; NaN stands for unknown
            f.attrs["duration_s"] = _nan_if_none(self.duration_s)
            f.attrs["sampling_rate_Hz"] = _nan_if_none(self.sampling_rate_hz)
            f["0,0/Re"] = self.hits
            f["0,0/Im"] = np.zeros_like(self.hits)
            for n, m in self.couples:
                value = self.h(n, m)
                n_file, m_file = litebird_sim_couple(n, m)
                f[f"{n_file},{m_file}/Re"] = value.real
                f[f"{n_file},{m_file}/Im"] = value.imag
        return path


# names of litebird_sim's CoordinateSystem for the codes of the legacy files
_LBS_COORDINATES = {"G": "Galactic", "E": "Ecliptic"}


def _parse_couple(key: str):
    """``(n, m)`` of a group name ``"n,m"``, ``None`` for any other name."""
    parts = key.split(",")
    if len(parts) != 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def _float_or_none(value):
    if value is None:
        return None
    value = float(value)
    return None if np.isnan(value) else value


def _nan_if_none(value):
    return np.nan if value is None else float(value)


def _str_or_none(value):
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode()
    return str(value)
