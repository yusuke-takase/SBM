Systematics
===========

Every function of :mod:`sbm.systematics` takes the :class:`.Sky` (or maps)
and physical parameters and returns a :class:`.SignalModel`. The model of a
detector is :func:`~sbm.systematics.sky_signal` plus the perturbations of its
systematics; :func:`~sbm.systematics.beam` is the whole signal through a beam
and replaces :func:`~sbm.systematics.sky_signal`. The templates are the
couples to add to the basis (:meth:`.Basis.extend`) to absorb the systematic;
each function carries them as ``.templates`` (and the kind of data as
``.data``), so that ``Basis.iqu(hwp=True).extend(sy.abs_pointing.templates)``
works. :data:`sbm.systematics.ALL` lists the signal models of the package:
:func:`~sbm.systematics.sky_signal` and every systematic.

The modules follow the path of the signal through the instrument:
``sky`` (the ideal detector), ``pointing``, ``optics`` (the beam), ``hwp`` and
``detector``.

.. sbm-table:: systematics

The table is built from :data:`sbm.systematics.ALL`; the components of each
model are given on the page of its function. The second-order terms of the
pointing need :attr:`.Sky.second_order`, the covariant second derivatives
computed exactly with healpy's spin transforms of the harmonic coefficients of
the sky (:func:`sbm.sky.second_order_maps`; only its ``transport=False`` maps,
the former finite differences, use ducc0).

The h-maps must hold every couple between the basis and the components of the
model; :func:`.map_make` names the missing ones. For instance the second-order
diff pointing with the templates :math:`(1,0), (3,0)` needs :math:`n` up to 7.

Effects on the complete signal
------------------------------

:func:`~sbm.systematics.nonlinear_response`,
:func:`~sbm.systematics.hwp_synchronous_gain`,
:func:`~sbm.systematics.hwp_angle_error` and
:func:`~sbm.systematics.filter_response` take the complete linear model of the
detector instead of the sky, because they act on everything that reaches the
detector: the sky signal, the HWP-synchronous signal
(:func:`~sbm.systematics.hwp_synchronous_signal`) and the other systematics.
Build that model first and add the perturbation they return::

    d = sy.sky_signal(sky, hwp=True) + sy.hwp_synchronous_signal(sky.npix, polarized={2: a2})
    model = d + sy.nonlinear_response(d, g1)

Several detectors
-----------------

:func:`.map_make` takes one ``(HMaps, SignalModel)`` per detector and sums their
systems. The amplitudes of the basis must then mean the same for every
detector: detectors with different polarization angles are given in the frame
of their own polarizer, with :meth:`.HMaps.rotate` and
:func:`sbm.conventions.polarizer_frame_angle`, and models with
``pol_angle_rad = 0``::

    data = [
        (hm.rotate(cv.polarizer_frame_angle(xi, hwp=True)), sy.sky_signal(sky, hwp=True))
        for hm, xi in zip(hmaps, pol_angles)
    ]
    result = sbm.map_make(data, sbm.Basis.iqu(hwp=True))

Two models with different ``pol_angle_rad`` on h-maps of the same frame would
be summed with different phases of the polarization (for an orthogonal pair
with the same pointing they cancel). In the frame of the polarizer the
directions measured from the reference axis of the focal plane change by the
same angle, and the phases of the HWP harmonics keep their dependence on the
polarization angle.

Signals that change with time
-----------------------------

Data of the form ``w(t) d``, a quantity of each sample times a signal model,
are projected with weighted orientation functions,
``HMaps.from_samples(..., weights=w)``, given to :func:`.map_make` as one more
pair of the detector; they enter only its right-hand side. This holds without
approximation for a gain that drifts, that differs between periods of
observation or that follows the phase of the spin of a satellite
(``w = g(t) - 1`` with the model of the detector), and for the terms of
:func:`~sbm.systematics.scan_delay` when the velocity of the scan changes
(the weights are its two components in the frame of the detector and the rate
of the crossing angle, with the models of unit velocity and unit rate).

Frequency bands
---------------

The response of the instrument within a band is averaged with the spectrum of
each component of the sky, and the models of the components are summed
(:mod:`sbm.bandpass`): :func:`~sbm.bandpass.band_average` for the quantities
in which the data are linear (the harmonics of a Mueller matrix, the
coefficients of a beam), :func:`~sbm.bandpass.effective_polarization_angle`
for a polarization angle, whose average is an angle and a polarization
efficiency.
