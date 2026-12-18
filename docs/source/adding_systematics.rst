Adding a systematic
===================

A systematic is a function that writes the perturbation of the data of a
detector as spin components. It does not know the scan nor the map-maker, so
adding one touches three places: the function, its test, and the table of
:doc:`systematics`. The tutorial ``notebooks/adding_a_systematic.ipynb`` goes
through the same steps with the example below, and :doc:`thesis_systematics`
takes the systematics of the thesis of Y. Takase from their equations to the
code.

Where things are
----------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - File
     - Contents
   * - ``sbm/systematics/sky.py``
     - ``sky_signal``: the ideal detector, to which the perturbations are added
   * - ``sbm/systematics/pointing.py``
     - pointing offsets (``diff_pointing``, ``abs_pointing``, ``hwp_wedge``)
   * - ``sbm/systematics/optics.py``
     - the beam
   * - ``sbm/systematics/hwp.py``
     - the half-wave plate (``hwp_mueller``, ``hwp_ip``)
   * - ``sbm/systematics/detector.py``
     - gains, bandpasses, polarization angles
   * - ``sbm/beam.py``
     - beam convolution (:func:`.convolve`) and the beams ``pencil``,
       ``gaussian``, ``elliptical``
   * - ``sbm/harmonics.py``
     - :class:`.SphericalHarmonics`: coefficients of a sky or a beam
   * - ``sbm/systematics/_registry.py``
     - the ``@systematic`` decorator and the list ``ALL``
   * - ``sbm/signal_model.py``
     - :class:`.SignalModel`: spin components, sums and products
   * - ``sbm/sky.py``
     - :class:`.Sky`: ``i``, ``p``, ``eth_i``, ``eth_bar_i``, ``eth_p``,
       ``eth_bar_p`` and ``second_order``
   * - ``sbm/testing.py``
     - TOD in real space and their least-squares fit (:mod:`sbm.testing`)
   * - ``tests/test_systematics.py``
     - one or more cases per systematic, checked automatically

Step 1: the model
-----------------

Write the TOD with the systematic in the conventions of :doc:`conventions`
(``I`` at ``(0,0)``, ``P/2`` at |pol| without HWP or |pol_hwp| behind a HWP)
and keep the difference with the ideal detector. An error ``delta`` on the
polarization angle of a detector without HWP rotates the polarization by
``e^{-2i delta}``, so the perturbation is ``(e^{-2i delta} - 1) P / 2`` at
|pol|.

Step 2: the function
--------------------

Add it to the module of the stage where the systematic acts, declared with
``@systematic``:

.. literalinclude:: ../../sbm/systematics/detector.py
   :language: python
   :pyobject: polarization_angle

and import it in ``sbm/systematics/__init__.py``. The couples of the
polarization come from :mod:`sbm.conventions`; do not write them as numbers.

* ``data`` is the data the model describes: ``"pair"``, the pair difference
  ``(d_T - d_B) / 2`` of two orthogonal detectors without HWP; ``"single"``, the
  data of one detector, not differenced, without HWP; ``"single_hwp"``, one
  detector behind a HWP; ``"any"``, several of these, chosen by the arguments
  (as ``hwp`` and ``pair_difference`` of :func:`~sbm.systematics.sky_signal`).
* ``templates`` are the couples whose amplitudes the map-maker can fit to
  absorb the first-order perturbation (``Basis.extend(f.templates)``); leave it
  empty if there is none.
* A component given at ``(n, m)`` stands for itself and its conjugate at
  ``(-n, -m)``; components at the same or opposite couples are summed, and
  ``(0, 0)`` must be real.
* The component at ``(n, m)`` has spin weight ``n``: the spin weights of its
  factors (``I`` 0, ``P`` 2, ``eth I`` 1, ``eth P`` 3, ``eth_bar P`` 1, numbers 0,
  see :doc:`conventions`) add up to ``n``. The maps of the :class:`.Sky` carry
  their spin weight, so that a term at the wrong couple, a missing conjugate or
  a derivative of the wrong kind raises :class:`~sbm.spin.SpinWeightError` as
  soon as the model is built. Build the components from the maps of the
  :class:`.Sky`; plain arrays are not checked, and
  ``tests/test_spin.py`` fails for a systematic whose components are not
  checked (unless it is listed in ``UNCHECKED`` there, with the reason).
* Angles end in ``_rad``; the docstring states the TOD model, the convention of
  the parameters and the templates.

The decorator only attaches ``data`` and ``templates`` to the function and
appends it to :data:`sbm.systematics.ALL`; the function is called as usual.

Step 3: the test
----------------

Write the TOD of the same signal in real space, without spin components, and
add a case to ``cases()`` in ``tests/test_systematics.py``:

.. literalinclude:: ../../tests/test_systematics.py
   :language: python
   :start-after: # start of the example of docs/source/adding_systematics.rst
   :end-before: # end of the example
   :dedent: 4

``real`` is a :class:`sbm.testing.RealSky` (random values and derivatives in
every pixel, with a detector that samples the sky at an offset pointing) and
the TOD here use litebird_sim's angles. The tests then check that
:func:`.map_make` of the model is the least-squares fit of the TOD in several
bases. If the systematic has templates, add ``absorbed=lambda: (base, base +
perturbation)`` with parameters for which the templates absorb it exactly; the
tests check that the polarization does not change. A systematic without a case,
or with templates but no ``absorbed`` case, fails ``test_every_systematic_has_a_case``.

Step 4: the documentation
-------------------------

Add a row to the table of :doc:`systematics` (``test_every_systematic_is_documented``
checks it) and the function to :doc:`reference`.

Checklist
---------

#. Perturbation written as spin components, in the module of its stage.
#. ``@systematic(data=..., templates=...)`` and the import in ``__init__.py``.
#. A real-space TOD case (and an ``absorbed`` case if it has templates).
#. A row in :doc:`systematics`, an entry in :doc:`reference` and in ``CHANGELOG.md``.
#. ``pytest`` passes.

Other kinds of systematics
--------------------------

* **Signals that do not depend on the sky**, such as the differential emission
  of the optics seen by the two detectors of a pair, or the emission of the
  HWP: constant maps at ``(0, 0)`` (pair difference) or at ``(0, m)`` (HWP
  harmonics ``m``), as :func:`~sbm.systematics.hwp_synchronous_signal` builds
  them.
* **Effects on the complete signal**: the product of two models is the model of
  the product of their signals, so a non-linear response ``d + g1 d**2`` is
  ``d + g1 * (d * d)`` for a model ``d`` that includes the sky and the other
  systematics (:func:`~sbm.systematics.nonlinear_response`). The functions that
  take a model instead of a sky (:func:`~sbm.systematics.hwp_synchronous_gain`,
  :func:`~sbm.systematics.hwp_angle_error`,
  :func:`~sbm.systematics.filter_response`) act in the same way on everything
  that is in it.
* **The HWP**: non-idealities of its Mueller matrix, constant or varying with the
  HWP angle, are harmonics of :func:`~sbm.systematics.hwp_mueller`.
