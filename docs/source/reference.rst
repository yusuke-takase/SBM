API reference
=============

Scan, signal and map-making
---------------------------

.. autosummary::
   :toctree: generated/

   sbm.HMaps
   sbm.SignalModel
   sbm.SpinComponent
   sbm.Basis
   sbm.Sky
   sbm.SphericalHarmonics
   sbm.MapMakingResult
   sbm.map_make
   sbm.MapMaker
   sbm.orientation_matrix
   sbm.noise_covariance
   sbm.noise_maps

Systematics
-----------

.. autosummary::
   :toctree: generated/

   sbm.systematics.sky_signal
   sbm.systematics.diff_gain
   sbm.systematics.diff_pointing
   sbm.systematics.bandpass_mismatch
   sbm.systematics.abs_pointing
   sbm.systematics.hwp_wedge
   sbm.systematics.hwp_beam_moments
   sbm.systematics.hwp_ip
   sbm.systematics.hwp_mueller
   sbm.systematics.hwp_synchronous_signal
   sbm.systematics.hwp_synchronous_gain
   sbm.systematics.hwp_angle_error
   sbm.systematics.polarization_angle
   sbm.systematics.polarization_efficiency
   sbm.systematics.nonlinear_response
   sbm.systematics.filter_response
   sbm.systematics.scan_delay
   sbm.systematics.beam
   sbm.systematics.offset_lobe
   sbm.systematics.pair_beam
   sbm.systematics.diff_beam_moments
   sbm.systematics.systematic

Spin weights
------------

.. autosummary::
   :toctree: generated/

   sbm.spin.SpinMap
   sbm.spin.spin_weight
   sbm.spin.SpinWeightError

Beam convolution
----------------

.. autosummary::
   :toctree: generated/

   sbm.beam.convolve
   sbm.beam.beam_transfer
   sbm.beam.pencil
   sbm.beam.gaussian
   sbm.beam.elliptical
   sbm.beam.displace
   sbm.beam.rotate_polarizer
   sbm.sky.second_order_maps
   sbm.sky.spin_derivatives

Frequency bands
---------------

.. autosummary::
   :toctree: generated/

   sbm.bandpass.band_average
   sbm.bandpass.effective_polarization_angle

Spectra and forecasts
---------------------

.. autosummary::
   :toctree: generated/

   sbm.generate_cmb
   sbm.load_fiducial_cl
   sbm.load_fiducial_cl_lens
   sbm.load_fiducial_cl_tens
   sbm.c2d
   sbm.d2c
   sbm.forecast
   sbm.get_cmap

Testing a model
---------------

.. autosummary::
   :toctree: generated/

   sbm.testing.random_samples
   sbm.testing.tod_from_components
   sbm.testing.least_squares
   sbm.testing.assert_matches_tod
   sbm.testing.RealSky
