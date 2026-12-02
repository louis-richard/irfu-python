pyrfu.mms
=========

.. module:: pyrfu.mms

.. currentmodule:: pyrfu.mms

Routines specific to the Magnetospheric Multiscale (MMS) mission: data access,
field and wave analysis, FPI particle distributions and moments, and the
energetic particle instruments (EIS, FEEPS) and HPCA.

.. code-block:: python

    from pyrfu import mms

    mms.db_init(default="local", local="/Volumes/mms")

    tint = ["2019-09-14T07:54:00.000", "2019-09-14T08:11:00.000"]
    b_gse = mms.get_data("b_gse_fgm_srvy_l2", tint, 1)

Data access configuration
-------------------------

The files read from the SDC and AWS are kept in a cache, so that reading the
same data again needs no network: up to 1 GB, each file removed 4 h after its
last use, in the user cache directory (e.g. ``~/Library/Caches/pyrfu/mms`` on
macOS, ``~/.cache/pyrfu/mms`` on Linux), in the layout of the SDC. The file
listings are kept for 4 h, so a file reprocessed meanwhile is seen after that,
or after :func:`clear_cache`. :func:`db_init` sets the size, the age and the
directory, or turns the cache off (``mms.db_init(cache=False)``).

.. autosummary::
   :toctree: generated/
   :nosignatures:

   db_init
   db_get_ts
   db_get_variable
   cache_info
   clear_cache

Finding and downloading files
-----------------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   list_files
   list_files_sdc
   list_files_aws
   list_files_ancillary
   list_files_ancillary_sdc
   download_data
   download_ancillary
   copy_files
   copy_files_ancillary
   load_brst_segments

.. _api-mms-loading:

Loading data
------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   get_data
   get_ts
   get_variable
   get_dist
   get_pitch_angle_dist
   get_gyrophase_dist
   load_ancillary
   tokenize

Fields, coordinates and spacecraft potential
--------------------------------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   dsl2gse
   dsl2gsm
   rotate_tensor
   correct_edp_probe_timing
   dft_time_shift
   fft_bandpass
   scpot2ne
   probe_align_times
   probe_fields
   mms4_displacement

Waves
-----

.. autosummary::
   :toctree: generated/
   :nosignatures:

   fk_power_spectrum
   fk_power_spectrum_4sc
   fk_power_spectrum_e80
   lh_wave_analysis
   whistler_b2e
   estimate_phase_speed

.. _api-mms-fpi:

FPI particle distributions
--------------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   vdf_elim
   vdf_einterp
   vdf_movmean
   vdf_omni
   vdf_spectr
   vdf_to_e64
   vdf_mask
   vdf_counts
   vdf_one_count
   vdf_error
   vdf_find_low_counts
   vdf_remove_noise
   vdf_hires
   vdf_velocity
   vdf_d3v
   vdf_solid_angle
   vdf_partial_density
   vdf_flux
   pad_palim
   edi_amb_pad
   pad_diffusion
   psd_rebin
   vdf_rebin
   vdf_cuts
   vdf_shift
   vdf_macroparticles
   vdf_frame_transformation
   vdf_projection
   reduce
   vdf_reduce
   make_model_vdf
   make_model_kappa
   calculate_epsilon

Moments and background removal
------------------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   psd_moments
   remove_edist_background
   remove_idist_background
   remove_imoms_background
   psd_moments_err
   psd_anisotropy
   hires_moments

.. _api-mms-vdf-nan:

Missing data in the distributions
---------------------------------

In the distributions (skymaps, pitch-angle distributions and their spectra),
a bin of 0 was measured and has no particles (the empty bins of FPI), and a
NaN bin has no data: it was not measured (the channels masked by
:func:`vdf_mask`, the half-spins not complete of HPCA, outside the field of
view or the domain of a model) or is invalid (e.g. the counts of
:func:`vdf_counts`). The distribution routines treat them in the same way:

- integrals (:func:`psd_moments`, :func:`psd_moments_err`, :func:`vdf_rebin`,
  :func:`vdf_shift`, :func:`reduce`, :func:`calculate_epsilon`): the NaN bins
  add nothing;
- means (:func:`vdf_omni`, :func:`get_pitch_angle_dist`, :func:`pad_palim`,
  :func:`pyrfu.pyrf.average_vdf`): the NaN bins are left out, and the
  weights (solid angles) are those of the bins with data;
- sums (``method="sum"``, for counts): the NaN bins are left out;
- without any bin with data (a time, an energy channel, an averaging window
  or a pitch-angle bin), the result is NaN (no data), not 0 (no particles).

:func:`vdf_projection` sets the bins of 0 to NaN for its logarithmic colour
scale.

Unit conversions
----------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   def2psd
   dpf2psd
   psd2def
   psd2dpf
   vdf_convert
   spectr_to_dataset

Energetic Ion Spectrometer (EIS)
--------------------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   get_eis_allt
   eis_omni
   eis_spin_avg
   eis_moments
   eis_pad
   eis_pad_spin_avg
   eis_pad_combine_sc
   eis_ang_ang
   eis_skymap
   eis_skymap_combine_sc
   eis_spec_combine_sc
   eis_combine_proton_spec
   eis_combine_proton_pad
   eis_combine_proton_skymap
   eis_proton_correction

Fly's Eye Energetic Particle Spectrometer (FEEPS)
-------------------------------------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   get_feeps_alleyes
   get_feeps_omni
   feeps_active_eyes
   feeps_energy_table
   feeps_corrections
   feeps_correct_energies
   feeps_flat_field_corrections
   feeps_remove_bad_data
   feeps_remove_sun
   feeps_remove_sunlit_sectors
   read_feeps_sector_masks_csv
   feeps_split_integral_ch
   feeps_omni
   feeps_spin_avg
   feeps_avg_4sc
   feeps_pitch_angles
   feeps_pad
   feeps_pad_spin_avg
   feeps_sector_spec
   feeps_skymap

Hot Plasma Composition Analyzer (HPCA)
--------------------------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   get_hpca_dist
   hpca_energies
   hpca_calc_anodes
   hpca_spin_sum
   hpca_pad
   hpca_skymap
