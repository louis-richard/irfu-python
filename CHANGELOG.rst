Changelog
=========

2.6.8 (2026-12-07)
------------------

This release adds the current balance of a Langmuir probe (currents and
floating potential), pitch-angle distributions of the EIS and FEEPS fluxes
integrated over energy, finer sectors and a logarithmic speed axis for the
projections of distributions, and an example notebook of HPCA O+
distributions. It fixes the spin axis of the DEFATT attitude in the
transformations to GSE and GSM, which was not precessed from J2000, the
current of an attracted species to a wire at large potentials, and Monte
Carlo particles dropped by ``pyrf.int_sph_dist``.

New features
^^^^^^^^^^^^

- ``lp.LangmuirProbe``: ``current``, the total, photo and per-species
  currents (A) of the probe at given potentials, and
  ``floating_potential``, the potential of zero total current (with an
  optional bias current), solved to 1e-12 V. irfu-matlab interpolates the
  currents on its grid of potentials; the currents agree with irfu-matlab
  ``lp.current`` to 5e-16.
- ``lp.photo_current``: the ``"default"`` surface, a photoemission of
  5.6e-5 A/m^2 at 1 AU and 0 V, which irfu-matlab takes when no surface
  material is given (the default flag of pyrfu stays ``"cluster"``).
- ``mms.eis_pad`` and ``mms.feeps_pad``: ``method="integral"``, the
  pitch-angle distribution of the flux integrated over the energy channels
  of the range (the flux times the channel widths), in 1/(cm^2 s sr) for a
  flux in 1/(cm^2 s sr keV). A telescope or eye with a NaN channel is left
  out of the bin. ``mms.eis_pad_spin_avg`` and ``mms.eis_pad_combine_sc``
  accept it.
- ``mms.vdf_projection``: ``n_phi`` (keyword-only), the number of azimuthal
  sectors of the projection plane (default the azimuths of the
  distribution). With the angular widths of the bins (EIS, FEEPS, HPCA), up
  to 5 times the azimuths fill the plane: 32 sectors give a round
  projection of the EIS and FEEPS survey skymaps (8 azimuths) instead of an
  octagon. It sets how finely the plane is drawn, not the angular
  resolution.
- ``plot.plot_projection``: ``v_scale="log"`` and ``v_min`` (keyword-only),
  the projection on a radius log10(v / v_min) with circles at the powers of
  10 of the speed. The first ten channels of FPI-DES take 29 % of the radius
  instead of 6.5 %.

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

- ``mms.dsl2gse``, ``mms.dsl2gsm`` and ``mms.rotate_tensor`` (``"gse"``,
  ``"gsm"``) with DEFATT, and ``mms.eis_ang_ang`` in GSE: the right
  ascension and declination of the spin axis, in GEI J2000, are precessed
  to the mean equinox of date (IAU 1976) before the transformation, as
  ``pyrf.cotrans`` takes GEI of date. The spin axis was off by about
  2e-4 rad; the results change by 1-4e-4 of B. Median difference from the
  FGM GSE data on a day of DMPA survey data (``axis="l"``): 2.2e-4 -> 5.8e-5
  of B (MMS1 2017-07-06), 2.6e-4 -> 1.4e-4 (MMS2 2016-01-07), 5.1e-4 ->
  4.4e-4 (MMS1 2019-09-14, dominated by the direction of the Sun, see
  Documentation). irfu-matlab ``mms_dsl2gse`` does not precess the angles.
- ``mms.eis_skymap``: the angular widths of the bins (``delta_phi_*``,
  ``delta_theta_*``), used by the routines that integrate over the bins:
  ``mms.reduce`` -0.9 % (the exact solid angle of the polar bands),
  ``mms.vdf_projection`` +0.45 % (the bands sampled across their extent);
  ``mms.psd_moments`` unchanged (MMS2 EIS ExTOF survey, 2017-07-23).
- ``lp.thermal_current`` (and ``lp.LangmuirProbe``): the current of an
  attracted species to a cylinder with ``scipy.special.erfcx``. The term
  exp(x) erfc(sqrt(x)), x = ``|qU| / kT``, lost its digits as x grows: off by
  5e-3 at x = 30, 0 from x = 36 (the total 1.2-1.4 % low), NaN above
  x = 709. Unchanged to 3e-8 below x = 20. irfu-matlab ``lp.thermal_current``
  has the same cancellation.
- ``pyrf.int_sph_dist`` (and ``mms.reduce``): a Monte Carlo particle whose
  transverse (1d) or out-of-plane (2d, 3d) speed equals its speed to
  rounding is no longer dropped, also with the default angle limits. On 300
  FPI-DIS burst distributions (MMS1 2017-07-06), 2 of 19200 bins of a 1d
  reduction change, the total by 8.1e-8.

Changed behaviour
^^^^^^^^^^^^^^^^^

- ``pyrf.c_4_v_xcorr``: ``ValueError`` for a constant pattern (the given
  one, or MMS1 in ``tint`` by default), which has no timing information. It
  raised ``LinAlgError`` (``fit="scale"``) or gave NaN delays with warnings.

Other fixes
^^^^^^^^^^^

- ``mms.reduce``: azimuthal widths given once per bin (as the EIS skymaps
  have) are broadcast over time; they raised ``IndexError``.

Documentation
^^^^^^^^^^^^^

- Example notebook of HPCA O+ distributions across a magnetotail
  reconnection exhaust (MMS1 2017-08-04, Kolstø et al. 2021): skymaps per
  half-spin, a frame built from the data, reduced distributions, and their
  densities against ``mms.psd_moments`` and the L2 moments.
- ``example_mms_eis``: the combined H+ skymap in GSE projected onto the GSE
  (x, y) plane, with ``n_phi`` and the logarithmic speed axis.
- The example notebooks that transform with DEFATT executed again with the
  precession: ``quick-overview``, ``example_mms_hpca``,
  ``example_mms_reduced_ion_dist`` and ``example_mms_hpca_distributions``.
- ``mms.dsl2gse`` and ``mms.dsl2gsm``: the precession of the spin axis
  (with references to the MMS coordinate system document, Hapgood 1995 and
  Lieske et al. 1977), and the direction of the Sun of the DSL x axis, from
  the Earth in pyrfu and from the spacecraft in the FGM GSE data (up to
  1e-3 rad at 25 R_E; the median difference from the FGM GSE data would be
  2.0-7.0e-5 of B with the spacecraft direction).
- ``pyrf.cotrans`` and ``mms.dsl2gsm``: the FGM GSM data use the IGRF-12
  dipole, pyrfu IGRF-14; their difference grows from 2e-4 of B in 2016 to
  1.7e-3 in 2023.
- ``mms.hpca_skymap``: the differences from SPEDAS that change numbers (the
  first sample of each half-spin, the He++ energies per charge).
- ``mms.vdf_projection``: the sectors are not interpolated between the bins;
  ``n_phi`` does not add angular resolution.

Development
^^^^^^^^^^^

- ``pyrf.c_4_v_xcorr``: tests of the timing of a round structure (the
  direction from ``|E|`` within 0.003 deg; the parallel field biases it by 8 to
  21 deg).
- ``mms.vdf_projection``: ``coord_sys`` defaults to None (the identity), not
  an array evaluated at import; ``vdf_projection`` and ``c_4_v_xcorr``
  without conditional expressions.

2.6.7 (2026-12-04)
------------------

This release adds tools for the analysis of boundary crossings: minimum
variance analysis on nested segments, an interactive four-spacecraft timing,
a rewritten minimum variance GUI, and the relativistic conversions between
energy and speed. The routines now check the units of their inputs where
their formulas assume them, and label the units of their outputs. It fixes
the pitch angles of ``mms.hpca_pad``, the density of ``mms.scpot2ne`` with
ASPOC on, the energy edges of ``mms.psd_moments`` with alternating energy
tables, and the agyrotropy measures in the axes they did not handle.

New features
^^^^^^^^^^^^

- ``pyrf.mva_nested``: minimum variance analysis on nested segments centred
  on a current sheet, with the statistical errors of the normal and of B_n
  (Sonnerup and Scheible 1998), to check the stationarity of the structure
  (a plateau of the normal and of B_n over the segment widths).
- ``pyrf.c_4_v_gui``: interactive four-spacecraft timing. Click the crossing
  of each spacecraft; the velocity, normal and delays follow from
  ``pyrf.c_4_v``. Refine fits the delays by cross-correlation
  (``pyrf.c_4_v_xcorr``) and adds their errors (Vogt et al. 2011). The
  signals are scalars, a component of the vectors, or their projection on a
  direction common to the four spacecraft; the fields, and the positions,
  must be in one coordinate system.
- ``pyrf.mva_gui``: ``flag`` (keyword-only) for the constraints of
  ``pyrf.mva`` (``"mvar"``, ``"<bn>=0"``, ``"td"``); the results as the
  attributes ``tint``, ``lamb`` and ``lmn``; ``select(tint)`` selects an
  interval from a script.
- ``pyrf.energy_to_speed`` and ``pyrf.speed_to_energy``: relativistic
  conversions between kinetic energy (eV) and speed (m/s) of a species,
  without loss of precision at low energy, for arrays and time series.
- ``pyrf.ts_spectr``: ``coords_attrs`` (keyword-only), the attributes of the
  coordinates, e.g. the units of the energy or frequency axis.

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

- ``mms.hpca_pad``: the particle directions are the angles of the files, as
  in ``mms.hpca_skymap``. The azimuths were turned by 180 deg, so the pitch
  angles were 180 deg minus the right ones whenever B had a component in the
  spin plane (since 2.5.10). Correlation with the pitch-angle distribution
  of ``mms.hpca_skymap``: +0.22 before, +0.98 after (MMS1 H+ burst
  2017-07-06 22:36-22:46).
- ``mms.scpot2ne`` with ASPOC on: the density from the thermal electron
  current, the photoelectron current minus the ASPOC current; it was
  computed from the photoelectron current alone, i.e. 1 + I_ASPOC / I_e
  times too large (also in irfu-matlab). n_SC / n_FPI median 1.117 before,
  1.000 after in the magnetosheath, 1.664 and 1.000 in the magnetosphere
  (MMS1 fast, 2019-02-26); unchanged with ASPOC off. NaN, with a warning,
  where the ASPOC current reaches the photoelectron current.
- ``mms.psd_moments``, ``mms.psd_moments_err`` and ``mms.psd_anisotropy``:
  the energy edges of the channels from the ``delta_energy_minus/plus``
  widths whenever they fit the energies, also with two alternating energy
  tables, else the midpoints between the channels of each time, as
  ``mms.vdf_d3v``. With alternating tables (irfu-matlab takes the midpoints
  of the two tables), n -0.8 % (DIS) and -0.9 % (DES) on MMS1 burst
  2015-10-16 13:06:59; with one table, unchanged (5e-8). A model of
  ``mms.make_model_vdf`` or ``mms.make_model_kappa`` on two tables gave n
  0.880 and T 1.068 times the moments it was made from (MMS1 DES burst
  2015-10-30); now n 1.001 and T 1.000 (within 1.5 % at each time).
- ``mms.reduce`` on a distribution without energy widths: the speed edges at
  the midpoints between the channel energies, as ``mms.psd_moments``, not at
  the geometric means of the speeds. Unchanged with the widths of the FPI
  files.
- ``mms.vdf_partial_density`` with ``component``: the particle flux of a bin
  is the integral of f v^3 dv over the channel, as ``mms.vdf_flux``, and not
  f v d3v with v at the channel energy (irfu-matlab ``PDist.dj``): +0.07 to
  +0.7 % per channel on the FPI grids.
- ``mms.calculate_epsilon``: each bin weighted by its solid angle from the
  ``delta_phi`` and ``delta_theta`` widths, not by sin(theta) times the
  median spacings: epsilon 0.16 % smaller on the FPI grid (irfu-matlab
  weights the bins at their centres), and right on the uneven polar rings
  of FEEPS (0.520 for 0.5 on an isotropic skymap). The energy edges as in
  ``mms.psd_moments``.
- ``pyrf.calc_dng``, ``pyrf.calc_sqrtq`` and ``pyrf.calc_agyro``: forms
  that do not depend on the perpendicular axes of the field-aligned tensor
  (``"pp"`` or ``"qq"`` of ``mms.rotate_tensor``). Unchanged in the axes
  their docstrings assumed (``"pp"``, the default, for ``calc_dng`` and
  ``calc_sqrtq``; ``"qq"`` for ``calc_agyro``); ``calc_agyro`` was 0 in the
  default axes. On a tensor rotated about B by 0-70 deg, D_ng ranged from
  0.157 to 0.380; it is 0.381 at all angles.
- ``pyrf.plasma_calc`` and ``pyrf.iplasma_calc``: ``n_d``, the number of
  electrons in the Debye sphere, is (4 pi / 3) n_e lambda_D^3 as documented,
  2.09 times the former value (2 n_e lambda_D^3, also in irfu-matlab). The
  Spitzer resistivity is unchanged.
- ``pyrf.mva``: the samples with a NaN component are left out. The variance
  matrix was built from the finite values of each pair of components (as
  irfu-matlab ``irf_minvar``), which can give a negative eigenvalue and NaN
  errors. Unchanged without NaN.
- ``pyrf.remove_repeated_points``: the per-time attributes of a skymap
  (``esteptable``, energy widths, ...) follow the kept times. After a
  repeated time, ``mms.vdf_projection``, ``mms.calculate_epsilon``,
  ``pyrf.average_vdf`` and others took the energy table of the neighbouring
  distribution.
- ``mms.remove_edist_background``: a distribution in other units than
  s^3/cm^6 is converted to s^3/cm^6, corrected and converted back; the
  photoelectron model (in s^3/cm^6) was subtracted from the data in their
  own units. FPI phase-space densities unchanged.

Changed behaviour
^^^^^^^^^^^^^^^^^

- ``ValueError`` when the inputs that are combined have different units
  (``UNITS``; a series without it differs from a labelled one): the
  positions, fields or signals of the four spacecraft in ``pyrf.c_4_k`` (and
  ``c_4_grad``, ``c_4_j``, ``mdd``, ``pid_4sc``, ``st_diff``), ``c_4_r``,
  ``pvi_4sc``, ``pid_4sc_err``, ``c_4_v_xcorr``, ``mms.mms4_displacement``
  and ``mms.fk_power_spectrum_4sc``; the two inputs of ``pyrf.ts_append``
  and ``pyrf.dist_append``; the full and background fields of
  ``pyrf.ebsp`` (``full_b_db``); the inputs of ``mms.eis_moments``,
  ``mms.eis_combine_proton_spec`` and ``mms.eis_proton_correction``.
- ``UserWarning`` when an input is labelled with other units than the
  formula assumes (inputs without ``UNITS`` not checked; the units of the
  MMS files give no warning): positions in km (``pyrf.c_4_v``,
  ``c_4_v_xcorr``, ``shock_normal``), B in nT (``wave_detection``,
  ``match_phibe_dir``, ``dec_par_perp``), E in mV/m (``match_phibe_dir``,
  ``c_4_drifts_fluid``, ``c_4_drifts_gc``), the phase of
  ``pyrf.spin_epoch`` in deg, the speeds of ``pyrf.speed_to_energy`` in
  m/s; the spacecraft potential in V (``mms.psd_moments``,
  ``psd_moments_err``, ``psd_anisotropy``, ``reduce``, ``vdf_velocity``,
  ``vdf_flux``, ``vdf_d3v``, ``vdf_partial_density``, ``vdf_rebin``,
  ``vdf_shift``, ``vdf_omni``, ``calculate_epsilon``, ``scpot2ne``,
  ``make_model_vdf``, ``make_model_kappa``), the frame velocity of
  ``mms.vdf_shift`` and ``vdf_omni`` in km/s, the EIS energies in keV
  (``mms.eis_skymap``, ``eis_moments``), and the densities, velocities,
  temperatures, pressures and currents of ``mms.make_model_vdf``,
  ``make_model_kappa``, ``calculate_epsilon``, ``remove_imoms_background``,
  ``scpot2ne``, ``probe_fields`` (and ``fk_power_spectrum_e80``) and
  ``eis_moments``; ``models.magnetopause_normal`` (``r_gsm`` in R_E,
  ``b_z_imf`` in nT, ``p_sw`` in nPa); ``mms.vdf_frame_transformation``
  (``v_gse`` in m/s).
- ``mms.vdf_error``, ``vdf_one_count``, ``vdf_remove_noise``,
  ``vdf_movmean`` and ``vdf_find_low_counts`` warn when the counts are not
  labelled ``"counts"`` (as ``mms.vdf_counts`` gives) or blank (EIS): a
  phase-space density or a count rate passed as counts gave wrong errors.
- ``mms.psd_moments``, ``mms.vdf_convert`` (and the routines that use it:
  ``mms.reduce``, ``vdf_flux``, ``vdf_shift``, ...), ``mms.vdf_projection``,
  ``mms.vdf_omni``, ``mms.get_hpca_dist`` and
  ``mms.remove_idist_background``: ``ValueError`` for a distribution without
  ``UNITS``, which was taken as s^3/cm^6, raised a bare ``KeyError`` or
  skipped the relativistic factor.
- ``mms.hpca_skymap`` requires a differential particle flux; it divided any
  input by the charge.
- ``mms.eis_moments``, ``mms.eis_combine_proton_spec`` and
  ``mms.eis_proton_correction`` require a flux in 1/(cm^2 s sr keV), the
  units of the EIS files; any units containing "cm^2" were accepted, and an
  energy flux or a flux per eV gave wrong moments.
- ``mms.vdf_d3v``: the volume elements in cm^3/s^3 for the HPCA phase-space
  density (``"cm^-6 s^3"``), as for FPI (m^3/s^3 before).
- ``mms.whistler_b2e``: a DataArray input gives a DataArray in
  (mV/m)^2/Hz, also for a single spectrum (a bare array before).
- ``pyrf.calc_ag``, ``calc_agyro``, ``calc_dng`` and ``calc_sqrtq``:
  ``ValueError`` for a pressure tensor labelled with another coordinate
  system than field-aligned.
- ``pyrf.filt``: ``ValueError`` for NaN or infinite values, as
  ``pyrf.lowpass``; one NaN made the whole output NaN, silently, also
  through ``pyrf.spin_epoch`` (``f_cut``), ``match_phibe_dir`` (``f``),
  ``instantaneous_frequency`` (``f_range``) and ``jz`` (``n_av``).
  irfu-matlab ``irf_filt`` fills them with zeros, which rings around each
  gap.
- ``pyrf.average_vdf`` and ``mms.vdf_movmean``: ``ValueError`` pointing to
  ``mms.vdf_einterp`` for a window of distributions on different energies
  (early-mission FPI burst data with alternating tables): channel i of one
  table was averaged with channel i of the other (density +0.9 %, tail +4 to
  +17 % on a Maxwellian). The energies of a window are those of its first
  distribution, without the float32 drift of their mean.
- ``pyrf.wavelet``: ``ValueError`` for a lowest frequency of 0 or less with
  the logarithmic spacing (the output was all NaN).
- ``pyrf.movmean``: ``ValueError`` for the default window on a single
  sample (an empty output before).
- ``mms.db_init``, ``maven.db_init`` and ``solo.db_init``:
  ``PermissionError`` naming the user configuration directory when it
  cannot be written, instead of writing the settings into the configuration
  file of the installed pyrfu package.

Other fixes
^^^^^^^^^^^

- ``mms.get_data``, ``mms.download_data``, ``mms.load_ancillary`` and
  ``mms.download_ancillary`` from the SDC, and ``maven.download_data``:
  ``ValueError`` for a file name from the server that is not a bare file
  name (with ``/`` or ``\``, a drive or ``..``); such a name was joined to
  the data folder and the file written outside it.
- ``mms.get_data`` and ``mms.list_files`` with ``source="aws"``: for EIS,
  the reprocessed files (``v*.*.100`` and above) before the others whatever
  their version, so that ``mms.get_eis_allt`` reads them; AWS holds both for
  some files and the newer-numbered old file was refused. Where AWS has only
  the old file, the error points to ``source="sdc"``.
- ``mms.get_data`` and ``mms.load_ancillary``: ``ValueError`` when the SDC
  returns a web page instead of the file, before the cache stores it; it
  reached the CDF reader, or gave an empty ancillary table.
- ``mms.copy_files`` and ``mms.copy_files_ancillary``: each file copied to a
  temporary name and renamed once complete, so that an interrupted copy
  leaves no truncated file; ``copy_files`` keeps the times of the source.
- ``maven.download_data``: the year and month folders from the date of the
  file name; the KP in-situ files went to ``kp/insitu/v26/``. A file name
  without a date raises ``ValueError``.
- ``mms.vdf_to_e64``: the compression and quality flags of each pair of
  samples combined (as ``pyrf.average_vdf``), so that ``mms.psd_moments``,
  ``mms.reduce`` and ``mms.vdf_d3v`` accept the output.
- ``pyrf.dist_append``: every per-time attribute joined (the azimuthal
  widths of HPCA and FEEPS, the FEEPS coverage, the frame velocity of
  ``mms.vdf_shift``), so that ``mms.psd_moments`` and ``pyrf.time_clip``
  accept the result.
- ``pyrf.psd``: an input of 128 samples or fewer (with the default overlap)
  is one periodogram of the whole input; scipy raised an error about the
  overlap. From 129 to 255 samples, the same result without the scipy
  warning.
- ``pyrf.fk_power_spectrum_ampere`` and ``mms.fk_power_spectrum_4sc``: an
  odd number of samples with an interval ending on the last one raised
  ``KeyError``.
- ``pyrf.wavelet`` (in 2.6.6, not listed there): the numba kernels without
  fast math, so that the coefficients are the same call after call and on
  every platform; two calls of ``pyrf.fk_power_spectrum_ampere`` on Linux
  gave maps differing by up to 16 % in 10 % of the bins. Results change at
  rounding level (8e-16), 5-15 % slower.
- ``mms.calculate_epsilon`` accepts the HPCA phase-space density and the
  fluxes (converted with ``mms.vdf_convert``), and ``mms.vdf_convert`` the
  HPCA spelling ``"cm^-6 s^3"``.
- ``pyrf.mva_gui``: the time axis no longer extends back to 1970; the
  selection shaded; Reset clears the frame, hodograms and results;
  selections of fewer than 4 samples ignored; L and M with their largest
  component positive, so that N no longer flips sign arbitrarily; the axis
  labels take the units of the input.
- ``mms.get_pitch_angle_dist``: ``angles`` as a NumPy integer or a tuple of
  edges, as ``mms.get_gyrophase_dist``.
- ``mms.eis_pad``: an energy range inside one channel selects that channel
  (it raised "No energy channel").
- ``mms.feeps_pad``: an active eye missing from the dataset is left out
  (``KeyError`` before), as in ``mms.feeps_omni``.
- ``models.magnetopause_normal``: a position given as a DataArray (it raised
  inside the minimisation).
- Clear errors instead of unclear ones: ``pyrf.ts_append`` on a skymap
  (``TypeError``, use ``pyrf.dist_append``), ``pyrf.struct_func`` with the
  default scales on fewer than 4 samples, ``mms.psd_rebin`` and
  ``mms.vdf_to_e64`` on a single distribution (``ValueError``), and
  ``pyrf.ebsp`` with an electric field that is not a time series of vectors
  (``TypeError`` or ``ValueError`` instead of ``IndexError``).
- Units of the outputs: the energy and angle axes of ``mms.vdf_omni``,
  ``vdf_spectr``, ``feeps_spin_avg``, ``feeps_avg_4sc``,
  ``feeps_pad_spin_avg``, ``eis_spec_combine_sc``, ``eis_pad_spin_avg`` and
  ``hpca_spin_sum`` keep the units of the input (``vdf_spectr`` set "deg" on
  any angle axis); Hz on the frequency axes of ``pyrf.psd``, ``ebsp``,
  ``wavepolarize_means`` and ``wave_detection``, s on the lag of
  ``pyrf.autocorr``; ``""`` on the eigenvectors and dimensionless outputs
  of ``pyrf.eig_ts``, ``mdd``, ``xyz_frame`` and ``mva_nested``; rad/s and
  1/m in ``dispersion.one_fluid_dispersion``; the separations of
  ``mms.mms4_displacement`` in the units of the positions (always "km"
  before).
- Units of the readers: ``solo.read_tnr`` (V^2/Hz or nT/sqrt(Hz), the
  frequency in kHz) and ``solo.read_lfr_density`` (cm^-3) keep the units of
  the files; ``mms.get_data`` labels the EDI q0 trajectories of GDU2 in deg
  (the files say rad for values in degrees, as GDU1); ``mms.edi_amb_pad``,
  ``vdf_error`` and ``vdf_one_count`` leave out ``UNITS`` instead of setting
  it to None; ``mms.remove_imoms_background`` keeps the units with the
  oldest supported xarray.
- Units spellings compared without TeX braces and surrounding spaces, so
  that the DSP spectra (``"nT^{2}/Hz"``) are recognised.

Performance
^^^^^^^^^^^

- ``mms.get_data`` and the readers from AWS: each file downloaded in ranged
  parts retried on their own, 2.4-3.5 times faster on FPI burst files, and a
  stalled connection costs one part, not the file.
- ``pyrf.match_phibe_v``: the correlation without the (time, n, v) array:
  16384 samples on a 100 x 100 grid in 27 MB instead of 2.6 GB, the same
  values.

Documentation
^^^^^^^^^^^^^

- Example notebooks of ``pyrf.mva_gui`` (with ``pyrf.mva_nested``) and
  ``pyrf.c_4_v_gui`` on the magnetopause crossing of MMS 2015-10-16.
- ``mms.remove_edist_background``: the correction of the photoelectrons
  produced inside DES, the meaning and units of ``n_art`` (cm^-3) and of the
  third output, how the scaling factor changes over the mission, and when it
  can be refined from the spectra.
- ``mms.vdf_one_count``: the one-count level of a pitch-angle distribution,
  with an example.
- ``mms.psd_moments`` and ``mms.vdf_partial_density``: their two quadratures
  and the gap between them (the sum of the partial densities is 0.988 of n
  for DIS and 0.995 for DES on MMS3 burst 2017-07-11).
- ``mms.scpot2ne``: the current balance with ASPOC, ``i_aspoc`` the total
  ion current of the emitters (uA), and references.
- ``mms.hpca_pad``: the check of the particle directions on two intervals.
- ``pyrf.wavepolarize_means``: ``min_psd`` is compared with the trace of the
  spectral matrix, in the units of ``b_wave`` squared per Hz; the default,
  1e-25, is in practice no threshold.
- The links to Analysis Methods for Multi-Spacecraft Data (ISSI SR-001)
  point to the full book; the per-chapter links are dead.

Development
^^^^^^^^^^^

- CI: the PyPI publish action pinned to the commit of its release.
- pre-commit: pylint 4.1.5, as the CI.
- Tests: each invalid input expects one exception and its message.
- One list of the accepted units spellings and one SDC download shared by
  the routines; the energy edges of the distribution routines from one
  helper.

2.6.6 (2026-12-02)
------------------

This release adds four-spacecraft analysis (drifts, time derivatives,
minimum directional derivative), wave packet detection, two frequency-wave
number spectra and the instantaneous frequency. The routines that combine
vectors or tensors now check that their inputs are in one coordinate
system. Three argument and two function names are renamed, with the former
names deprecated, and the invalid option values raise ``ValueError``.

New features
^^^^^^^^^^^^

- ``pyrf.c_4_drifts_gc``: guiding-centre drifts (E x B, gradient,
  curvature) at the barycentre of four spacecraft, for particles of given
  perpendicular and parallel energies of a species.
- ``pyrf.c_4_drifts_fluid``: fluid drifts of a species at the barycentre of
  four spacecraft (E x B, diamagnetic, curvature, agyrotropic,
  polarisation), their sum and the measured perpendicular velocity.
- ``pyrf.c_4_ddt``: time derivative of a scalar or vector field at the
  barycentre of four spacecraft, convective (along a flow) or partial (at a
  fixed point), accounting for the motion of the barycentre.
- ``pyrf.mdd``: minimum directional derivative analysis (Shi et al. 2005):
  the eigenvalues and eigenvectors of the field gradient and the
  dimensionality of the structure.
- ``pyrf.dec_cgl``: decomposition of a pressure tensor into its gyrotropic
  (p_para, p_perp) and agyrotropic parts.
- ``pyrf.eig_ts``: eigenvalues and eigenvectors of a time series of
  symmetric tensors.
- ``pyrf.wave_detection``: detection of whistler and EMIC wave packets in
  magnetic field fluctuations, with presets checked against Svenningsson et
  al. (2024, 10 of their 10 whistler packets) and Toledo-Redondo et al.
  (2024, their EMIC event at 0.16 Hz).
- ``pyrf.fk_power_spectrum_ampere``: frequency-wave number power spectrum
  of a single spacecraft, the wave vector from the current density and the
  magnetic field by Ampere's law (Bellan 2016).
- ``mms.fk_power_spectrum_e80``: frequency-wave number power spectra in two
  directions of the spin plane from the four spin-plane probes.
- ``pyrf.instantaneous_frequency``: instantaneous frequency of a signal from
  the phase of its analytic signal, with an optional band-pass filter and a
  moving mean or median.
- ``pyrf.psd``: ``confidence`` (e.g. 0.95) also returns the confidence
  interval of the spectrum, with the equivalent degrees of freedom of the
  overlapping segments (Welch 1967).
- ``pyrf.vht``: the slope, offset and correlation coefficient of the fit of
  E against -V_HT x B in the attributes of ``e_ht``; with ``no_ez``, the
  fit of Ex and Ey only.
- ``pyrf.time_clip``: ``outside=True`` keeps the times outside the interval.
- ``pyrf.st_diff``: a frame that changes with time, e.g. the eigenvectors
  of ``pyrf.mdd``.
- ``pyrf.dynamic_press``: any species of the species table (e.g.
  ``"alphas"``), not only ions and electrons.
- The options of these new routines, and ``confidence`` and ``outside``,
  are keyword-only.

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

- ``mms.psd_moments``, ``mms.vdf_projection``, ``mms.reduce``,
  ``mms.vdf_velocity``, ``mms.calculate_epsilon`` and the model
  distributions: a distribution without a ``charge`` attribute takes the
  charge of its species, 2 for the alphas and O++ (it was 1). Ions and
  electrons unchanged.

Changed behaviour
^^^^^^^^^^^^^^^^^

- The routines that combine vectors or tensors raise ``ValueError`` naming
  the two inputs when they are in different coordinate systems
  (``COORDINATE_SYSTEM``; DSL, DMPA and DBCS taken as one; inputs without it
  not checked), and label their vector outputs with it: the products and
  projections (``pyrf.cross``, ``dot``, ``ang``, ``poynting_flux``,
  ``dec_par_perp``, ``convert_fac``, ``lmn``, ``eb_nrf``, ``mean``), ``vht``,
  ``walen``, ``jz``, ``edb``, the four-spacecraft routines (``c_4_grad``,
  ``c_4_j``, ``c_4_k``, ``c_4_r``, ``avg_4sc``, ``pid_4sc``, ``c_4_v``,
  ``c_4_v_xcorr``, ``mms.fk_power_spectrum_4sc``, ...) and the wave routines
  (``ebsp``, ``wavepolarize_means``, ``match_phibe_dir``,
  ``mms.lh_wave_analysis``).
- ``mms.dsl2gse``, ``mms.dsl2gsm`` and ``mms.rotate_tensor`` refuse an input
  labelled with another coordinate system than the transform expects; data
  already in GSE were rotated again. ``pyrf.pres_anis`` refuses a pressure
  tensor labelled with another coordinate system than field-aligned.
- ``pyrf.edb``, and ``pyrf.vht`` with ``no_ez``, refuse inputs labelled with
  another coordinate system than DSL, DMPA or DBCS: they use the spin-plane
  components.
- ``ValueError`` instead of ``NotImplementedError`` for an invalid option
  value, with the valid values in the message: ``plot.plot_spectr`` and
  ``plot.plot_projection`` (``colorbar``), ``plot.pl_tx`` (``colors``),
  ``models.magnetopause_normal`` (``model``), ``models.igrf`` (``flag``),
  ``mms.rotate_tensor`` (``rot_flag``, ``perp``), ``mms.db_init``
  (``default``), ``pyrf.magnetosphere`` (``model``), ``pyrf.estimate``
  (``what_to_estimate``) and ``pyrf.average_vdf`` (``method``). Unsupported
  cases (e.g. more than three dimensions) still raise
  ``NotImplementedError``.
- ``mms.get_dist``: ``ValueError`` instead of ``AttributeError`` for a
  variable that is not an FPI DIS or DES distribution.
- SDC access: ``ValueError`` instead of ``EnvironmentError`` for invalid SDC
  rights in the MMS configuration; incomplete SITL credentials still raise
  ``OSError``.
- ``data_path`` and ``source`` default to ``None`` in all the data access
  routines (``mms``, ``maven``, ``solo``); ``""`` and ``"default"`` are
  still accepted, with the same meaning.

Other fixes
^^^^^^^^^^^

- ``pyrf.mean``: the output labelled ``COORDINATE_SYSTEM="fac"`` (it is in
  field-aligned coordinates), not with the coordinate system of the input.
- ``pyrf.cross``, ``poynting_flux``, ``dec_par_perp``, ``vht``, ``walen``,
  ``jz``, ``c_4_grad``, ``c_4_j``, ``pid_4sc`` and ``avg_4sc``: the vector and
  tensor outputs keep the coordinate system of the inputs, which they
  dropped.

Deprecations
^^^^^^^^^^^^

- ``specie`` of ``mms.eis_moments``, ``pyrf.dynamic_press`` and
  ``pyrf.anisotropy_thresholds``: use ``species``.
- ``mms.eis_pad_spinavg`` and ``mms.feeps_pad_spinavg``: use
  ``mms.eis_pad_spin_avg`` and ``mms.feeps_pad_spin_avg``.
- ``vg``, ``vg_edges`` and ``phig`` of ``mms.reduce``: use
  ``velocity_grid``, ``velocity_grid_edges`` and ``phi_grid``.

The former names keep working with a ``FutureWarning`` until pyrfu 3.0.0.

Documentation
^^^^^^^^^^^^^

- ``pyrf.ebsp``: the SVD polarisation (Santolík et al. 2003) and the sign of
  the ellipticity.
- ``pyrf.ebsp`` (``fac``) and ``mms.reduce`` (``base``): their defaults
  differ from irfu-matlab, and so do the results.
- ``pyrf.edb``: example on the spin-plane (despun) coordinates.

Development
^^^^^^^^^^^

- One table of the masses and charges of the particle species, and one check
  of the coordinate systems of the inputs, shared by the routines.
- The deprecated-argument decorators can be stacked in any order.

2.6.5 (2026-11-30)
------------------

This release completes the counting-statistics errors of the moments: the
options of ``mms.psd_moments`` in ``mms.psd_moments_err``, a Monte Carlo
method, their limits quantified on real data, and the temperature anisotropy
with its error. It also fixes Low and Medium findings left from the reviews
of September to November.

New features
^^^^^^^^^^^^

- ``mms.psd_moments_err``: the options of ``mms.psd_moments``
  (``energy_range``, ``en_channels``, ``no_sc_pot``, ``partial_moments``,
  ``inner_electron``, ``angle_integration``, ``pitch_angle_range``,
  ``b_xyz``, ``pitch_angle_weight``), with the same meaning: the errors are
  those of the moments ``mms.psd_moments`` computes with them.
- ``mms.psd_moments_err``: ``method="monte_carlo"`` (``n_mc``,
  ``random_state``), the spread of the moments of Poisson draws of the counts
  of each bin, without linearisation; the draws do not depend on the number
  of threads.
- ``mms.psd_anisotropy``: the temperature anisotropy T_perp / T_par of a
  skymap about the magnetic field and its counting-statistics error, with the
  energy-channel options of ``mms.psd_moments``.

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

- ``plot.plot_pad_polar`` with ``tint``: the speed cells from the energy
  widths of the distribution, not from the midpoints between the channels.
- ``mms.scpot2ne``: the electron temperature resampled to the times of the
  density; a temperature on other times raised an error, or was paired with
  the density by index when the lengths agreed.
- ``pyrf.resample`` of a series of one sample: its value at every reference
  time (with ``extrapolate=False``, at the reference time whose window holds
  it), without the division-by-zero warning; it gave the value at one
  reference time and NaN elsewhere.

Changed behaviour
^^^^^^^^^^^^^^^^^

- ``pyrf.e_vxb``: ``ValueError`` when the two inputs are in different
  coordinate systems (``COORDINATE_SYSTEM``; DSL, DMPA and DBCS taken as
  one), and the output labelled with their coordinate system.
- ``pyrf.convert_fac``: the output labelled ``COORDINATE_SYSTEM="fac"``, so
  that ``pyrf.cotrans`` refuses it instead of rotating it as the frame of the
  input.
- ``mms.psd_moments``, ``mms.psd_moments_err``, ``mms.reduce`` and the energy
  edges of the other distribution routines: ``ValueError`` pointing to
  ``pyrf.time_clip`` for a distribution cut with ``Dataset.isel``, whose
  per-time attributes keep the length of all the times.
- ``pyrf.ts_append``: a per-time attribute that the second input does not
  have with its own times is left out, as in ``pyrf.dist_append``.
- ``mms.db_init`` and ``mms.clear_cache`` write the home directory as ``~``
  in the paths of their messages.

Performance
^^^^^^^^^^^

- ``mms.vdf_projection``: the azimuthal means of the plane as two matrix
  products, 4.6 times faster with angular widths (e.g. EIS, FEEPS) and twice
  as fast on FPI, with the same results.

Documentation
^^^^^^^^^^^^^

- ``mms.psd_moments_err``: the scope of the errors (counting statistics
  only) and their limits with few counts, quantified on FPI burst data: in a
  steady tenuous plasma sheet, consecutive distributions scatter 1.0 to 1.65
  times the errors, which are lower bounds.
- ``mms.psd_moments``: in the tenuous plasma sheet, the FPI-DIS channels
  below ``partidxi`` hold mostly background counts, two thirds of the density
  of all the channels on 2017-07-11 (MMS3).
- ``mms.remove_idist_background``: with sparse counts, the values set to 0
  after the subtraction leave the background in place on average; remove it
  from the moments instead (``mms.remove_imoms_background``).
- ``mms.psd_rebin``: the last azimuth of a merged sample can exceed 360 deg.
- ``pyrf.wavepolarize_means``: NaN ellipticity and helicity for a noise-free
  wave without component along the background field.
- New example notebook: moments with their counting errors (magnetosheath and
  tenuous plasma sheet, analytic and Monte Carlo errors, anisotropy).
- The saved outputs of the example notebooks no longer show the home
  directory.

Development
^^^^^^^^^^^

- The ``__all__`` lists of the sub-packages in alphabetical order, checked by
  a test.
- CI: no LaTeX installation in the coverage job (no test renders with it).

2.6.4 (2026-11-26)
------------------

This release completes the reduced distributions: the projection onto a line
on a uniform grid and onto a plane on a polar grid, a frame of two
directions for the reductions and rotations of the distributions, and
options of the plots of the reduced and angle-angle distributions.

New features
^^^^^^^^^^^^

- ``mms.reduce`` and ``pyrf.int_sph_dist``: the 1d projection on a cartesian
  grid (100 speeds from -v_max to v_max by default) and the 2d projection on
  a polar grid, (time, phi, v) with the velocities of the centres of the
  bins, each bin divided by its area so that the density is the sum of f
  times the areas; only the 3d polar projection raises
  ``NotImplementedError``.
- ``pyrf.xyz_frame``: the frame of two directions, x along the first and y
  along the part of the second perpendicular to it (e.g. B and E x B), as a
  time series of the unit vectors as columns, which ``mms.reduce`` takes;
  ``mms.vdf_velocity``, ``mms.vdf_rebin``, ``mms.vdf_shift`` and
  ``mms.vdf_projection``, which take the unit vectors as rows otherwise,
  recognise it.
- ``plot.plot_reduced_2d``: polar grids, the contour levels
  (``contour=``), labelled arrows of directions in the plane (``vectors=``)
  and the units of the velocities (``v_units=``).
- ``plot.plot_ang_ang``: directions marked (``vectors=``) at the look
  directions of the particles moving along and against them.
- ``pyrf.spin_epoch``: the part of a signal synchronous with the spin, the
  moving median over spins at each half degree of spin phase (e.g. the
  disturbance of the electric field by the shadow of the axial booms), with
  the spin phase on its own times.

Changed behaviour
^^^^^^^^^^^^^^^^^

- ``plot.plot_reduced_2d`` labels the velocity axes.

Documentation
^^^^^^^^^^^^^

- ``mms.get_feeps_alleyes``: IDL SPEDAS and pyspedas set the FEEPS samples
  of quality indicator 3 and 4 to NaN in the omni-directional spectra only,
  pyrfu in all the products.

2.6.3 (2026-11-24)
------------------

This release adds routines for the distributions: spectrograms against the
energy, the pitch angle or the azimuth, the interpolation of the alternating
energy tables at every time, a moving time average, the removal of the bins
of few counts, and the split of the burst distributions by the time at which
each bin was measured, with their moments.

New features
^^^^^^^^^^^^

- ``mms.vdf_spectr``: spectrogram of a distribution, against the pitch angle
  or the energy (pitch-angle distribution) or the azimuth or the energy
  (skymap, ``vdf_omni``), averaged over the other dimensions or the bins of
  ``indices``; a Dataset when the coordinate changes with time, which
  ``plot.plot_spectr`` takes.
- ``mms.vdf_einterp``: a skymap with alternating energy tables interpolated
  onto the union of its tables (64 energies for FPI) at every time, with the
  widths of the new channels; ``vdf_to_e64`` keeps the measured values at
  half the time resolution.
- ``mms.vdf_movmean``: moving average of a distribution on its own times,
  with the attributes of each window as ``pyrf.average_vdf`` and the
  one-count removal with ``counts=``.
- ``mms.vdf_remove_noise``: sets to 0 the bins whose neighbourhood in time,
  energy and angles (the azimuths wrapping around) has fewer counts than a
  threshold.
- ``mms.vdf_hires``: each burst distribution split into 2 or 4 parts of its
  accumulation from the time of each bin (``pdtoff{e,i}_fpi_brst_l2``), the
  bins not measured in a part NaN; ``mms.hires_moments``: the moments of the
  parts, each multiplied by the number of parts.

Documentation
^^^^^^^^^^^^^

- ``mms.vdf_remove_noise``: in tenuous plasma the particles are in bins of
  few counts and are removed with the noise (FPI burst ions, 3 x 3 x 3 x 3
  bins, 5 counts: the density 1.3 % lower in the magnetosheath, 85 % lower
  in the plasma sheet).
- ``mms.vdf_hires`` and ``mms.hires_moments``: each quarter of an FPI burst
  accumulation holds a quarter of the solid angle spread over all the
  directions, except the highest DES channel; the densities of the quarters
  of DES burst distributions are 0.97 to 1.05 times that of the whole.

Development
^^^^^^^^^^^

- ``pyrf.average_vdf`` and ``mms.vdf_movmean`` share the averaging over the
  windows (``pyrf.average_vdf`` unchanged).

2.6.2 (2026-11-23)
------------------

This release reads the data of the four spacecraft in one ``mms.get_data``
call, gives the distribution routines one convention for the bins without
data (NaN, not 0), and adds small scientific routines of irfu-matlab: the
Walén test, the volumetric tensor of the tetrahedron, the LMN frame of B and
a normal, one-spacecraft current densities, the angle between vectors, the
pitch-angle average, the one-count removal of time averages, the pchip
interpolation and the median and max averages of ``pyrf.resample``, and the
pitch-angle distribution of the EDI ambient electrons.

Changed behaviour
^^^^^^^^^^^^^^^^^

- One convention for the bins of the distributions: 0 was measured and has
  no particles, NaN has no data. Integrals leave the NaN bins out, means
  leave them out with the weights of the bins with data, sums leave them
  out, and a time, channel, window or pitch-angle bin without data gives
  NaN, not 0 (documented in "Missing data in the distributions" of the MMS
  API page). Hence:

  - ``mms.vdf_omni`` ``"mean"`` is the solid-angle weighted mean of the bins
    with data; it divided by the mean solid angle of all the bins, as
    irfu-matlab ``PDist.omni``, which biased the channels with NaN bins
    (0.3 to 1.2 % low per channel on an EIS ExTOF skymap with 2 % NaN bins;
    unchanged without NaN bins, as FPI);
  - NaN instead of 0 without data: ``mms.vdf_omni`` ``"sum"`` of a channel,
    ``mms.get_pitch_angle_dist(meanorsum="sum")`` of a bin,
    ``pyrf.average_vdf(method="sum")`` of a bin in a window, the moments and
    errors of ``mms.psd_moments`` and ``mms.psd_moments_err`` at a time,
    ``mms.vdf_rebin`` and ``mms.vdf_shift`` (and their ``lost`` fraction) at
    a time, ``mms.reduce`` and ``pyrf.int_sph_dist``, and
    ``mms.calculate_epsilon`` at a time.

- ``mms.get_data``: the EDI ambient and quality zero Datasets also have the
  energies of the GDUs (``energy_gdu1``, ``energy_gdu2``, eV), on their own
  time dimension (``time_timetag``) in the ambient files; the other
  variables keep their dimensions.

New features
^^^^^^^^^^^^

- ``mms.get_data`` for several spacecraft: ``mms_id`` may be a list, tuple
  or range of indices (e.g. ``[1, 2, 3, 4]``), and the result is the list of
  their time series, each on its own times, for ``pyrf.c_4_j``,
  ``pyrf.avg_4sc`` and the other four-spacecraft routines.
- ``mms.edi_amb_pad``: the pitch-angle distribution of the burst amb-pm2
  fluxes of EDI (8 bins of 11.25 deg at 0 to 45 and 135 to 180 deg, or their
  errors), as irfu-matlab ``Flux-amb-pm2``, at the energy of the files (500
  eV in 2017 and 2019, 250 eV in 2022, where irfu-matlab uses 500 eV).
- ``pyrf.walen``: the Walén test (slope, offset and correlation of
  V - V_HT against the Alfvén velocity, with the pressure anisotropy
  correction from the pressure tensor in field-aligned coordinates), as
  irfu-matlab ``irf_walen``, with exact constants (its 22 km/s for 1 nT and
  1 cm^-3 is 0.86 % above 21.81), without its density threshold and
  smoothing, and with all the samples (``irf_walen`` drops the last one).
- ``pyrf.ang``: the angle between two vectors or time series of vectors
  (irfu-matlab ``irf_ang``), precise for small angles and angles close to
  180 deg.
- ``pyrf.c_4_r``: the volumetric tensor of the tetrahedron and its size,
  elongation and planarity (irfu-matlab ``c_4_r``).
- ``pyrf.lmn``: a vector in the LMN frame of B and a normal, with L along B
  ("L") or N along the normal ("N"), as irfu-matlab ``irf_lmn``; with
  "N", L is along the mean B, as its help says (``irf_lmn`` gives L and M
  the opposite sign).
- ``pyrf.jz``: current densities from the time derivative of B measured by
  one spacecraft (irfu-matlab ``irf_jz``), with no change of B along the
  velocity ("B") or for plane current sheets at an angle to it ("A"), in
  A/m^2.
- ``pyrf.pitch_angle_average``: the solid-angle weighted average of a
  pitch-angle distribution over a range of pitch angles (irfu-matlab
  ``irf.pitch_angle_average``), for the Datasets of
  ``mms.get_pitch_angle_dist`` and ``mms.edi_amb_pad`` and the DataArrays of
  ``mms.eis_pad``, ``mms.feeps_pad`` and ``mms.hpca_pad``.
- ``pyrf.average_vdf(counts=)``: the bins with fewer than 2 counts in the
  window are set to 0, as irfu-matlab ``PDist.movmean(...,
  'RemoveOneCounts')``.
- ``pyrf.resample``: ``method="pchip"`` (the shape-preserving piecewise
  cubic Hermite interpolation, MATLAB ``interp1`` "pchip" and "cubic"), and
  ``average="median"`` or ``"max"`` (the irf_resamp flags; a NaN in a window
  gives NaN, where MATLAB ``max`` skips it).

Documentation
^^^^^^^^^^^^^

- The MMS API page: "Missing data in the distributions", the convention of
  the bins of 0 and NaN.
- ``pyrf.jz``: its planar and steady structure; at the reconnection site of
  2015-10-16 13:07 it does not reproduce the current of ``pyrf.c_4_j``.

Development
^^^^^^^^^^^

- flake8 ignores E704, for the ``typing.overload`` stubs that black writes
  on one line.

2.6.1 (2026-11-19)
------------------

This release adds the MMS variables of the CMAD that pyrfu could not load:
240 new ``mms.get_data`` keys for FPI, EDP, EDI (with its ambient and
quality zero datasets), MEC (with the variables of the three field models),
HPCA, FGM, FSM, DSP and ASPOC, the quality flags of the FPI distributions,
and the pitch angles and quality of EIS. ``mms.get_data`` skips the files
without the variable, such as the EDI burst files of the intervals without
EFIELD mode.

Changed behaviour
^^^^^^^^^^^^^^^^^

- ``mms.get_data`` skips, with a warning, the files that do not have the
  variable, and raises ``KeyError`` only if none has it: most EDI burst
  efield files are "null files" with only the times (EDI not in EFIELD
  mode), on which it raised ``KeyError``.
- ``mms.get_data`` reads the variables of the FPI distribution files that
  are not skymaps (e.g. ``avgf1counts``) as time series; they went to
  ``mms.get_dist``, which failed.
- ``mms.get_eis_allt`` also returns the pitch angles of the telescopes
  (``pitch_angle_t0`` to ``pitch_angle_t5``, deg, of the particles, opposite
  to the look directions) and the quality word (``quality``) of the files.
  The EIS routines use the telescopes by name and give the same results.
- ``mms.tokenize`` no longer accepts the parameters ``energyi``,
  ``energye``, ``es12``, ``es34`` and ``adcoff``, which had no keys (names of
  team files that could not be checked): "invalid parameter" instead of "not
  supported", both ``ValueError``.

New features
^^^^^^^^^^^^

- ``mms.get_data`` keys, checked on files of the public archive:

  - FPI: the directional and field-aligned energy spectra
    (``def{px,mx,py,my,pz,mz}{e,i}``, ``def{par,anti,perp}e``), the
    spacecraft potential, B direction and DBCS to GSE matrix of the partial
    moments (``scpmean{e,i}``, ``bhat{e,i}_dbcs``, ``xform{e,i}_gse``), the
    average one-count level of each energy (``avgf1counts{e,i}``, files of
    version 3.4 and later) and the modelled DES photoelectron distribution
    (``pdphotoe``, a skymap of the ``distaux`` files), the time offsets of
    the bins (``pdtoff{e,i}``, burst files of version 3.4 and later);
  - EDP: the HF E12 spectral density (``hfesp_edp_srvy_l2``) and the DCE
    residual (``eres_dsl_edp_{fast,slow}_l2``); EDI: the burst E field and
    drift velocity (``e_*_edi_brst_l2``, ``vdrift_*_edi_brst_l2``), their
    lower and upper errors (``errem``, ``errep``, ``errvdriftm``,
    ``errvdriftp``) and the TRI weight and reduced chi-squared, and the
    ambient and quality zero datasets (``flux-amb*_edi_*``,
    ``counts-q0_edi_*``): a Dataset of all the fluxes or counts of the file,
    their errors and the electron trajectories, with a time dimension per
    time base of the file;
  - MEC: positions and velocities in GEO, ECI (a new coordinate system of
    ``mms.tokenize``) and GSE2000, the velocity in SM, dipole tilt, GMST,
    geodetic coordinates, Sun and Moon positions, attitude vectors and
    phases, and the variables of the field models (model B, footpoints, B
    at the footpoints and the minimum of B, loss cones, field line type) of
    the T89 (Kp), T89 quiet and TS04 files, with the model at the end of the
    parameter (e.g. ``bmodts04d_gsm_mec_srvy_l2``);
  - HPCA: spin number, MCP and TOF voltages, the sweep-averaged B of the ion
    files (``bsweep_{dmpa,gsm}_hpca_*``; in DMPA as ``b_dmpa_hpca``) and the
    TOF counts; FGM: range flag, sample rate, sensor and electronics
    temperatures; FSM: the position; DSP: the solitary wave counts of E12
    and E34; ASPOC: the current and beam energy of each unit and the status.

- ``mms.get_dist`` keeps the quality flags of the FPI distributions
  (attribute ``errorflags``, 32 bits: manually flagged interval,
  overcounting or saturation likely, compression pipeline error), clipped
  and joined with the times; ``pyrf.average_vdf`` combines them (bitwise
  or), ``pyrf.resample`` leaves them out.
- ``mms.get_dist`` reads the burst files without the stepping table parity
  (the DES ``distaux`` files): the parity is that of the energies.

Documentation
^^^^^^^^^^^^^

- ``mms.get_data``: the keys of the levels l2pre, l2a, ql and sitl read
  files of the MMS team (SDC login), not in the public archive; the field
  models of the MEC keys; the E12 and E34 solitary wave counts; the HPCA
  flux and phase-space density read by ``mms.get_hpca_dist`` and
  ``mms.hpca_skymap``.
- ``mms.feeps_spin_avg``: why the spins come from the spin sector numbers,
  not from the spin numbers of the files (one sample late in burst mode).

Development
^^^^^^^^^^^

- ``mms.get_dist`` and ``mms.feeps_skymap`` split into helpers, with the
  same outputs (complexity 22 and 17 down to 6).
- The random key draws of the tests leave out the deprecated keys.

Known issues
^^^^^^^^^^^^

- The Kp of the MEC files is 2 on the days checked, also during the storm
  of 2017-09-08 (Kp about 8): the variables of the T89 model with Kp
  (``*t89d*``) are then those of the quiet T89 model (``*t89q*``).
- The DES ``avgf1counts`` is 4/3 of the mean one-count level of the bins
  from the L2 distribution and its error (DIS within 2 %).
- The FSM quality flag (``fsm_flag``) has no key: its ``DEPEND_0`` is not
  the time base of its values in the files.
- The EDI q0 trajectories of GDU2 are in degrees, although their UNITS say
  rad.

2.6.0 (2026-11-18)
------------------

This release deprecates the items to be removed in pyrfu 3.0.0, with a
``FutureWarning`` of one form until then, and makes ``geopack`` an optional
dependency. It adds options that keep the previous behaviour by default
(extrapolation in ``pyrf.resample``, a seed for the Monte-Carlo integrations,
time decoding in ``pyrf.read_cdf``), and the counting statistics of FEEPS: the
counts and the intensity errors of the L2 files, combined exactly through the
omni-directional spectra, spin averages, pitch-angle distributions, skymaps
and four-spacecraft averages, and the one-count level of spectra. It reads
the compression indicator of the FPI distributions and documents the floor of
the counts of the lossy fast survey distributions.

Deprecations
^^^^^^^^^^^^

- ``pyrf.waverage(f_sampl=)`` and ``pyrf.wave_fft(f_sampling=)``: renamed
  ``f_s``, as the other routines (``resample``, ``lowpass``, ...); the old
  names still work, with a ``FutureWarning``.
- ``plot.plot_magnetosphere``: plot the magnetopause and the bow shock of
  ``pyrf.magnetosphere`` with matplotlib instead.
- The keys of the HPCA velocities in GSM, ``v{s}_gsm_hpca_{srvy,brst}_l2``
  (``mms.get_data``, ``mms.tokenize``): those of the files lack the rotation
  by the tilt of the spin axis (2 to 4 degrees); rotate the DBCS velocities
  (``v{s}_dbcs_hpca_*``) with ``mms.dsl2gsm`` and the definitive attitude
  instead.
- ``mms.eis_moments(n_bg=, p_bg=)``: the EIS files have no background
  product; subtract a background from the returned density and pressure
  instead (the temperature from the differences).
- The deprecation warnings of ``mms.vdf_reduce``,
  ``mms.vdf_frame_transformation``, ``mms.load_brst_segments(data_path=,
  download=)``, ``mms.feeps_pad_spinavg(bin_size=)``, ``pyrf.lowpass(fhz=)``
  and the keys with extra spaces of ``dispersion.disp_surf_calc`` have one
  form: the version that deprecated the item (2.5.0, 2.5.1 or 2.5.7), pyrfu
  3.0.0 for its removal (some said "a future version") and the alternative.

Requirements
^^^^^^^^^^^^

- ``geopack`` is no longer a dependency but an optional one,
  ``pyrfu[geopack]``: only the magnetic field lines of
  ``plot.plot_magnetosphere`` need it (``ImportError`` naming the extra
  otherwise).

Changed behaviour
^^^^^^^^^^^^^^^^^

- The FEEPS counts (``counts{s}_{rate}_{level}`` of
  ``mms.get_feeps_alleyes``) are summed: over the eyes and the samples of a
  spin by ``mms.feeps_omni``, ``mms.feeps_spin_avg`` and
  ``mms.get_feeps_omni``, over the energy channels and the eyes of a
  pitch-angle bin by ``mms.feeps_pad`` (their zeros kept), over the samples
  of a skymap bin by ``mms.feeps_skymap``, and over the spacecraft by
  ``mms.feeps_avg_4sc``. They were averaged as intensities, as IDL SPEDAS and
  pySPEDAS do. The intensities and count rates are averaged as before, with
  the same results.

New features
^^^^^^^^^^^^

- FEEPS L2 counts and intensity errors: ``mms.get_feeps_alleyes`` (and
  ``mms.get_feeps_omni``) read ``counts{s}_{rate}_l2`` (``ValueError``: the
  L2 files have no counts) as :math:`N = (100 / p)^2` from the
  ``percent_error`` :math:`p = 100 / \sqrt{N}` of the files (exact integers),
  0 where the count rate is 0 and NaN without data, and the new
  ``fluxerr{s}_{rate}_l2``, the intensity times :math:`p / 100`. Neither IDL
  SPEDAS nor pySPEDAS reads ``percent_error``.
- Keyword-only ``method`` ("mean", "sum" or "quadrature") of
  ``mms.feeps_omni``, ``mms.feeps_spin_avg``, ``mms.feeps_pad``,
  ``mms.feeps_pad_spinavg``, ``mms.feeps_skymap`` and ``mms.feeps_avg_4sc``:
  the eyes, samples or spacecraft are averaged, summed, or combined as the
  error of the mean (the square root of the sum of the squares over their
  number). The default follows the units: the counts are summed, the
  intensity errors (``fluxerr``) combined in quadrature, the other units
  averaged. The correction factor of the spacecraft (0.84 for the MMS1 ions)
  multiplies every method, as IDL SPEDAS. The errors are propagated exactly:
  the intensity over the square root of the summed counts underestimates
  them where the eyes have different intensities per count (by 7 % or more
  in 5 % of the omni samples of MMS3 electrons, 2017-07-11).
- ``mms.vdf_counts``, ``mms.vdf_one_count`` and ``mms.vdf_error`` accept
  spectra (``xarray.DataArray``) as well as distributions: e.g. the one-count
  level of an omni-directional FEEPS spectrum is
  ``mms.vdf_one_count(flux_omni, counts_omni)``, and that of each bin of a
  FEEPS skymap ``mms.vdf_one_count(skymap, counts_skymap)``.
- ``mms.get_dist`` (and ``mms.get_data`` for the FPI distributions) reads
  the compression indicator of each distribution, ``compressionloss`` (0
  lossless, 1 lossy; that of the file for all its distributions in fast
  survey), as a per-time attribute, clipped, joined (``pyrf.dist_append``,
  the files of ``mms.get_data``), appended and
  resampled with the times (``pyrf.resample`` interpolates it, to a fraction
  between 0 and 1); ``pyrf.average_vdf`` marks an average lossy if one of its
  distributions is.
- ``mms.vdf_one_count(..., n=1)``: the level of ``n`` counts per bin, e.g.
  ``n=2`` for the floor of the FPI fast survey distributions.
- ``pyrf.resample(..., extrapolate=True)``: with ``extrapolate=False``, the
  times outside the time range of the input are NaN instead of extrapolated.
- ``pyrf.int_sph_dist(..., seed=None)`` and ``mms.reduce(..., seed=None)``:
  with a seed, the Monte-Carlo particles are reproducible (bit for bit with
  the same number of numba threads); ``mms.reduce`` derives a seed per time.
- ``pyrf.read_cdf(path, *, decode_epochs=False, squeeze=True)``:
  ``decode_epochs=True`` decodes the CDF times (TT2000, EPOCH, EPOCH16) to
  datetime64[ns], and ``squeeze=False`` keeps the shapes as stored.

Documentation
^^^^^^^^^^^^^

- ``mms.psd_moments``: the fourth output, ``p2_psd``, is the momentum
  flux tensor, the pressure tensor plus m n V V (it was described as the
  pressure tensor), and the units of the outputs.
- A new example notebook, the electron energy spectrum with its errors and
  one-count levels: FPI (burst) and FEEPS (survey) averaged over 9 s (MMS3,
  2017-07-11, spectrum 2 of Fig. 3 of Oka et al., 2022), with the counting
  errors and the one-count levels per bin and in the average.
- The MMS example notebooks (but the data access one) set the default data
  resource with ``mms.db_init(default="aws")`` after the imports, instead of
  ``source="aws"`` in each call (``source="sdc"`` kept for the ancillary
  files), without ``verbose=False``; all the example notebooks re-executed.
- ``mms.get_dist``: the FPI fast survey distributions are always lossy, and
  their counts do not go below a floor of about 2 per bin (Barrie et al.,
  2017; da Silva et al., 2020): on 2017-07-11 (MMS3 electrons, plasma sheet)
  the fast survey spectrum is up to 2.8 times the burst one above 20 keV,
  where the true counts are below 2 per bin and 4.5 s. The counts, errors and
  one-count levels of the low-count bins are those of the burst
  distributions (also noted in ``mms.vdf_counts``, ``mms.vdf_one_count``,
  ``mms.vdf_error`` and ``mms.psd_moments_err``).
- ``mms.feeps_flat_field_corrections``: the gains multiply every unit, the
  counts and the intensity errors included, as IDL SPEDAS (unchanged): the
  intensity per count and the relative errors are unchanged.
- ``mms.feeps_corrections``: the corrections apply to the counts and the
  intensity errors as to the intensities (tested).
- ``mms.get_feeps_omni``: how the units are combined.
- ``mms.feeps_avg_4sc``: the counts and errors are resampled as the
  intensities (interpolated on the times of another spacecraft).

Development
^^^^^^^^^^^

- ``pyrfu._core.deprecation``: ``deprecated``, ``deprecated_kwarg``,
  ``deprecated_alias`` and ``warn_deprecated`` give all the deprecations of
  pyrfu the same form (a ``FutureWarning`` naming the version that
  deprecates the item, the version that removes it and the alternative,
  pointing at the caller), and the deprecation policy is in the contributing
  guide.
- The NaN-aware mean, sum and quadrature of the EPD routines are one helper,
  ``_nan_reduce`` (``mms/_internal/epd.py``).
- The tests no longer read the user's MMS configuration: each test has its
  own configuration file, with the default settings (resource "local"), so
  that no test reaches the network when the user's default resource is
  "aws" or "sdc".

2.5.16 (2026-11-16)
-------------------

This release fixes the reading of MMS data: the spectra whose energy table
changes with time keep the table of each time, the fill values of the files
are NaN, and the HPCA velocities parallel and perpendicular to the magnetic
field, its quality flags and its magnetic field (in DMPA) can be read. It
fixes calls that failed or gave wrong results with valid inputs, and
documents that the HPCA velocities in GSM of the files lack the rotation by
the tilt of the spin axis.

Changed behaviour
^^^^^^^^^^^^^^^^^

- ``mms.get_ts`` and the readers built on it (``mms.get_data``,
  ``mms.db_get_ts``, ``mms.get_eis_allt``, ``mms.get_feeps_alleyes``) set the
  fill values (``FILLVAL``) of floating-point data to NaN, as irfu-matlab and
  pySPEDAS: e.g. the HPCA moments of the species without data and the MEC
  field-line footpoints were -1e31. Integer data (flags, counts) keep their
  fill values.
- A 2-D variable whose energy table changes within the time interval (the FPI
  burst omni spectra of the early mission, ``defi``/``defe_fpi_brst_l2``,
  alternate two tables up to 12 % apart) is a Dataset as
  ``pyrf.ts_spectr``, with the table of each time: every time was labelled
  with the table of the first one (47 to 52 % of the times of 2015-10-16 had
  the energies of the other table). With one table (fast mode, later burst
  data) the result is unchanged. ``pyrf.ts_append`` keeps the table of each
  time of such spectra, and ``plot.plot_spectr`` draws each time with the
  channels of its own table (the times shared their corners, i.e. the tables
  were drawn at their mean).
- The HPCA magnetic field key is ``b_dmpa_hpca_{srvy,brst}_l2``: the
  variable ``B_GSE_spin_avg`` of the files is in DMPA (its description, the
  CMAD, and FGM DMPA within 0.12 nT, GSE 1.15 nT). ``b_gse_hpca_*``, which
  never returned data (``KeyError``), is no longer a key.
- ``pyrf.calc_dt`` and ``pyrf.calc_fs`` raise ``TypeError`` for times that
  are not datetime64 (times in seconds were read as nanoseconds: 0 and inf).
- ``models.magnetopause_normal`` raises ``ValueError`` for a pressure p_sw
  <= 0 (``ZeroDivisionError``) and, for the bow shock, an Alfven Mach number
  <= 1 (division by zero, or a negative standoff distance below 1).
- ``pyrf.int_sph_dist`` raises ``ValueError`` for a single azimuth or polar
  bin without its width (``d_phi``, ``d_theta``), and ``mms.reduce`` for a
  distribution with a single bin without the ``delta_phi_*`` and
  ``delta_theta_*`` attributes: the widths were NaN, and the result NaN and
  zeros.

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

- ``pyrf.ts_skymap`` takes its default energy tables (``energy0``,
  ``energy1``) from the first time of each step of ``esteptable``: they were
  swapped when the step table starts with 1 (calls without the tables;
  ``mms.get_dist`` gives them).
- ``plot.add_position`` sorts the positions by time: unsorted positions gave
  wrong tick labels.

Other fixes
^^^^^^^^^^^

- ``mms.get_ts`` reads the HPCA vectors with their magnitude (``vperp``,
  ``vparallel``, ``B_GSE``/``B_GSM_spin_avg``, representation
  "x,y,z,total"; ``KeyError``) as vectors, the magnitude removed as for FGM,
  and the variables with a ``DEPEND`` of a dimension they do not have (the
  HPCA ``data_quality`` flags; ``ValueError``). The warning on the units of
  the FPI epoch deltas names the variable and its units.
- ``mms.reduce`` accepts a transformation matrix per time as an array
  (n_t, 3, 3) (``TypeError``), and a distribution with a single azimuth or
  polar bin with its widths (``ValueError``).
- ``mms.vdf_to_e64`` accepts energy widths per channel, as
  ``pyrf.average_vdf`` keeps them (``IndexError``).
- ``models.igrf`` accepts datetime64 times (``UFuncTypeError``).
- ``dispersion.one_fluid_dispersion`` accepts a cold plasma (``LinAlgError``):
  the slow mode at 0 and the other two the roots of the cold relation; the
  roots of a warm plasma are unchanged but at the rounding level.
- ``pyrf.ebsp`` accepts ``freq_int`` "pc12" and "pc35" in any case, as
  irfu-matlab, and computes its degrees of polarisation without the false
  warning "invalid value encountered in divide" (complex division by the NaN
  of the censored times; the results are unchanged).
- ``mms.eis_omni`` and ``mms.eis_spec_combine_sc`` give their result the
  attributes common to the telescopes or the spacecraft: they took those of
  telescope 0 or of one spacecraft (e.g. CATDESC "MMS4 ExTOF-S", its
  SCALEMAX and file). The names are those of the combination (``_omni``,
  ``mmsx_``, as SPEDAS), and SCALEMAX the maxima combined as the data.

New features
^^^^^^^^^^^^

- HPCA keys: ``vpara{s}_dbcs_hpca_{srvy,brst}_l2`` and
  ``vperp{s}_dbcs_hpca_{srvy,brst}_l2``, the bulk velocity parallel and
  perpendicular to the magnetic field (DBCS, as the bulk velocity), and
  ``flag{s}_hpca_{srvy,brst}_l2``, the quality flag of each sweep of the ion
  files, for the four species (``hplus``, ``heplus``, ``heplusplus``,
  ``oplus``).

Documentation
^^^^^^^^^^^^^

- ``pyrf.ts_skymap``: ``energy0`` and ``energy1`` are the tables of the times
  with ``esteptable`` 0 and 1 (not of the odd and even times).
- ``pyrf.wavepolarize_means``: the ellipticity is averaged over the three
  rows of the spectral matrix, as IDL and pySPEDAS wavpol: a circular wave
  gives about 0.67, not 1.
- ``mms.hpca_skymap`` and ``mms.get_hpca_dist``: pyrfu uses the masses of the
  ions, SPEDAS 1.0013 times the mass number (0.13 to 0.9 % heavier).
- Type annotations of ``mms.fk_power_spectrum_4sc`` (``w_width`` float),
  ``mms.get_feeps_alleyes`` (``quality_flag`` None) and
  ``plot.ion_brazil_plot_thresh``; ``mms.eis_pad`` requires ``vec``.

Known issues
^^^^^^^^^^^^

- The HPCA velocities in GSM of the files (``v{s}_gsm_hpca_*``, and
  ``vparallel_GSM``, ``vperp_GSM``) are the DBCS velocities rotated from GSE
  to GSM as if DBCS were GSE: the rotation by the tilt of the spin axis (2 to
  4 degrees) is missing. For the velocities in GSM, rotate the DBCS ones with
  ``mms.dsl2gsm`` and the definitive attitude (``defatt``). The
  ``v{s}_gsm_hpca_*`` keys will be deprecated in 2.6.0.

2.5.15 (2026-11-15)
-------------------

This release adds counting statistics for the particle distributions: the
uncertainties and covariance of the moments of ``mms.psd_moments``
(``mms.psd_moments_err``), and the counts, one-count level and error of a
distribution, also of a time-averaged one (``mms.vdf_counts``,
``mms.vdf_one_count``, ``mms.vdf_error``). It documents the false warnings
of matrix products with numpy 2.0 to 2.2 on macOS, and the test suite gives
no warnings, also with Python 3.15.

New features
^^^^^^^^^^^^

- ``mms.psd_moments_err(vdf, vdf_err, sc_pot)``: the counting-statistics
  uncertainties of the moments of ``mms.psd_moments`` (density, bulk
  velocity, pressure and temperature tensors, heat flux) and their
  covariance (time, 19, 19), from the distribution and its error
  distribution (FPI ``disterr``), as Gershman et al. (2015). The errors are
  exact for the density and the particle flux, and linearised for the other
  moments: they agree with Poisson resamplings of the distributions through
  ``mms.psd_moments`` for distributions of thousands of counts, but the
  errors of the bulk velocity and temperature are 15 to 35 % low for a few
  hundred counts.
- ``mms.vdf_counts(vdf, vdf_err)``: the counts of a distribution from its
  Poisson error, (f / delta f)^2; ``mms.vdf_one_count(vdf, counts)``: its
  one-count level, f / N (NaN without counts); ``mms.vdf_error(vdf,
  counts)``: its error, f / sqrt(N). With ``pyrf.average_vdf`` (the mean of
  the distributions and the sum of their counts) they give the one-count
  level and the error of a time-averaged distribution. Averaged over the
  angles, the one-count level is within 1 % of the DIS ``avgf1counts`` of
  the FPI L2 files and 0.75 of the DES one.

Documentation
^^^^^^^^^^^^^

- "Known issues" in the installation page: with numpy 2.0 to 2.2 on macOS
  (Apple Accelerate), matrix products of finite arrays can give false
  warnings (e.g. "divide by zero encountered in matmul") in routines such as
  ``pyrf.mva``, ``pyrf.new_xyz`` or ``mms.vdf_shift``; the results are
  correct, and numpy 2.3 and later no longer give them.

Development
^^^^^^^^^^^

- The test suite gives no warnings: the FEEPS pitch-angle tests use channels
  in the default energy range of ``mms.feeps_pad`` (a new test checks the
  warning without any), and the tests of two warnings of a call check both,
  as the ``unittest.assertWarns`` of Python 3.15 passes on the warnings it
  does not match.

2.5.14 (2026-11-14)
-------------------

This release completes the review of the code quality of the package. The
options of the main distribution and wave routines are keyword-only, so that
a misspelled option raises ``TypeError``; the MMS readers accept the time
intervals of ``pyrf.time_clip``; ``import pyrfu`` writes no file and no
longer imports boto3; and the package is checked with mypy. The largest
routines are rewritten: ``mms.psd_moments`` and
``mms.fk_power_spectrum_4sc`` without numba, ``pyrf.int_sph_dist`` with one
Monte-Carlo kernel, ``pyrf.ebsp`` with stacked spectra, and ``pyrf.c_4_j``
and ``pyrf.shock_normal`` without repeated work. On the MMS data checked
(FGM, EDP, MEC, FPI, FEEPS, EIS and HPCA), the results are unchanged but at
the rounding level, except for the ions of ``mms.reduce`` with a spacecraft
potential and the other changes listed below.

Changed behaviour
^^^^^^^^^^^^^^^^^

- The options of ``pyrf.ebsp``, ``pyrf.int_sph_dist``, ``mms.psd_moments``,
  ``mms.reduce`` and ``mms.get_pitch_angle_dist`` are keyword-only parameters,
  with the same names and defaults: a misspelled or unknown option raises
  ``TypeError`` (it was ignored). ``None`` means "not given" for the options
  tested by presence.
- ``mms.get_data`` raises ``ValueError`` for an unknown source, as the other
  readers (``NotImplementedError``).
- ``mms.make_model_vdf`` and ``mms.make_model_kappa`` use the mass and charge
  of the species: the speeds of the energies E + q V (the charge was
  ignored) and the thermal speed of the species (the proton mass for any
  ion); ``mms.make_model_kappa`` accepts every species of
  ``mms.vdf_convert``. The models are labelled with the energies at
  infinity E + q V at which they are evaluated (the measured energies of the
  distribution before; irfu-matlab ``make_model_dist`` keeps them), and
  ``mms.calculate_epsilon`` corrects the energies of the measured
  distribution with its spacecraft potential and requires them, the times
  and the angles to equal those of the model (``ValueError``; they were
  paired by position).
- ``pyrf.avg_4sc`` labels its result "4sc_avg", as ``pyrf.nanavg_4sc`` and
  ``mms.feeps_avg_4sc``; both raise ``ValueError`` for spacecraft with
  different ``UNITS``, and ``pyrf.nanavg_4sc`` accepts a tuple.
- ``pyrf.sliding_derivative`` leaves out the centre sample of "5ps" and
  "9ps", which has no weight: a NaN there no longer gives NaN.
- ``plot.plot_surf`` places its colour bar 0.01 from the axis on the four
  sides (the bottom and left ones touched it).
- ``import pyrfu`` no longer creates the MMS configuration file in the user
  directory (it is created on the first use, e.g. of
  ``mms.MMS_CFG_PATH``) and no longer imports boto3 (``import pyrfu`` 1.8 s
  instead of 2.3 s).

New features
^^^^^^^^^^^^

- The MMS readers (``mms.get_data``, ``mms.db_get_ts``, ``mms.get_ts``,
  ``mms.get_dist``, ``mms.list_files``, ``mms.list_files_aws``,
  ``mms.list_files_sdc``, ``mms.list_files_ancillary``,
  ``mms.load_ancillary``, ``mms.load_brst_segments`` and the readers built on
  them) accept the time intervals of ``pyrf.time_clip``: the start and stop
  times as ISO 8601 strings (with or without "Z"), datetime64 or
  ``datetime.datetime``, in a list, tuple or array, or a time series. Only a
  list of strings was accepted by some of them. The file listings cached
  before 2.5.14 are listed again once.
- ``mms.dsl2gse`` and ``mms.dsl2gsm`` take ``axis="l"`` for the spin axis from
  the angular momentum of DEFATT (``l_ra``, ``l_dec``), the z axis of DMPA:
  on FGM DMPA data the difference from the GSE data of the files goes from
  1.3e-3 to 2.0e-4 of B. The default stays the body z axis, as irfu-matlab.
- Type annotations: ``Literal`` for the closed sets of flags (38 parameters,
  e.g. ``method``, ``angle_integration``, the colour bar positions), so that
  a type checker catches a wrong flag, and ``X | None`` annotations
  throughout.

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

- ``mms.reduce`` corrects the energies of every species to the energies at
  infinity E + q V: the ions of charge q gain q V (they lost e V, the
  correction of the electrons), and only a species attracted by the
  spacecraft (the electrons for V > 0) has its channels below ``|q V|`` cut
  (the ions below e V were set to zero).
- ``pyrf.nanavg_4sc`` leaves the data gaps of a spacecraft and the times
  outside its range out, as ``mms.feeps_avg_4sc`` (the resampling filled
  them, averaged as data).
- ``mms.list_files_sdc`` reads the times of the SDC file names in UTC: they
  were read as local time, so that on the night of a change to summer time
  the files were out of order and some left out.

Other fixes
^^^^^^^^^^^

- ``pyrf.wavelet`` of a vector from ``mms.get_data`` (component dimension
  ``represent_vec_tot``) raised ``AttributeError``.
- ``mms.psd_moments`` no longer gives spurious "divide by zero" warnings with
  numpy 2.0 and Apple Accelerate.
- ``maven.download_data`` closes its session after a failed download.

Performance
^^^^^^^^^^^

- ``mms.psd_moments`` without numba (the first call 0.2 s instead of 2.6 s:
  no compiled kernel to load); ``mms.fk_power_spectrum_4sc`` without numba
  kernels; ``pyrf.ebsp`` 10-30 % faster; ``pyrf.c_4_j`` 2.3 times faster
  (one resampling and one ``c_4_k``); ``pyrf.shock_normal`` with time series
  5 times faster (the models fitted once); ``pyrf.sliding_derivative`` 40-140
  times faster; ``solo.read_tnr`` 5 times faster on two files;
  ``pyrf.pid_4sc``, ``mms.psd_rebin`` and ``mms.remove_edist_background``
  without per-sample loops.

Documentation
^^^^^^^^^^^^^

- "Messages" in the documentation: the ``pyrfu`` logger, how to see only the
  warnings and how to pass the messages to the handlers of an application.
- The spacecraft-potential correction of ``mms.psd_moments`` (the energies at
  infinity, the channels left out, the relativistic invariant), the NaN of
  ``pyrf.match_phibe_dir`` and ``pyrf.wavepolarize_means`` for a field along
  their reference axis (as irfu-matlab), the default top frequency of
  ``pyrf.wavelet`` (``irf_wavelet`` stops 2.3 % lower), the half window of
  ``pyrf.resample`` rounded to the nanosecond, and the magnetopause models on
  which the bow shocks of ``pyrf.magnetosphere`` and
  ``models.magnetopause_normal`` are based.
- The public docstrings describe the current behaviour only (the history is
  in this changelog).

Development
^^^^^^^^^^^

- The private helpers are in ``pyrfu/_core`` (times, units, per-time
  attributes, configuration files, type aliases; it imports nothing else of
  pyrfu) and ``pyrfu/mms/_internal`` (distribution bins, Monte-Carlo
  sampling, phase-space density units, EPD helpers, the cache). Two import
  cycles are broken (``pyrf``-``plot`` and ``pyrf``-``models``).
- mypy (non-strict) checks the package and its tests, in pre-commit and in
  CI; ``types-requests`` is in the ``type-checking`` extra.
- python-dateutil is no longer a dependency.
- The style sheets and the logo are package data; tests check that the
  imports of each sub-package agree with its ``__all__`` and that the
  ``Literal`` flags agree with the docstrings.

2.5.13 (2026-11-12)
-------------------

This release fixes the defects found by a review of the code quality of the
package, and gives one home to code that was copied between modules: the time
conversions, the reading of the MMS configuration, the colour bars of the
plotting routines, the per-spin averages of the EPD routines and the units of
the distributions. The energies of the ions of charge q are corrected by
q V for the spacecraft potential in every distribution routine (He++ was
corrected by V in some), and several routines are faster or read their data
files once. On the MMS data checked (FGM, EDP, MEC, FPI, FEEPS, EIS and HPCA
of 2017-07-11), the results are unchanged but for He++ and differences at
the rounding level, listed below. ``pyrf.wave_fft`` no longer removes the
mean of each frame, as irfu-matlab ``irf_wavefft``, and gives its result
with ``scaled=False``.

Changed behaviour
^^^^^^^^^^^^^^^^^

- The modules no longer have ``__author__``, ``__email__``,
  ``__copyright__``, ``__license__``, ``__version__`` and ``__status__``
  attributes (nothing read them, and ``__version__`` had 15 stale values):
  ``pyrfu.__version__`` is the version of the package.
- ``mms.fft_bandpass`` keeps the dimensions, coordinates and attributes of
  the input, as ``pyrf.filt``: e.g., the second dimension of the FGM vectors
  stays ``represent_vec_tot``. Inputs of 2 or 6 components raised, and one of
  1 component was squeezed.
- ``plot.plot_spectr`` forwards its other keyword arguments to
  ``pcolormesh`` (e.g., ``alpha``, ``edgecolors``, and ``shading`` or
  ``rasterized`` to replace the defaults): they were ignored, so that a
  misspelled keyword now raises matplotlib's error. ``pad`` is a named
  keyword, with the same default (0.01).
- An MMS configuration without "default" is "local" for every reader
  (``mms.db_get_ts`` raised ``NotImplementedError("Resource None")``, and
  ``mms.copy_files`` ``KeyError`` without "local"), and one that is not a
  JSON object gives the default settings. The configuration is read once,
  until the file changes. ``mms.db_init`` writes the file at once, as
  ``maven.db_init`` and ``solo.db_init``: a failed write left a partial
  file, read then as the default settings.
- ``pyrf.unix2datetime64`` of NaN is NaT (1970-01-01 on arm64, with a cast
  warning).
- ``lp.photo_current`` returns the photoemission of the surface materials
  only without arguments (zeros for the three arguments did too, and an array
  of potentials with a zero area raised "truth value of an array is
  ambiguous"), and raises ``ValueError`` for some but not all of
  ``iluminated_area``, ``u`` and ``distance_sun``.

New features
^^^^^^^^^^^^

- ``plot.colorbar`` takes ``where`` ("right", the default, "left", "top" or
  "bottom"; ``ValueError`` otherwise), with the ticks and the label on the
  outer side. The plotting routines place their colour bars with it.
- ``pyrf.t_eval`` takes inputs of any shape and keeps their coordinates and
  attributes: the second dimension had to be "comp" (``AttributeError`` for
  the FGM ``represent_vec_tot``), and tensors were not taken. A time after the
  last sample raises ``IndexError`` with a message.
- ``pyrf.iso86012unix`` takes tuples, and ``pyrf.iso86012unix`` and
  ``pyrf.iso86012datetime`` times with a trailing "Z" (numpy warned).
- ``pyrf.start`` takes a Dataset, as ``pyrf.end``.
- ``mms.vdf_convert`` accepts "1/(cm^2 s sr)", the energy flux units of
  ``mms.def2psd``.
- ``pyrf.wave_fft(scaled=False)`` gives the result of irfu-matlab
  ``irf_wavefft``: the raw FFT of the windowed frames, the symmetric window
  for a window given by name, the first round(n / 2) frequencies and the
  frames timed round(n / 2) samples after their start (the frame lengths stay
  in seconds). The default, ``scaled=True``, keeps the convention of
  ``scipy.signal.spectrogram``.

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

- The energies of the ions of charge q are corrected by q V for the
  spacecraft potential everywhere, with the ``charge`` attribute (1 by
  default, 2 for the HPCA He++): ``mms.vdf_d3v``, ``mms.vdf_velocity``,
  ``mms.vdf_partial_density``, ``mms.vdf_flux``, ``mms.vdf_omni``, the Monte
  Carlo reductions and ``mms.calculate_epsilon`` took V whatever the charge,
  while ``mms.psd_moments`` and ``mms.vdf_projection`` took q V. For He++, the
  summed partial densities were 0.7 % below the ``psd_moments`` density at
  20 V.
- ``pyrf.resample`` and ``pyrf.ts_append`` tell the per-time attributes of a
  distribution (e.g., the energy tables) by the rule of ``pyrf.time_clip``:
  with as many times as energy channels, ``resample`` averaged the energy
  tables and ``ts_append`` appended them. A 0-d array attribute raised
  ``IndexError`` in ``resample``.
- ``pyrf.start`` and ``pyrf.end`` are computed as ``pyrf.datetime642unix``:
  ``start`` differed in the last digit for about 40 % of the times.
- The durations in ns are rounded, not truncated: the time steps of
  ``pyrf.average_vdf`` and ``mms.vdf_to_e64`` (0.0157 s was 15699999 ns), and
  the epoch shift of ``mms.get_ts`` (4099999 ns for 8.2 ms).
- ``mms.reduce`` computes the speeds from the energies at full precision
  (they lost digits at low energies, 1e-8 for 1 eV protons): the reduced
  distributions change by up to 8e-8 of their scale.
- ``mms.psd2def``, ``mms.psd2dpf``, ``mms.def2psd`` and ``mms.dpf2psd`` give
  the values of ``mms.vdf_convert``, which they call: on the float32 FPI
  distributions, they differed from it by up to 1.8e-7.
- ``pyrf.wave_fft`` transforms each frame without removing its mean, as
  irfu-matlab ``irf_wavefft``: ``scipy.signal.spectrogram`` removed it by
  default, so that the lowest frequencies of a signal with an offset were
  wrong (63 % off ``irf_wavefft``).

Other fixes
^^^^^^^^^^^

- ``pyrf.shock_normal``: the shear and shock angles of parallel vectors
  (NaN), and ``mms.eis_pad``: the pitch angle of a telescope along B (NaN).
- ``mms.vdf_convert`` of the FEEPS ion spectra (species "i", not in the mass
  table).
- ``mms.eis_ang_ang`` (``ValueError``), ``mms.eis_skymap_combine_sc`` (equal
  array attributes dropped) and ``mms.eis_combine_proton_spec``
  (``ValueError``, and NaN or NaT fill values kept as a list) compare the
  attributes of array values.
- ``mms.tokenize`` raises ``ValueError`` with a message for a scalar with a
  coordinate system ("too many values to unpack").

Performance
^^^^^^^^^^^

- ``pyrf.t_eval`` with ``numpy.searchsorted`` (1 ms instead of 216 ms for
  the FGM field at the EDP times of 2017-07-11), ``pyrf.c_4_grad`` on arrays
  of the four spacecraft (up to 1.9 times faster),
  ``mms.lh_wave_analysis`` with the correlations of all the directions from
  two potentials (5 ms instead of 86 ms), ``mms.eis_pad`` without a loop
  over the times and bins (about 10 times faster), and ``mms.hpca_pad`` one
  pitch-angle bin at a time (half the peak memory).
- ``feeps_bad_data.json``, the FEEPS sector masks and
  ``shock_models_parameters.json`` are read once (on every call before), and
  ``mms.feeps_corrections`` no longer copies its input.

Documentation
^^^^^^^^^^^^^

- ``pyrf.shock_normal``: the keys of the models in ``info``
  (``slavin_holzer``, ``peredo``, ``fairfield_meridian_4o``,
  ``fairfield_meridian_no_4o`` and ``formisano_unnorm``; short names were
  documented) and the parameters of the models (``alpha``, ``eps``, ``l``,
  ``x_0`` and ``y_0``).
- The modules written by other contributors credit them in their module
  docstring.

Development
^^^^^^^^^^^

- The code copied between modules is in shared private modules:
  ``pyrf/_time.py`` (time conversions), ``pyrf/_time_attrs.py`` (per-time
  attributes), ``_user_config.py`` (configuration files), ``mms/_epd.py``
  (per-spin averages), ``mms/_eis_attrs.py`` and ``mms/_vdf_bins.py``
  (speeds, bin volumes and charges). Dead and commented-out code is removed,
  and ``pyrf.datetime2iso8601`` no longer uses pandas.

2.5.12 (2026-11-11)
-------------------

This release brings the tests of the whole package to full coverage (all the
statements and branches of ``pyrfu.lp``, ``pyrfu.maven``, ``pyrfu.models``,
``pyrfu.plot``, ``pyrfu.pyrf``, ``pyrfu.solo`` and the top level, after
``pyrfu.mms`` in 2.5.11), and fixes what that brought up.
``lp.LangmuirProbe`` follows irfu-matlab ``lp.lprobe`` (the wire had no area
and no capacitance), the plotting routines take NaN and zero energies and
2-D arrays of axes, and several routines raise a clear error for inputs they
accepted silently, with wrong results. The checks of the inputs raise
``TypeError``, ``ValueError`` or ``FileNotFoundError`` instead of
``AssertionError``, so that they also hold with ``python -O``. On the MMS
data checked (FGM, MEC, EDP and FPI ions of 2017-07-11), the results of the
routines changed are unchanged.

Changed behaviour
^^^^^^^^^^^^^^^^^

- The checks of the inputs raise ``TypeError`` (a wrong type),
  ``ValueError`` (a wrong value, shape or flag) or ``FileNotFoundError``
  (a data path that does not exist) instead of ``AssertionError``, in
  ``pyrfu.pyrf`` (``c_4_j``, ``cart2sph_ts``, ``cotrans``, ``date_str``,
  ``e_vxb``, ``eb_nrf``, ``ebsp``, ``edb``, ``filt``, ``gse2gsm``,
  ``histogram``, ``mean_bins``, ``resample``, ``shock_normal``,
  ``shock_parameters``, ``start``, ...), ``pyrfu.mms`` (``get_ts``,
  ``hpca_calc_anodes``, ``list_files``, ``list_files_ancillary``,
  ``reduce``), ``pyrfu.solo``, ``pyrfu.maven`` and ``lp.thermal_current``.
  Asserts are removed by ``python -O``, which let wrong inputs through:
  e.g., a path that does not exist was written to the configuration by
  ``solo.db_init`` and ``maven.db_init``, an unknown ``p_type`` of
  ``lp.thermal_current`` was computed as a cylinder, an unknown ``ref_sys``
  of ``pyrf.shock_parameters`` was the spacecraft frame, and
  ``pyrf.ebsp(no_resample=True)`` took E and delta_b at different sampling
  frequencies. Code that catches ``AssertionError`` for these checks must
  catch the new exceptions. ``pyrf.date_str`` with a single time raises
  ``ValueError`` (``IndexError``), and ``pyrf.edb`` takes a numpy
  ``angle_lim``.
- ``solo.read_tnr`` and ``solo.read_lfr_density`` raise
  ``FileNotFoundError`` when no file covers the time interval: they returned
  None.
- ``lp.thermal_current`` returns zeros for a zero density or temperature, as
  irfu-matlab: it returned None.
- ``pyrf.filt``: the default ``f_max`` is 0, as irfu-matlab ``irf_filt``,
  so that ``filt(inp, f_min)`` is a high-pass, without warning. It was 1 Hz,
  with a ``FutureWarning`` since 2.5.2 (planned for 3.0): ``filt(inp, f_min)``
  was a band pass from ``f_min`` to 1 Hz, and filtered everything out for
  ``f_min`` above 1 Hz. Give ``f_max=1`` for the former band pass;
  ``filt(inp)`` raises ``ValueError`` (it was a 1 Hz low-pass).
- ``pyrf.filt`` raises ``ValueError`` for a band pass with ``f_min`` not
  below ``f_max``, which filtered everything out (about 1e-4 of the input).
- ``pyrf.dot`` raises ``TypeError`` or ``ValueError`` unless both inputs are
  vectors with the same number of components, as ``pyrf.cross``: a vector
  and a scalar were broadcast (wrong numbers for 3 samples).
- ``pyrf.c_4_grad`` raises ``ValueError`` for a scalar field with another
  method than "grad" (unrelated errors, or numbers for "div" with 3
  samples).
- ``pyrf.c_4_v`` raises ``ValueError`` for crossing times relative to MMS1:
  numbers are epochs in seconds, and relative times were read as a
  velocity.
- ``pyrf.average_vdf`` raises ``ValueError`` for ``n_pts`` outside 1 to the
  number of distributions ("need at least one array to stack"), and
  ``TypeError`` for a bool.
- ``pyrf.int_sph_dist`` (and ``mms.reduce``) raise ``ValueError`` for a
  ``weight`` other than None, "lin" and "log" (it was taken as None), and for
  ``d_v_m`` or ``d_v_p`` given alone (it was ignored).
- ``pyrf.norm`` raises ``ValueError`` for a tensor and ``TypeError`` for an
  input that is not a DataArray; the norm of a scalar is its absolute value
  (``AxisError``).
- ``pyrf.ts_spectr`` and ``pyrf.ts_tensor_xyz`` raise ``TypeError`` for
  attributes that are not a dict, as ``pyrf.ts_scalar`` and
  ``pyrf.ts_vec_xyz``: they were replaced by an empty dict.
- ``pyrf.l_shell`` warns for positions not in km (in R_E, L was about 1e-3,
  with no message), as ``pyrf.c_4_j``.
- ``pyrf.mva_gui``: ``get_minvar`` raises after Reset, as before any
  selection: it returned the normal of the whole interval.
- ``plot.set_color_cycle`` raises ``ValueError`` for an unknown palette (it
  was taken as "series"); "series" is accepted by name.
- ``plot.use_pyrfu_style(fancy_legend=True)`` sets framed legends whatever
  the style sheet: it had no effect with the "pyrfu" sheet.
- ``plot.plot_clines`` leaves out the lines of a 0 or NaN energy, with a
  warning, the colour scale from the positive energies (``ValueError``
  "Invalid vmin or vmax"), and raises ``ValueError`` without positive energy.
- ``plot.plot_spectr`` leaves out the energies that are not finite, and with
  a time-dependent table the times without one (``ValueError`` in
  pcolormesh); with ``cscale="log"``, no ``clim`` and no positive data (an
  empty interval), it warns and sets the colour limits to [1, 10] ("Invalid
  vmin or vmax").

New features
^^^^^^^^^^^^

- ``pyrf.mean_field`` fits each component of any time series, scalars and
  tensors too: only vectors of 3 components were accepted (``IndexError``).
- ``pyrf.time_clip`` takes the time interval as a tuple, and in
  ``datetime.datetime`` (``TypeError``).
- ``pyrf.new_xyz`` takes the matrix as a list, ``pyrf.optimize_nbins_2d``
  the bounds as arrays, and ``pyrf.shock_parameters`` the vectors as lists
  (``AttributeError``, ``ValueError``, ``TypeError``).
- ``plot.make_labels`` labels a 2-D array of axes (e.g. of
  ``plt.subplots(2, 2)``) row by row (``AttributeError``).

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

- ``lp.LangmuirProbe`` as irfu-matlab ``lp.lprobe``: the area of the wire
  was always 0 (its radius, an array, was not recognised), its capacitance
  raised ``TypeError``, and that of a probe without sphere too; the surface
  photoemission of the material is set (the condition was inverted); a
  stazer has the mean of its two radii; the ratios of a probe without
  surface are NaN. The capacitance of a short wire is that of a cylinder of
  ``pyrf.estimate``, which corrects the formula of irfu-matlab (51 % too
  low). The areas, capacitances and photoemission agree with irfu-matlab
  R2024a; ``ValueError`` for more than two wire radii (an assertion
  compared the radii with 2).
- ``pyrf.edb`` sets Ez to the default value (0, or NaN for "e_perp+nan"):
  a NaN input Ez stayed NaN where the documentation says 0.
- ``pyrf.eb_nrf(flag="b")`` takes the mean direction of B without its NaN
  samples: one NaN made L and M NaN everywhere.
- ``plot.mms_pl_config`` averages the positions without their NaN samples:
  one NaN sample left the 3-D panel empty.

Other fixes
^^^^^^^^^^^

- ``maven.download_data`` downloads as ``mms.download_data``: a temporary
  copy of each file was left, an HTTP error page was saved as the file, and
  there was no timeout; the search has a timeout and raises for HTTP errors.
  No login is sent to lasp.colorado.edu (the public data are downloaded, as
  before).
- ``solo.read_tnr`` takes the sensor as a numpy integer.
- ``pyrf.resample`` of a DataArray with a dimension without coordinate
  (``ValueError``).
- ``pyrf.avg_4sc`` of Datasets with a scalar coordinate, e.g. left by
  ``sel`` (``ValueError``).
- ``pyrf.c_4_k`` of positions on other time lines, resampled to those of
  the first spacecraft (``IndexError``).
- ``pyrf.autocorr`` of a vector of one component (``ValueError``).
- ``pyrf.estimate("capacitance_cylinder")`` without length raises
  ``ValueError`` (``TypeError``).
- ``plot.plot_spectr`` of a Dataset with a coordinate that is not along the
  energies, e.g. a scalar coordinate left by ``sel`` (``IndexError``).
- urllib3 >= 1.26.5 is a dependency: ``mms.list_files_sdc`` imports it (its
  ``Retry`` with ``allowed_methods``), and it was only installed through
  requests and botocore, which allow older versions (before 1.26.5, it
  does not import with Python 3.12). ``requirements.txt`` (used by the
  documentation build) takes ``keyrings.alt>=5.0.2``, as ``pyproject.toml``:
  it was pinned to 5.0.2.

Documentation
^^^^^^^^^^^^^

- ``pyrf.ebsp`` returns a dict, with ``k_tp``, ``flagFac``, ``full_b``,
  ``b0`` and ``r`` (a Dataset with ``k`` was documented).
- ``pyrf.calc_sqrtq`` computes the square root of Q, from a pressure tensor
  in field-aligned coordinates (the formula of Q was documented).
- ``pyrf.shock_parameters``: the input and output keys and their units (the
  speeds are in m/s).
- ``pyrf.wavepolarize_means``: the helicity is from 0 to 1, as irfu-matlab
  and IDL (-1 to 1 was documented).
- ``pyrf.poynting_flux``: the time integral, as irfu-matlab, is exact for a
  uniform sampling only.
- ``plot.plot_magnetosphere``: the default colours (tab:blue and tab:green)
  and ``field_lines``; ``plot.zoom``: the keyword arguments are those of the
  connecting lines.
- ``maven.download_data``: the data path of the MAVEN configuration, and the
  login, not implemented.

2.5.11 (2026-11-10)
-------------------

This release brings the tests of ``pyrfu.mms`` to full coverage (all the
statements and branches), and fixes what that brought up: the readers of the
MMS files (``mms.get_ts``, ``mms.get_dist``, ``mms.get_data`` and the file
listings), the averaging windows of ``mms.fk_power_spectrum_4sc``, and the
handling of missing data in the EIS, FEEPS and HPCA routines. The file
listings no longer leave out a file starting in the last fraction of a second
of the time interval, the AWS reads are retried when the connection breaks,
and the pitch angles of ``mms.eis_pad`` and ``mms.hpca_pad`` are NaN where
there is no magnetic field. On the FPI, FGM, HPCA, FEEPS and EIS files
checked, the values read are unchanged.

Changed behaviour
^^^^^^^^^^^^^^^^^

- The attributes of several values of the CDF variables are lists of their
  values (``mms.get_ts``, ``mms.get_dist``, ``mms.get_variable`` and
  ``pyrf.read_cdf``): they were lists of one list, e.g. ``VALIDMIN`` and
  ``VALIDMAX`` of the FGM vectors, ``[[-17000, -17000, -17000, 0]]`` (152 of
  the 43572 attributes of 58 MMS files; the others are unchanged). An
  attribute of several times is a datetime64 array (it was a list of raw
  TT2000 values).
- ``mms.get_ts`` gives distinct names to the dimensions whose DEPEND share a
  label, with the number of the DEPEND: the 4-D HPCA azimuths are
  ('time', '_1', 'comp', '_3'); they were ('time', '_', 'comp', '_'), with
  which ``isel`` selected both and ``mean`` raised.
- ``mms.rotate_tensor`` sets ``COORDINATE_SYSTEM`` to "FAC", "GSE" or "GSM",
  and removes it for "rot": the output kept that of the input (e.g. "GSE"
  on a tensor in field-aligned coordinates). The values are unchanged.
- ``mms.eis_pad_spinavg`` sums a counts PAD (``method="sum"`` of
  ``mms.eis_pad``) over each spin, by default (``method`` argument, the
  ``method`` attribute of the PAD): it was averaged, still labelled "sum".
- ``mms.feeps_avg_4sc(flag="pad")`` raises ``ValueError`` for PADs of
  different pitch-angle bins (they were averaged by bin index), as
  ``mms.eis_pad_combine_sc``.
- ``mms.eis_skymap(to_psd=True)`` raises ``ValueError`` unless the
  distribution is a differential particle flux, as ``mms.feeps_skymap``
  (``KeyError`` without ``UNITS``, a conversion error for counts).

New features
^^^^^^^^^^^^

- ``mms.vdf_shift``: ``sc_pot``, the new grid in the energies at infinity,
  as ``mms.vdf_rebin``. ``mms.vdf_omni``: ``sc_pot`` with ``v_frame``, the
  energies of the omni-directional distribution at infinity (``ValueError``
  without ``v_frame``).
- ``mms.reduce`` takes the distributions in any units of
  ``mms.vdf_convert`` (differential energy and particle fluxes too): only
  s^3/cm^6, s^3/m^6 and s^3/km^6 were accepted ("Invalid units!!").
- ``mms.get_data`` and ``mms.remove_edist_background`` take the source in
  any case, and "default" for the default resource of the configuration, as
  ``mms.db_get_ts``, ``mms.db_get_variable`` and ``mms.load_ancillary``:
  "SDC" and "default" raised ``NotImplementedError`` or ``ValueError``.
- The reads from AWS are made again (three attempts, 1 s then 2 s apart, with
  a warning) when the connection is reset or times out while the file is
  received, which botocore does not retry: they raised at once. The S3
  errors (``ClientError``) are still raised at once.

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

- ``mms.list_files``, ``mms.list_files_aws`` and ``mms.list_files_sdc`` take
  the end of the time interval to the second above: it was cut to the
  second below, so a file starting in the last fraction of a second of the
  interval was left out (the MMS1 FGM burst file of 2019-09-14 08:07:03 for
  an end at 08:07:03.5), and the day directory of an end just after midnight
  was not listed. The listings of whole-second intervals are unchanged.
- ``mms.eis_pad`` and ``mms.hpca_pad`` give no pitch angle (NaN) outside the
  time range of the magnetic field and in its gaps, as
  ``mms.feeps_pitch_angles``: B was held at its last value and interpolated
  across (with B ending early on MMS1 HPCA burst 2017-07-11, 70 % of the
  values after its end were kept). In ``mms.hpca_pad``, a sample without
  pitch angle was in every bin. Where B covers the data, the PADs are
  unchanged.
- ``mms.fk_power_spectrum_4sc`` averages over contiguous windows of ``cav``
  samples, labelled by the sample before their centre (even ``cav``, as
  irfu-matlab) or their centre (odd ``cav``): an odd ``cav`` used ``cav - 1``
  samples per window and skipped one. The results for an even ``cav`` are
  unchanged.
- ``mms.eis_spin_avg`` and ``mms.hpca_spin_sum`` with ``method="sum"`` give
  NaN for a spin without data (it was 0, as data), as the means.
  ``mms.hpca_calc_anodes`` leaves out the anodes without data (one made the
  spectrum NaN), NaN where no anode has data.

Other fixes
^^^^^^^^^^^

- ``mms.get_ts``: times in CDF_EPOCH and CDF_EPOCH16 (``KeyError``);
  ``TypeError`` for a DEPEND_0 that is not a time.
- ``mms.get_dist``: fast files of a single record or with one energy table
  for all records, and burst files with records of one stepping-table
  parity only (``IndexError``); the ``energy0`` and ``energy1`` variables of
  the files that have them are 1-D (they were (1, n)). Unchanged on the FPI
  burst and fast files.
- ``mms.list_files_ancillary`` with glob characters in the data path (e.g.
  ``mms_data[2]``: no file was found).
- ``mms.download_data`` and ``mms.download_ancillary``: each download writes
  its own temporary file, so that two downloads of a file at once (e.g. two
  notebooks) both complete; they shared it, and the second raised
  ``FileNotFoundError``, which stopped the loop. The files keep the mode of
  the files of the user.
- ``mms.list_files``, ``mms.list_files_ancillary``, ``mms.download_data``,
  ``mms.download_ancillary``, ``mms.get_data`` and
  ``mms.remove_edist_background`` read the configuration with its defaults
  (``FileNotFoundError`` without a configuration file).
- ``mms.reduce`` of a distribution with azimuths of all times (1-D ``phi``,
  ``AttributeError``).
- ``mms.vdf_projection`` raises ``TypeError`` for an input that is not a
  Dataset (``AttributeError``).
- ``mms.eis_skymap`` without global attributes (``KeyError``).

Documentation
^^^^^^^^^^^^^

- The MMS configuration (``pyrfu.mms.MMS_CFG_PATH``, set with
  ``mms.db_init``) instead of ``pyrfu/mms/config.json`` and
  ``pyrfu.mms.mms_config.py`` in the docstrings of the readers.
- ``mms.read_feeps_sector_masks_csv``: the time interval in ISO 8601 (the
  documented "YYYY-MM-DD/hh:mm:ss" raised ``ValueError``); ``mms.dsl2gsm``:
  the direction and the example are those of GSM (they were of GSE);
  ``mms.list_files_sdc``: the SDC rights and user are those of the
  configuration (a ``username`` argument that does not exist was
  documented).
- ``mms.get_feeps_alleyes`` and ``mms.get_feeps_omni``: the partial spins at
  the edges of the time interval are left out of the spin averages (since
  2.5.8); the key of ``mms.get_feeps_omni`` is
  ``{data_unit}{specie}_{data_rate}_{data_lvl}``, e.g. "fluxe_srvy_l2".
- ``mms.feeps_pad``: the zero fluxes are set to NaN before averaging, as IDL
  SPEDAS, so that the PAD is the mean of the non-zero fluxes.
- ``mms.reduce``: the default polar grid, the speeds of the channels
  corrected for the spacecraft potential as irfu-matlab, has several zero
  speeds with a positive ``sc_pot``; the ``vg`` and ``vg_edges`` options.
- ``mms.rotate_tensor``: "gse" and "gsm" rotate a tensor in DSL;
  ``mms.eis_pad_combine_sc``: the PADs of counts are averaged over the
  spacecraft too, as IDL SPEDAS.

Development
^^^^^^^^^^^

- ``pyrfu.mms`` is tested to all its statements and branches, the numba
  kernels of ``mms.psd_moments`` and ``mms.fk_power_spectrum_4sc`` through
  their Python functions. The tests no longer use a hard-coded ``/tmp``.

2.5.10 (2026-11-06)
-------------------

This release keeps the MMS files read from the SDC and AWS in a cache, so that
reading the same data again needs no network, and makes the speeds of the
distribution routines always relativistic: the ``relativistic`` arguments are
removed. It fixes the FEEPS and HPCA spins across data gaps, the HPCA
pitch-angle distributions with a missing azimuth record, the time series with
times in microseconds (as xarray now keeps them), the per-time attributes of
the distributions cut in time, and a series of checks on the inputs of the
distribution routines. It adds the sum of the telescopes to ``mms.eis_pad``
for counts.

Changed behaviour
^^^^^^^^^^^^^^^^^

- The files read from the SDC and AWS are kept in a cache, on by default:
  ``mms.get_data``, ``mms.db_get_ts``, ``mms.db_get_variable``,
  ``mms.get_eis_allt`` and ``mms.load_ancillary`` (SITL data included) read
  them again from the cache, and from the network only once. The cache is in
  the user cache directory (e.g. ``~/Library/Caches/pyrfu/mms`` on macOS,
  ``~/.cache/pyrfu/mms`` on Linux), in the layout of the SDC, readable by the
  user only. It holds up to 1 GB: each file is removed 4 h after its last use,
  then the least recently used ones above the size, and larger files are not
  kept. The file listings are kept for 4 h, so a file reprocessed meanwhile is
  read after that, or after ``mms.clear_cache()``. The SDC login happens only
  when a file is downloaded. A failure of the cache (full or read-only disk)
  gives a warning and the file is read from the network. ``mms.db_init``
  sets the cache, or turns it off (``cache=False``); local data
  (``source="local"``) are not cached.
- The speeds of the distribution routines are always relativistic, and the
  ``relativistic`` arguments are removed (``TypeError``): ``mms.dpf2psd``,
  ``mms.psd2dpf``, ``mms.vdf_convert``, ``mms.psd_moments``,
  ``mms.vdf_velocity``, ``mms.vdf_d3v``, ``mms.vdf_flux`` and
  ``mms.vdf_partial_density``. The phase-space density keeps the convention
  of its data, given by the ``relativistic`` attribute: relativistic,
  f = gamma^3 m J / v^2, for the FEEPS skymaps (now also the intensity
  skymaps of ``mms.feeps_skymap(to_psd=False)``), non-relativistic,
  f = m J / v^2 with v^2 = 2 E / m, for the FPI, HPCA and EIS files. Where
  it is integrated over the velocities, a non-relativistic one is first
  multiplied by 2 gamma^5 / (gamma + 1) (+5 % at 5 keV and +27 % at 27 keV
  for electrons, less than 0.01 % for ions), so that the results do not
  depend on the convention:

  - ``mms.psd_moments``, ``mms.vdf_partial_density``, ``mms.vdf_flux``,
    ``mms.vdf_macroparticles``, ``mms.calculate_epsilon`` and
    ``mms.eis_moments`` (relativistic speeds and momenta): FPI electron
    densities up to 0.24 % higher, bulk speeds up to 0.5 % lower, ions
    unchanged to 2e-6;
  - ``mms.reduce``, ``mms.vdf_cuts``, ``mms.vdf_projection`` and
    ``mms.vdf_rebin(base="cart")`` give the relativistic phase-space density
    (``relativistic`` attribute) at the relativistic speeds: for FPI
    electrons, f up to 27 % higher and speeds up to 3.8 % lower at 30 keV;
  - ``mms.vdf_shift``, ``mms.vdf_rebin`` (energy grids), ``mms.vdf_omni``,
    ``mms.make_model_vdf`` and ``mms.make_model_kappa`` give their result in
    the convention of the input, from the relativistic speeds and volumes;
  - ``mms.vdf_velocity``, ``mms.vdf_d3v`` and ``plot.plot_pad_polar``:
    relativistic speeds.

  The thermal speeds of the model distributions, ``mms.scpot2ne`` and the
  Langmuir-probe currents keep their (non-relativistic) definitions.
- ``mms.psd_moments`` raises ``ValueError`` when ``partial_moments`` is not
  0/1 (or boolean), not of the shape of the data, or a DataArray at other
  times than the distribution. The full moments were returned and the
  problem only logged at INFO, as irfu-matlab.

New features
^^^^^^^^^^^^

- ``mms.db_init``: ``cache``, ``cache_size`` (bytes, 1e9 by default),
  ``cache_max_age`` (hours, 4 by default) and ``cache_dir`` (the user cache
  directory by default, saved as an absolute path); ``TypeError`` for a
  ``cache`` that is not ``True`` or ``False``, a size or an age that is not a
  number, or a directory that is not a path, ``ValueError`` for a size or an
  age that is not positive. The configurations of earlier versions get the
  default cache.
- ``mms.cache_info``: the settings, number and size of the cached files, and
  the number of listings. ``mms.clear_cache``: empties the cache (its own
  directories only).
- ``mms.eis_pad``: ``method="sum"`` for counts. Each telescope is in the bin
  of its centre pitch angle, [k ``pa_width``, (k + 1) ``pa_width``), 180 deg
  in the last bin, and the bins are the sums of their telescopes, as
  ``mms.get_pitch_angle_dist(meanorsum="sum")``: they hold all the counts
  once (the mean puts a telescope in up to three bins). A bin without
  telescope or data is NaN. ``method="mean"`` (the default) is unchanged;
  ``ValueError`` for another method; the method is in the attributes.
- ``maven.download_data``: the optional keys ``plan`` (MAG coordinates, e.g.
  "pl" or "ss") and ``file_extension`` are documented. Without them, all the
  files found are downloaded; with a plan, the MAG .sts files unless
  ``file_extension`` is given.

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

- ``mms.feeps_avg_4sc`` leaves a spacecraft out of the average where it has
  no data: in its data gaps (two samples more than 1.5 sampling periods
  apart), and before the start and after the end of its data (beyond half a
  sampling period). The resampling to the times of the first spacecraft
  filled the gaps by interpolation and extrapolated past the ends, which
  were averaged as data: with 5 min of MMS3 data missing (2017-07-11), the
  average was 73 % off in the gap, and 27 % at the last time where a
  spacecraft's data ended one sample early. Where the data are continuous,
  the averages are unchanged.
- ``mms.feeps_spin_avg``, ``mms.feeps_pad_spinavg``,
  ``mms.feeps_sector_spec`` and ``mms.feeps_skymap`` also end a spin at a
  data gap (two samples more than 1.5 median sampling periods apart). The
  two partial spins around a gap of a whole number of spins counted as one
  complete spin, stamped before the gap: 235 of 2591 MMS1 ion survey spins on
  2015-10-16. The other days checked (2017, 2020, 2024) are unchanged.
- ``mms.hpca_pad`` matches each half-spin of ``aze`` with its samples of the
  distribution by time, as ``mms.get_hpca_dist``. The half-spins were paired
  by count after the first one: a missing ``aze`` record gave every later
  half-spin the azimuths of the next one (MMS1 2017-07-11 22:33-22:36 burst
  has one: the peak pitch-angle bin was wrong at 59 % of the samples after
  22:33:15). The half-spins not complete in the distribution (data gaps,
  start azimuths not 0 to 15) or without azimuths (zeros, as IDL SPEDAS) are
  NaN: zero azimuths were used as azimuths, and a gap or one bad half-spin
  raised ``ValueError``.
- ``mms.hpca_spin_sum`` uses only the complete spins (the 16 start azimuths
  in order, no data gap): the spins cut by data gaps were kept as partial
  sums or means. ``ValueError`` when ``saz`` is not at the times of the data
  (misaligned spins were used).
- Times in microseconds, as xarray now keeps them (from datetime objects or
  pandas 3): ``pyrf.psd`` and ``pyrf.wave_fft`` gave frequencies 1000 times
  too large, ``pyrf.start`` and ``pyrf.end`` times 1000 times too small, and
  ``pyrf.ebsp`` no times or ``IndexError``. Times in nanoseconds are
  unchanged.
- ``mms.get_pitch_angle_dist`` and ``mms.get_gyrophase_dist`` with ``tint``
  keep the step table and the energy and time widths of the times kept
  (``pyrf.time_clip`` of the distribution). They were at full length, so
  the energy edges of ``mms.vdf_d3v`` and ``mms.vdf_flux`` of the output
  were midpoints: -22 % to +47 % per bin on FPI burst.
- ``pyrf.time_clip`` clips the attributes of the particle distributions by
  name: the per-time ones (step table, time, energy and azimuthal widths,
  FEEPS coverage) with their number of dimensions, never the per-bin ones
  (energy tables, polar, pitch-angle and gyrophase widths). The energy tables
  were clipped when there were as many times as channels (32), and the
  per-channel EIS energy widths when there were as many times as channels.
  The other array attributes are clipped by their length, as before.
- ``mms.def2psd`` and ``mms.psd2def`` follow the ``relativistic`` attribute,
  as ``mms.dpf2psd`` and ``mms.psd2dpf``: the energy fluxes of a
  relativistic (FEEPS) skymap were converted as non-relativistic ones (off by
  a factor 20 at 500 keV for electrons).
- ``mms.remove_idist_background`` converts the background to the units of
  the distribution with the mass of its species: it was converted to
  s^3/cm^6 with the proton mass whatever the units, so nothing was removed
  from a distribution in s^3/m^6. ``ValueError`` for an electron
  distribution, a background at other times (it was used by position) or
  one that is not an energy flux. FPI in s^3/cm^6 is unchanged to float32
  rounding.
- ``mms.remove_edist_background`` with ``n_sec`` removes the photoelectron
  model averaged over azimuth, as irfu-matlab: it was averaged over the
  polar angle, which gave a secondary population 55 % off per bin (median)
  on the FPI model.
- ``mms.make_model_vdf`` raises ``ValueError`` when ``n_s``, ``v_xyz`` or
  ``t_xyz`` are not at the times of the distribution, as
  ``mms.calculate_epsilon``: the times of ``n_s`` only had to differ by a
  constant (moments 1 h away were accepted and used by position), and those
  of ``v_xyz`` and ``t_xyz`` were not checked.
- ``pyrf.datetime642unix`` gives NaN for NaT, as ``pyrf.iso86012unix`` (it
  was -9.2e9 s).

Other fixes
^^^^^^^^^^^

- ``mms.vdf_projection`` of a skymap with a single time (``IndexError``).
- ``mms.vdf_to_e64`` and ``mms.vdf_projection`` (``mms.psd_rebin``) work on
  the channels kept by ``mms.vdf_elim``: twice the channels of a table (64
  were assumed, ``ValueError``).
- ``mms.eis_pad_combine_sc`` gives the energy widths and energy attributes
  of the spacecraft of the energies (they were those of the spacecraft of
  the times: 7 widths for 6 energies on MMS2-4 survey, energy attributes
  dropped). ``ValueError`` for PADs of different species or methods, and in
  ``mms.eis_spec_combine_sc`` for spectra of different species.
- ``pyrf.resample`` raises ``TypeError`` for a datetime input with numeric
  reference times: the reference became 1970 dates (values extrapolated
  decades away, or a misleading ``RuntimeError``).
- ``pyrf.average_vdf`` works without energy widths, or with ``None``
  (``KeyError``, ``TypeError``), and keeps per-channel widths (they were
  sliced as times).
- ``plot.plot_ang_ang`` with one time plots the distribution at the closest
  time, as documented: it took the next one, and raised ``IndexError`` after
  the last sample.
- ``maven.download_data`` without ``plan`` (``KeyError``) and for the
  instruments other than MAG, which downloaded nothing, silently;
  ``FileNotFoundError`` if no file matches.
- ``pyrf.datetime642iso8601`` takes datetime64 in any unit (arrays in s,
  min, h or D raised ``TypeError``), and so ``pyrf.datetime2iso8601`` of a
  scalar in s or D and ``mms.get_ts`` and ``mms.get_dist`` with a ``tint``
  in s; ``pyrf.get_omni_data`` gives times in ns, as the other time series
  (with pandas 3 they were in us).
- ``mms.get_eis_allt`` and ``mms.db_get_ts`` give the name of the file in
  their messages (the S3 object was printed for the AWS files).
- ``mms.db_init`` expands ``~`` in ``local`` (``local="~/data"`` raised
  ``FileNotFoundError`` for ``<cwd>/~/data``).

Documentation
^^^^^^^^^^^^^

- ``mms.def2psd``: the formula is rendered (``.. math::``) and the energy
  flux is in keV/(cm^2 s sr keV).
- ``pyrf.start``: the time is in seconds since 1970 (unix time).
- ``pyrf.time_clip``: to select times of a distribution, use
  ``pyrf.time_clip`` rather than ``Dataset.isel`` or ``Dataset.sel``, which
  keep the per-time attributes at full length.

2.5.9 (2026-11-02)
------------------

This release gives units to the outputs of the ``pyrf`` and ``mms``
routines, in the notation of the MMS files: ``UNITS`` is kept, converted or
composed from the units of the inputs (products, ratios and powers, not
simplified), outputs of inputs without ``UNITS`` have none, and a warning
is raised when an input is not in the units a routine assumes. It adds
``mms.hpca_skymap``, the HPCA ion distributions as skymaps for
``mms.reduce``, ``mms.psd_moments`` and the ``vdf_*`` routines, which take
the mass of each species (O+, He++, ...). ``mms.vdf_projection`` takes the
energy edges of the channels from their widths. On the FPI distributions,
checked against 2.5.8 on burst and fast survey ions and electrons, the
values of the distribution routines are unchanged except for these energy
edges and the default Cartesian grid of ``mms.reduce`` (see below).

Changed behaviour
^^^^^^^^^^^^^^^^^

- Units are no longer set for inputs without units: ``mms.eis_pad``,
  ``mms.feeps_pad``, ``mms.feeps_skymap`` and ``mms.get_gyrophase_dist``
  give no ``UNITS`` without input ``UNITS`` (they set "" or an intensity).
  ``mms.feeps_skymap(to_psd=True)`` raises ``ValueError`` for eyes without
  ``UNITS`` (they were taken as intensities).
- ``mms.eis_skymap`` gives phase-space densities in s^3/cm^6, as the FPI
  distributions and ``mms.feeps_skymap``; they were in s^3/m^6 (the values
  are 1e-12 times the previous ones).
- ``ValueError`` for spacecraft in different ``UNITS``:
  ``mms.eis_spec_combine_sc``, ``mms.eis_pad_combine_sc`` and
  ``mms.feeps_avg_4sc`` (the units of the reference spacecraft were taken).
- ``UserWarning`` when an input carries ``UNITS`` other than those the
  factors of a routine assume (the values are unchanged): ``pyrf.c_4_j``
  (positions in km, fields in nT), ``pyrf.plasma_calc``,
  ``pyrf.plasma_beta``, ``pyrf.pres_anis``, ``pyrf.e_vxb``,
  ``pyrf.dynamic_press``, ``pyrf.poynting_flux``, ``pyrf.vht``,
  ``pyrf.ebsp`` (E in mV/m, B in nT), ``mms.fk_power_spectrum``,
  ``mms.fk_power_spectrum_4sc``, ``mms.lh_wave_analysis`` and
  ``mms.whistler_b2e``.
- The units are written as in the MMS files: ``pyrf.integrate`` "(mV/m) s"
  (was "(mV/m)*s"), ``pyrf.gradient`` "(mV/m)/s" and "1/s" for
  dimensionless inputs (were "mV/m/s" and "/s"), ``pyrf.edb`` "deg" (was
  "degrees"), ``pyrf.pvi`` ``UNITS`` "" (it set a lowercase ``units``,
  "dimensionless"), ``mms.whistler_b2e`` "(mV/m)^2/Hz" (was "(mV/m)^2
  Hz^-1") and ``mms.pad_diffusion`` "(s^3/cm^6)/s" (was "s^3/cm^6/s", and
  "1/s" for inputs without units).
- ``mms.fk_power_spectrum`` labels the wave numbers (2 pi / lambda, as
  irfu-matlab) in 1/m; they were labelled rad/m (the values are unchanged).
- ``mms.psd_moments`` raises ``ValueError`` for an unknown species
  (``AssertionError`` for species not starting with "e" or "i"); so do
  ``mms.reduce`` and ``mms.vdf_projection``.
- ``mms.get_eis_allt`` raises ``ValueError`` for a species without energy
  table, the PHxTOF oxygen (a single channel, not loaded by IDL SPEDAS); it
  raised ``KeyError``.

New features
^^^^^^^^^^^^

- ``mms.hpca_skymap``: the HPCA ion distributions as skymaps, one per
  half-spin, for ``mms.reduce``, ``mms.psd_moments``, ``mms.vdf_omni``,
  ``mms.vdf_shift`` and the other skymap routines. The look directions are
  in DBCS, as FPI (the angles of the files are the particle directions),
  with the two anode fans 180 deg apart as 32 azimuths and 8 polar angles,
  and the kinetic energies and fluxes per unit kinetic energy (the files are
  per charge), with the species and charge. Phase-space densities are in
  s^3/cm^6 by default.
- Species: ``mms.reduce``, ``mms.psd_moments``, ``mms.vdf_projection`` and
  the conversions between phase-space density and fluxes take the mass of
  the species of the distribution: oxygen (EIS), O+ and O++ (from the 16O
  atomic mass, 15.879 proton masses), He+ (4He), He++ and the HPCA names
  (``"hydrogen+"``, ``"helium++"``). They used the proton mass for all the
  ions (``mms.reduce`` and ``mms.psd_moments`` raised for other species
  than ions and electrons, and the conversions for these). In
  ``mms.psd_moments`` and ``mms.vdf_projection``, ions of charge q
  (``charge`` attribute, 1 by default) gain q V from the spacecraft
  potential. ``mms.psd_moments`` accepts the electrons in any case.
- ``mms.reduce`` accepts energy widths per channel, as those of the EIS
  skymaps (``ValueError``).
- ``pyrf.c_4_grad``: the divergence of a tensor field (time, 3, 3),
  d T_ij / d x_i (e.g. of a pressure tensor); ``ValueError`` for a tensor
  with the other methods (they raised a broadcasting ``ValueError``).
- ``UNITS`` for outputs that had none:

  - Vector algebra: ``pyrf.dot`` and ``pyrf.cross`` (the product of the
    units), ``pyrf.dec_par_perp`` (the input units, alpha in rad),
    ``pyrf.convert_fac`` of a scalar (its units), the ``pyrf.cotrans``
    matrices and dipole direction ("").
  - Derivatives and spectra: ``pyrf.sliding_derivative`` (units/s),
    ``pyrf.psd`` (units^2/Hz, or units^2), ``pyrf.wavelet`` (units^2/Hz,
    units/Hz^0.5 for the complex coefficients, frequencies in Hz),
    ``pyrf.autocorr`` ("" or units^2), ``pyrf.struct_func`` (units^order),
    ``pyrf.histogram`` and ``pyrf.histogram2d`` ("" for counts, 1/units for
    densities), ``pyrf.wavepolarize_means``, the ``pyrf.ebsp`` spectra and
    Poynting flux (uW/(m^2 Hz)).
  - Four spacecraft: ``pyrf.c_4_grad`` (units of the field per unit of the
    positions: nT/km, nT^2/km for ``bdivb``, 1/km for ``curv``, nPa/km for a
    tensor), ``pyrf.c_4_k`` (1/km), ``pyrf.c_4_j`` (A/m^2, N/m^3),
    ``pyrf.pid_4sc`` and its error ((km/s)/km, nPa ((km/s)/km)),
    ``pyrf.st_diff`` (km/s).
  - Statistics: ``pyrf.mean_bins`` and ``pyrf.median_bins`` (the units of
    ``inp1`` for the statistics and of ``inp0`` for the bins).
  - Plasma parameters: ``pyrf.plasma_calc`` (SI: rad/s, Hz, m/s, m, ""),
    ``pyrf.plasma_beta``, ``pyrf.pres_anis``, ``pyrf.calc_ag``,
    ``pyrf.calc_agyro``, ``pyrf.calc_dng``, ``pyrf.calc_sqrtq``,
    ``pyrf.anisotropy_thresholds`` and ``pyrf.brazil`` (""), ``pyrf.vht``
    (E_HT in mV/m).
  - ``pyrf.get_omni_data``: the units of each variable, as OMNIWeb (nT,
    km/s, cm^-3, K, nPa, mV/m, deg, R_E, s, sfu, "" for the indices and
    ratios). ``pyrf.read_cdf`` reads the attributes of the CDF variables.
  - MMS moments and reductions: ``mms.psd_moments`` (cm^-3, km/s, nPa, eV,
    mW/m^2), ``mms.reduce`` (SI, s/m^4 in 1D and s^2/m^5 in 2D, on velocities
    in km/s), ``mms.calculate_epsilon`` and the ``mms.vdf_find_low_counts``
    mask (""), ``mms.scpot2ne`` (cm^-3).
  - MMS waves: ``mms.fk_power_spectrum_4sc`` (normalised powers "", wave
    numbers in 1/m, frequencies in Hz), ``mms.lh_wave_analysis`` (phi_eb in
    V).
  - Angles in deg: the pitch angles and gyrophases of
    ``mms.get_pitch_angle_dist``, ``mms.get_gyrophase_dist``,
    ``mms.feeps_pitch_angles``, ``mms.feeps_pad``, ``mms.eis_pad`` and
    ``mms.hpca_pad``; the ``mms.feeps_omni`` energies are in keV.
  - ``mms.load_ancillary``: the DEFEPH, DEFATT and DEFQ columns (positions
    in km and velocities in km/s, as the file headers and IDL SPEDAS;
    angular velocities in deg/s, angles in deg, quaternions "",
    ``elapsed_sec`` in s, ``epoch_mms_tai`` in d; DEFQ ``q`` "" and
    ``scale`` in km).

- Attributes kept (they were lost): ``pyrf.mean_field``, ``pyrf.t_eval``,
  ``pyrf.avg_4sc`` of distributions (data and coordinates),
  ``mms.get_pitch_angle_dist`` and ``mms.get_gyrophase_dist`` (the
  attributes of the data; only ``UNITS`` was kept), ``mms.vdf_shift`` and
  ``mms.vdf_rebin`` (``LABLAXIS`` and the coordinate attributes; the other
  data attributes for ``base="cart"``), ``mms.hpca_calc_anodes`` (the
  attributes and energies of the input), ``mms.hpca_pad`` (the units of
  ``vdf``), ``mms.feeps_sector_spec`` (the attributes of the eyes),
  ``mms.feeps_correct_energies`` (the energy attributes),
  ``mms.eis_proton_correction`` (the attributes of a Dataset: energy widths
  and species). ``mms.spectr_to_dataset`` copies the attributes (they were
  shared with the spectrum).

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

- ``mms.vdf_projection`` takes the energy edges of the channels from their
  widths (``delta_energy_minus`` and ``delta_energy_plus``) when the skymap
  has them: FPI (fast survey, and burst with a single energy table), EIS
  and FEEPS. They were halfway between the channels in log(E), as
  irfu-matlab, which is wrong for EIS and FEEPS. The distribution values are
  unchanged; on FPI, the grid edges move by up to 3.5 % (burst) and 6 %
  (fast) in the lowest channels and by 1 % at the top. Two or more burst
  distributions with alternating energy tables are rebinned to 64 channels
  and keep the log(E) edges. With angular widths (``delta_phi_*``,
  ``delta_theta_*``: FEEPS, HPCA), each bin is sampled at 5 x 5 directions,
  so that a bin crossing the elevation limit or two sectors counts in
  proportion (its centre only was used).
- ``mms.vdf_projection`` uses the mass of the species: the electron mass
  for species starting with "e" and the proton mass for all the others,
  so the speeds of O+ were 4 times too large.
- ``mms.reduce``: the default Cartesian grid (``base="cart"``) spans the
  upper energy edge of the top channel in double precision. The float32
  energies of the files made the relativistic speed of the ions 0.05 % too
  small (2484.20 km/s for 2485.49 km/s at 32 keV), and the grid as much too
  narrow. The upper edge is taken at the start of ``tint`` (it was the
  first time of the distribution).
- ``mms.eis_moments`` uses the masses of He2+ (3.9726 proton masses) and O+
  (15.879) in the conversions between phase-space density and fluxes; they
  were 4 and 16, so the densities and pressures were 0.34 % and 0.38 % too
  large and the mean speeds as much too small.

Other fixes
^^^^^^^^^^^

- ``mms.eis_proton_correction`` keeps the attributes of a Dataset: without
  the energy widths, ``mms.eis_moments`` raised on ``mms.eis_omni`` of its
  output.
- ``mms.feeps_omni`` works on eyes without ``UNITS``, and
  ``mms.get_pitch_angle_dist`` on distributions without ``UNITS``
  (``KeyError``).
- ``mms.spectr_to_dataset`` sets ``UNITS`` on the data variable (only on the
  Dataset: the unit conversions raised ``KeyError``).
- ``mms.get_hpca_dist`` gives ``units_name`` "flux" for fluxes and "df_cm"
  for phase-space densities, from the ``UNITS`` (IDL SPEDAS takes it from
  the variable name; it was always "df_cm").
- Wrong units: ``pyrf.normalize`` gives "" (it kept the input units),
  ``pyrf.cart2sph_ts`` gives no ``UNITS`` (the input units were copied onto
  the angles), and ``pyrf.pvi_4sc`` gives "" and rad (it kept nT).

Documentation
^^^^^^^^^^^^^

- ``mms.reduce``: as irfu-matlab, where the correction is for the electrons
  only, ``sc_pot`` corrects the energies as those of electrons, E - e V, for
  all the species (the ions gain q V in ``mms.psd_moments`` and
  ``mms.vdf_velocity``). The ``species`` attribute gives the mass.
- ``pyrf.get_omni_data``: Kp is times 10, as OMNIWeb.

2.5.8 (2026-10-30)
------------------

This release fixes the MMS EIS routines, checked against pySPEDAS, the IDL
SPEDAS source and FPI-DIS: the pitch angle distributions keep the zero
fluxes, the spin averages keep the complete spins only, the spacecraft are
combined at the same look directions and times, the PHxTOF and ExTOF
channels are combined as IDL SPEDAS 6.1, the angle-angle distributions bin
every sample, and the partial moments integrate over the channel widths.
The conversions between phase-space density and fluxes use the proton
mass, as the FPI products (1.46 % for protons and electrons), and He2+ for
the alphas. The FEEPS spin averages, skymaps and sector spectrograms also keep
the complete spins only.

Changed behaviour
^^^^^^^^^^^^^^^^^

- ``mms.eis_ang_ang`` gives the look directions in DBCS by default
  (``frame="dbcs"``) and raises ``ValueError`` without ``defatt``; it gave
  them in GSE without ``defatt``. Use ``frame="gse"`` for GSE.
  ``mms.eis_combine_proton_skymap`` passes ``defatt`` and ``frame``.
- Spin averages keep the complete spins only (the partial first and last
  spins and the spins cut by data gaps were kept), each at the time of its
  first sample, and raise ``ValueError`` without a complete spin:
  ``mms.eis_spin_avg``, ``mms.eis_pad_spinavg``, ``mms.eis_ang_ang``,
  ``mms.feeps_spin_avg``, ``mms.feeps_pad_spinavg``, ``mms.feeps_skymap``,
  ``mms.feeps_sector_spec`` and ``mms.get_feeps_omni(spin_avg=True)``.
  ``mms.eis_spin_avg`` was at the 5th of the 8 survey samples of a spin, and
  ``mms.eis_pad_spinavg`` one spin early.
- ``mms.eis_pad`` raises ``ValueError`` without ``vec`` (the pitch angles
  were taken from X-GSE), for a ``vec`` that is neither a time series nor a
  direction, when no channel is in ``energy``, and for a ``pa_width`` that
  doesn't divide 180 (the bins had gaps).
- ``mms.eis_combine_proton_spec``, ``mms.eis_moments`` and
  ``mms.eis_proton_correction`` take fluxes only, as IDL SPEDAS: they raise
  ``ValueError`` for counts and count rates (``UNITS`` of the CDF), and
  ``mms.eis_combine_proton_spec`` for PHxTOF and ExTOF in different units.
  Data without ``UNITS`` are not checked.
- ``ValueError`` for invalid inputs: ``mms.eis_omni`` and
  ``mms.eis_spec_combine_sc`` (unknown method, was ``AssertionError`` in
  ``mms.eis_omni``), ``mms.eis_pad_spinavg`` (spin numbers not on the times
  of the PAD: a PAD of a sub-interval was misaligned without warning),
  ``mms.eis_combine_proton_spec`` (different telescopes, cross-over channels
  that don't pair), ``mms.eis_pad_combine_sc`` (different pitch angle bins),
  ``mms.eis_skymap_combine_sc`` (different units or species, unknown
  method) and ``mms.eis_moments`` (no energy widths).
  ``mms.eis_proton_correction`` raises ``TypeError`` (was
  ``AssertionError``) for an input that isn't xarray.

New features
^^^^^^^^^^^^

- ``mms.eis_ang_ang`` and ``mms.eis_combine_proton_skymap``: ``frame``,
  ``"dbcs"`` or ``"gse"``.
- ``mms.eis_pad`` accepts a direction as a NumPy array (``TypeError``).
- ``mms.eis_moments`` accepts ``"helium"``.
- Attributes: ``mms.eis_omni`` keeps the energy widths and the species, and
  the spin numbers and sectors as coordinates; ``mms.eis_pad`` gives the
  units (``UNITS``, ``LABLAXIS``), species, energy widths of the channels
  used and ``pa_width`` (it had none), and ``mms.eis_pad_spinavg`` keeps
  them; the outputs of ``mms.eis_moments`` have their units.

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

- ``mms.psd2def``, ``mms.psd2dpf``, ``mms.def2psd``, ``mms.dpf2psd`` and
  ``mms.vdf_convert`` use the proton mass, as the FPI products: the
  constant m_p^2 / (2 e^2) is 0.54494. It was 0.53707, with the atomic mass
  unit as irfu-matlab: for protons and electrons, the fluxes were 1.46 %
  too large and the phase-space densities 1.46 % too small (FPI-DIS
  ``defi`` / ``psd2def(vdf_omni(pdi))`` was 0.985, now 0.9993). The alphas
  (``"alpha"``, ``"alphas"``, ``"helium"``) are He2+ ions, 3.9726 proton
  masses (they were 4): their conversions change by 0.08 % (4 atomic mass
  units were close to He2+), and their speeds in the ``vdf_*`` routines by
  0.35 %.
- ``mms.eis_pad`` keeps the zero fluxes, as IDL SPEDAS and pySPEDAS (they
  were left out: the PADs were biased high, and the bins without counts
  NaN), and selects the channels with their lower edge at E -
  ``delta_energy_minus`` (it was E +). With the pitch angles of the files,
  the PADs equal pySPEDAS's.
- ``mms.eis_ang_ang`` bins the look directions on their own domains: the
  azimuth in [0, 360) and the polar angle in 6 bins from 10 to 170 deg,
  labelled at the bin centres. They were binned on [-180, 180] and [-80,
  80]: about 19 % of the samples were binned, at the polar angle + 90 deg.
  Each cell is the mean of its samples (the last sample was kept), NaN when
  empty (zeros).
- ``mms.eis_combine_proton_spec`` uses the channels of IDL SPEDAS 6.1: the
  lowest ExTOF channel is left out and every PHxTOF channel kept (it kept
  the lowest ExTOF channel and left out the top PHxTOF one). The energy
  widths are E minus the lower edge and the upper edge minus E (the edges
  were stored), and the samples are those at the times of both instruments
  (they could be paired across times).
- ``mms.eis_combine_proton_pad`` gives the PADs of the combined spectra,
  ``mms.eis_pad(mms.eis_combine_proton_spec(...))``, labelled with their
  energies (the columns were stitched from three channel selections and
  mislabelled, and the defaults raised on the 2016 tables); ``despin`` uses
  ``mms.eis_pad_spinavg`` (the PHxTOF spins were used on the ExTOF times).
- ``mms.eis_spec_combine_sc`` pairs the full-resolution spectra of the
  spacecraft at the same sector, nearest in time within half a spin (the
  sector gives the look direction), and the spin averages at the nearest
  time. They were paired by index, as IDL SPEDAS and pySPEDAS, which matches
  neither the times nor the look directions (61 to 86 deg apart on MMS2-4,
  2017-07-11). The sum is NaN where no spacecraft has data (it was 0).
- ``mms.eis_pad_combine_sc`` pairs the PADs at the nearest time and the
  closest energy channel, on the energies of the spacecraft with the fewest
  channels. They were paired by index, at the means of the energies of the
  same index, and different numbers of channels raised ``ValueError``. NaN
  without data (it was 0).
- ``mms.eis_skymap_combine_sc`` combines the skymaps at the nearest spin of
  each spacecraft (by index, one missing spin shifted the next ones), with
  the energy widths per channel; NaN where no spacecraft has data (the sum
  was 0). ``mms.eis_skymap`` gives the energy widths in eV, as the energies
  (they stayed in keV).
- ``mms.eis_moments`` sums over the energy channels and their widths: the
  integral by Simpson's rule from the first to the last channel centre left
  out the half channels at both ends (n was 0.39 to 0.94 of the partial
  density for 10 to 100 keV protons, 0.93 to 1.01 now; checked against
  ``mms.psd_moments`` on FPI-DIS, 0.996). With a background, the pressure is
  P - ``p_bg`` (it was reduced by 3 ``p_bg``).

Other fixes
^^^^^^^^^^^

- ``mms.eis_spec_combine_sc`` works on the outputs of ``mms.eis_omni``
  (``KeyError: 'energy_dplus'``) and with a sector without samples on a
  spacecraft (``IndexError``).
- ``mms.eis_skymap`` works with a single time (``IndexError``).
- The spin averages order the spins in time across the wrap of the spin
  counter (about every 15 days; ``numpy.unique`` reordered them).
- ``mms.dpf2psd``, ``mms.def2psd``, ``mms.psd2def``, ``mms.psd2dpf`` and the
  ``vdf_*`` conversions leave out ``LABLAXIS`` when the units change (a PSD
  kept the "Intensity" label of the flux).

Documentation
^^^^^^^^^^^^^

- ``mms.eis_pad``: ``vec`` is the magnetic field in GSE, the frame of the
  look directions; the pitch angles are those of the particles (180 deg
  minus the angle between the look direction and the field); the bins are
  means for every unit (a telescope is in up to three bins).
- ``mms.eis_omni``: ``method``, "sum" for counts and "mean" for everything
  else, as ``mms.vdf_omni``; the plain mean of the telescopes, as IDL SPEDAS
  and pySPEDAS (a NaN in one telescope gives NaN, zeros count).
- ``mms.eis_spec_combine_sc``: ``method``; IDL SPEDAS sums counts.
- ``mms.eis_combine_proton_pad``: the difference with IDL SPEDAS
  ``mms_eis_combine_proton_pad`` (which averages the cross-over channels).
- ``mms.eis_moments``: ``n_bg`` and ``p_bg`` must be the background of EIS
  in the same partial moments, not the FPI-DIS background; they will be
  deprecated, as the EIS files have no background product.

2.5.7 (2026-10-29)
------------------

This release lets ``pyrf.magnetosphere`` take the solar wind directly, as
irfu-matlab, with its magnetopause on the same angles, makes
``pyrf.lowpass`` stable for low cutoffs, and makes ``pyrf.gradient``
differentiate each segment between data gaps separately. ``mms.get_hpca_dist``
pairs each sample with its own azimuth and the anode elevations, and
``mms.get_data`` loads 146 more variables of the MMS CMAD. ``pyrf.wavelet``,
``pyrf.autocorr``, ``mms.rotate_tensor``, ``pyrf.cotrans``,
``pyrf.optimize_nbins_2d``, ``pyrf.ebsp`` and ``pyrf.iso86012datetime`` are
faster, with the same results. It fixes the handling of unusual inputs in
``mms.reduce``, ``pyrf.dist_append``, ``mms.get_dist``, ``mms.psd_moments``,
``pyrf.autocorr`` and ``pyrf.optimize_nbins_1d/2d``.

Changed behaviour
^^^^^^^^^^^^^^^^^

- ``pyrf.lowpass``: the sampling frequency is ``f_s``, as in
  ``pyrf.resample`` and ``pyrf.wavelet``, by default that of the input;
  ``fhz`` still works, with a ``FutureWarning`` (removed in 3.0). An input
  with NaN raises ``ValueError`` (the whole output was NaN), as do a cutoff
  outside (0, f_s / 2) and 12 samples or fewer.
- ``pyrf.magnetosphere`` raises ``ValueError`` for a non-positive or NaN
  dynamic pressure, e.g. without OMNI data in ``tint`` (the curves were
  NaN), and for a Mach number of 1 or less with the bow shock.
- ``mms.reduce`` raises ``ValueError`` (was ``AssertionError``) for an
  unknown ``dim`` or ``base``.
- ``mms.get_hpca_dist`` returns one distribution per half-spin of
  ``azimuth``, with their times (``time``), NaN for the half-spins not
  complete in the data or without azimuths (they were zeros, and a single
  zero azimuth raised ``AssertionError``); ``ValueError`` (was
  ``AssertionError``) for non-monotonic times or no complete half-spin. The
  anode elevations are read from the file of the data by default, as in
  ``mms.hpca_pad``.
- ``pyrf.iso86012datetime`` raises ``ValueError`` for NaT (it was a
  ``strptime`` format error).

New features
^^^^^^^^^^^^

- ``pyrf.magnetosphere``: ``d_p``, ``b_z`` and ``m_a`` give the solar wind
  directly, as irfu-matlab ``irf_magnetosphere(model, Dp, Bz)``; identical
  to it for both models. The model name is case-insensitive.
- ``mms.reduce``: ``verbose=False`` turns off the progress bar.
- ``pyrf.gradient``: ``time_step`` sets the data gaps (steps over 3
  ``time_step``), by default the smallest time step but one, as
  irfu-matlab ``irf_gradient``.
- ``mms.get_data``: 146 more variables of the MMS CMAD:

  - FPI: heat flux and its error, error flags, energy range of the density
    extrapolation, DES pitch angle distributions (low, mid and high energy),
    partial pressure (DBCS), DES fast parallel and perpendicular temperatures;
  - EDP: quality and bitmask of the E field (``qualitye``, ``bitmaske``) and
    of the spacecraft potential (``qualityv``, ``bitmaskv``: they differ),
    slow ``dce`` error and E parallel;
  - FGM: flag, position in GSE and GSM;
  - MEC: quaternions to 11 frames, MLT, MLAT, dipole L, Kp, Dst, Earth and
    Moon eclipse flags, position in SM;
  - HPCA: pressure tensors (DBCS, as irfu-matlab ``P*_dbcs_hpca_*_l2``),
    parallel and perpendicular temperatures, spin-averaged B (GSE, GSM);
  - DSP: E and B power spectral densities (fast, slow);
  - EDI: E and drift velocity (DSL, GSE, GSM; survey);
  - SCM: survey (``b_gse_scm_srvy_l2``) and high-speed burst
    (``bschb_gse_scm_brst_l2``).

  The new frames are ``geo``, ``sm``, ``gse2000``, ``smpa`` and ``ssl``.
- ``mms.get_hpca_dist``: ``elevation`` (the anode elevations), ``source``
  and ``data_path`` (to read them), as ``mms.hpca_pad``.
- ``pyrf.iso86012datetime`` accepts tuples, as ``pyrf.iso86012datetime64``.

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

- ``pyrf.gradient`` differentiates each segment between data gaps
  separately, as irfu-matlab ``irf_gradient`` (it differentiated across
  the gaps): first-order differences at the samples next to a gap, NaN for
  a single sample between gaps; unchanged without gaps. This also changes
  dB/dt in ``pyrf.st_diff``. ``irf_gradient``'s own segments are off by one
  and still differentiate across the gaps next to them.
- ``pyrf.magnetosphere``: the Shue et al. (1998) magnetopause is at the
  angles 0, 0.1, ..., 3.1 rad, as irfu-matlab (it was ``linspace(0, pi,
  31)``: 28 points instead of 29 at the default solar wind). The bow shock
  is unchanged.
- ``pyrf.lowpass``: the elliptic filter is applied in second-order
  sections. The (b, a) form was unstable for cutoffs below about 3e-5 of
  the Nyquist frequency (e.g., 0.1 Hz at 8192 Hz: outputs of 40 for an input
  of 1 over 16 s), and imprecise near it (4 % at 1e-4). The padding is that
  of MATLAB's ``filtfilt`` (12 samples; scipy's 15 changed the first and
  last samples).
- ``mms.get_hpca_dist``: the data of a half-spin are its 16 samples from the
  first one (start azimuth 0). They were shifted by one sample, as in SPEDAS
  ``mms_get_hpca_dist``: each sample had the azimuth of the next one (11.4
  deg off), and the first sample was the last of the previous half-spin. The
  polar angles are those of the anodes (they were 90 deg minus the anode
  numbers), and ``dphi`` and ``dtheta`` have the dimensions of ``phi``.
- ``pyrf.optimize_nbins_1d`` and ``pyrf.optimize_nbins_2d`` include
  ``n_max`` in the numbers of bins tried, as documented (it was left out).
- ``pyrf.autocorr`` computes in double precision: float32 inputs differed by
  about 1e-7.

Other fixes
^^^^^^^^^^^

- ``mms.reduce``: ``lower_e_lim`` accepts an integer (it raised
  ``TypeError``); ``dim`` and ``base`` are case-insensitive (``"CART"``
  failed); a time step without any energy channel above the spacecraft
  potential and ``lower_e_lim`` is NaN (it raised ``IndexError``).
- ``pyrf.dist_append`` (used by ``mms.get_data`` for the distributions)
  joins the energy widths and the half widths of the accumulations only
  when both skymaps have them, and leaves them out otherwise: a missing key
  raised ``KeyError``, the ``None`` of files without energy widths
  ``AttributeError``, and the half widths of the first skymap alone were
  kept with the wrong length.
- ``mms.psd_moments`` no longer warns "invalid value in sqrt" for electrons
  with the spacecraft potential above the lowest channel (unused speeds),
  nor divides by zero where the density is zero (the bulk velocity,
  pressure, temperature and heat flux are NaN there, as before).
- ``pyrf.lowpass`` keeps the attributes of the input.
- ``mms.get_dist`` leaves out the energy widths of the files without them
  (they were None, on which ``mms.reduce`` raised ``TypeError``).
- ``pyrf.autocorr`` accepts integer inputs (``UFuncTypeError``).
- ``pyrf.optimize_nbins_1d`` and ``pyrf.optimize_nbins_2d`` leave out the
  non-finite samples (a NaN raised ``ValueError``), and raise a clear
  ``ValueError`` for constant inputs and x and y of different sizes.
- ``mms.tokenize`` no longer lists the parameters without data (``nbge``,
  ``pbge``, ``defbge``: no FPI DES background; ``tsi``, ``tse``: computed in
  irfu-matlab, the trace of ``ti_dbcs`` or ``te_dbcs`` over 3; ``epar``: the
  ``e_par`` keys); they are invalid parameters.
- ``mms.feeps_active_eyes`` returns the SITL eyes after 16 August 2017 in
  order.
- Faster, with the same results: ``pyrf.wavelet`` (about twice, and 1 to
  1.5 GB less memory for 3 x 200000 samples and 200 frequencies: the
  frequencies were tiled to the size of the transform),
  ``pyrf.autocorr`` (``scipy.signal.correlate``: 65 times on 200000 samples),
  ``mms.rotate_tensor`` (10 to 15 times: all times at once),
  ``pyrf.cotrans`` (the dipole direction once per call, for the
  transformations through GSM and SM), ``pyrf.optimize_nbins_2d`` (15 to 20
  times: about 30 s for 100 x 100 numbers of bins and 1e5 samples),
  ``pyrf.ebsp`` (one SVD per frequency: about 25 %) and
  ``pyrf.iso86012datetime`` (about 100 times).

Documentation
^^^^^^^^^^^^^

- ``pyrf.lowpass``: what it does (it said "low or highpass filter ... and
  subtract from the original").
- ``mms.reduce``: ``sc_pot``, ``lower_e_lim`` and ``verbose``.
- ``pyrf.ts_append``: it returns None for two None inputs (the start of
  accumulation loops).
- ``pyrf.cart2sph``: the azimuth is in (-pi, pi] (it said [0, 2 pi]), and
  the second angle is the polar angle from the z axis.
- ``mms.feeps_active_eyes``: SITL gives the top eyes 5, 11 and 12 for the
  ions too before 16 August 2017, as IDL SPEDAS and pySPEDAS.
- ``mms.get_hpca_dist``: the dimensions of the inputs and outputs.
- ``pyrf.autocorr``: the mean is not removed.

2.5.6 (2026-10-28)
------------------

This release adds single-spacecraft interferometry with the MMS electric
field probes: ``mms.probe_fields`` gives the fields between the six probes,
and ``mms.fk_power_spectrum`` the frequency-wave number power spectrum from
one probe pair. ``pyrf.c_4_v`` and ``pyrf.c_4_v_xcorr`` can give the
velocity in the frame of the positions, as irfu-matlab. ``pyrf.resample``
handles NaN with the cubic and quadratic interpolations, and ``pyrf.mva``
with all its methods. It fixes ``pyrf.integrate``, ``pyrf.mva``,
``pyrf.solid_angle`` and ``mms.fk_power_spectrum_4sc``, checked against
irfu-matlab and exact references.

Changed behaviour
^^^^^^^^^^^^^^^^^

- ``pyrf.resample``: the interpolation methods are the kinds of scipy's
  ``interp1d`` (``"linear"``, ``"cubic"``, ...), and other names raise
  ``ValueError`` (they raised ``NotImplementedError`` from scipy), with a
  hint for MATLAB's ``"spline"``, which is ``"cubic"`` here. With
  ``"cubic"`` or ``"quadratic"``, each component is interpolated through
  its finite samples, as MATLAB ``interp1`` (identical to 1e-16): a NaN
  gave NaN at all the times.
- ``pyrf.mva``, ``pyrf.integrate``, ``pyrf.solid_angle`` and
  ``pyrf.struct_func`` raise ``TypeError`` or ``ValueError`` for invalid
  inputs (were ``AssertionError``, or errors from NumPy or xarray).

New features
^^^^^^^^^^^^

- ``mms.probe_fields``: the fields from the potentials of the six probes of
  EDP (``v6_edp_brst_l2``), for probe interferometry: the single-probe
  fields (each probe against the spacecraft potential estimated by the
  other probes), the diagonal fields between neighbouring spin-plane probes
  and the double-probe fields, as irfu-matlab ``mms.fk_powerspectrum`` and
  ``mms.fk_powerspec_E80``. The channel delays of the burst sampling are
  corrected by a DFT shift (or by interpolation, or not), and the boom
  lengths can be the effective ones of Pedersen et al. (1998).
- ``mms.fk_power_spectrum``: the frequency-wave number power spectrum from
  the probes of one EDP pair (1-2, 3-4 or 5-6) aligned with B, from
  irfu-matlab ``mms.fk_powerspectrum`` (Graham et al. 2016), as a
  ``DataArray`` (f, k) for ``mms.estimate_phase_speed``. It agrees with
  irfu-matlab on MMS1 data of 2017-05-05 (wave numbers to 3e-5 or better).
  With ``field=False`` (the probe potentials instead of the single-probe
  fields), irfu-matlab's wave numbers are wrong (the second potential
  enters with a minus sign, which adds pi to the phase, over half the
  separation of the potentials); here the two potentials are used with
  their separation.
- ``pyrf.c_4_v`` and ``pyrf.c_4_v_xcorr``: ``frame="positions"`` gives the
  velocity in the frame of the positions (e.g., GSE), with each position at
  its own crossing time, as irfu-matlab ``c_4_v`` (checked on a drifting
  tetrahedron). The default, ``"spacecraft"``, is unchanged: the positions
  at the first time, the velocity relative to the spacecraft.

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

- ``pyrf.mva`` with ``"<bn>=0"``: the third eigenvalue is the constrained
  minimum variance, the root of the constraint polynomial, as irfu-matlab
  ``irf_minvar`` (it was the variance along the normal of the field without
  its normal component, zero). The frames are unchanged.
- ``pyrf.integrate``: the times are in seconds from the first one, as
  irfu-matlab ``irf_integrate``. They were converted to float64 seconds
  since 1970, rounded to 256 ns: 6e-5 of a time step at 256 Hz, and 2e-5
  on ``int_e_dt`` and ``corr`` of ``pyrf.match_phibe_dir``.
- ``pyrf.solid_angle`` uses the formula of Van Oosterom and Strackee
  (1983) on the directions of the inputs. The spherical excess with the
  law of cosines (irfu-matlab ``irf.solidangle``) lost all precision for
  small triangles (a relative error of 0.2 for sides of 0.01 rad, and the
  wrong sign for 1e-5 rad), and gave NaN for vectors that are not unit
  vectors and for degenerate triangles.
- ``mms.fk_power_spectrum_4sc``: the wave numbers are the centres of the
  bins of the power maps. ``linspace(-k_max, k_max, num_k)``, as
  irfu-matlab, was up to half a bin off, and so the averages and standard
  deviations of k in the attributes (by 5-8 % on a test case with
  ``num_k=100``). The power maps are unchanged.

Other fixes
^^^^^^^^^^^

- ``pyrf.mva`` ignores NaN samples in the averages, as irfu-matlab (one
  raised ``LinAlgError``).
- ``pyrf.integrate`` accepts two samples, ``(time, 1)`` arrays and tensors
  (they raised), and keeps the attributes, with the units times s.
- ``pyrf.struct_func`` with a single scale (it raised ``ValueError``), also
  given as an integer.
- ``mms.lh_wave_analysis`` with B along x: the plane perpendicular to B is
  built from y instead of x (B x x vanished and all the outputs were NaN,
  as in irfu-matlab).
- ``pyrf.st_diff`` sets ``COORDINATE_SYSTEM`` to ``"lmn"`` on its output.

Documentation
^^^^^^^^^^^^^

- ``pyrf.st_diff``: the formula it computes, the velocity along each of l,
  m and n, valid in the frame of the minimum directional derivative, what
  ``lmn`` is and the units.
- ``pyrf.c_4_grad``: the layout of the gradient, ``"bdivb"`` and
  ``"curv"``, whose average unit vector is not normalised, as irfu-matlab
  (this partly compensates the error of the linear estimate).
- ``pyrf.sph2cart``: the second angle is the colatitude, as returned by
  ``pyrf.cart2sph`` (MATLAB's ``sph2cart`` takes the elevation).
- ``pyrf.dec_par_perp``: ``alpha`` is in radians (degrees in irfu-matlab),
  and zero without ``flag_spin_plane``.
- ``pyrf.struct_func``: the absolute increments, without the nonexistent
  ``ncut``.

2.5.5 (2026-10-23)
------------------

This release completes ``pyrf.c_4_v_xcorr`` for noisy signals, with a
low-pass inside the fit (``f_max``) and errors in speed and direction that
include the correlations of the delays, and adds an example of
four-spacecraft timing by cross-correlation. It reads the MMS DEFQ files,
and fixes ``mms.fft_bandpass``, which could halve a component at a cutoff.

Changed behaviour
^^^^^^^^^^^^^^^^^

- ``pyrf.c_4_v_xcorr``: ``d_speed``, ``d_theta`` and ``e_theta`` follow
  from the slowness covariance ``dm2`` (Vogt et al. 2011, eqs. 19-20),
  with the correlations of the delays, and differ from those of
  irfu-matlab either way. They followed irfu-matlab, with the formulas of
  the simplified case of uncorrelated and identical errors (eqs. 32-33) and
  the scalar time error ``trace(sqrt(dtau2)) / 4``, which ignores the
  correlations, never zero with a pattern made of the four signals. On
  synthetic structures, the delays are anti-correlated (about -1/3), and
  these errors were 15-30 % smaller than the spread of the speed and the
  direction over noise draws (now 0-17 %). On the interplanetary shock of
  2018-01-08, the delays are strongly correlated: the speed error goes from
  34.3 to 15.4 km/s (irfu-matlab: 34.1), and the direction errors from 3.4
  and 3.9 deg to 2.2 and 4.8 deg. Both agree for uncorrelated and identical
  errors.
- ``pyrf.dec_par_perp`` checks the components of its inputs (3 for
  ``b_bgd``, 3 for ``inp``, or 2 or 3 with ``flag_spin_plane``, of which x
  and y are used) and raises ``TypeError`` or ``ValueError`` (was
  ``AssertionError``; an ``inp`` of 2 components failed in a broadcast).

New features
^^^^^^^^^^^^

- ``pyrf.c_4_v_xcorr``: ``f_max`` low-passes the four signals and the
  pattern inside the fit, with the same zero-phase filter for all (a
  raised-cosine roll-off from ``f_max`` / 2 to ``f_max``): the delays are
  unchanged. At or a little above the top of the band of the structure, it
  brings the spread of the delays over noise draws within 1.0-1.4 of the
  reported errors (1.7-2.3 without), and the false matches of
  ``fit="none"`` on a noisy electron hole from 16 % to 1-2 % of the draws.
- ``mms.load_ancillary``, ``mms.list_files_ancillary``,
  ``mms.list_files_ancillary_sdc``, ``mms.download_ancillary`` and
  ``mms.copy_files_ancillary`` find the DEFQ (and PREDQ) files, one for the
  four spacecraft (``MMS_DEFQ_*``, ``ancillary/mms/defq``; they were looked
  for as ``MMS<n>_DEFQ`` and never found): ``load_ancillary("defq", ...)``
  gives the tetrahedron quality factor ``q``, ``scale`` and
  ``maneuver_flag`` every 30 s, for any ``mms_id``.
- ``mms.fft_bandpass`` accepts integer frequencies (they raised
  ``TypeError``).

Other fixes
^^^^^^^^^^^

- ``mms.fft_bandpass``: the frequencies of the FFT bins are those of
  irfu-matlab ``mms.fftbandpass`` (they were spaced by 2 f_nyq / (N - 1)):
  the positive and negative frequencies of a component within a bin of a
  cutoff could fall on either side of it, which halved the component.
- ``mms.load_ancillary`` reads the files without data (``No data exists``,
  e.g. DEFQ of 2017-10-02) as no rows (it raised ``ValueError``).
- ``mms.hpca_spin_sum`` raises a clear ``ValueError`` with fewer than two
  spin starts (one raised ``IndexError``).
- ``pyrf.datetime642unix`` accepts an empty input (it raised
  ``IndexError``).
- ``pyrf.mva_gui``: the Reset button works (every click raised
  ``TypeError``).
- ``pyrf.ts_spectr`` with energies varying with time keeps ``attrs`` on the
  data of the Dataset, with ``TENSOR_ORDER`` (they were dropped).

Documentation
^^^^^^^^^^^^^

- A new example notebook, four-spacecraft timing by cross-correlation: the
  electron hole of Fig. 2 of Kamaletdinov et al. (2021), on 2017-08-04,
  with the delays, the velocity and its errors from ``pyrf.c_4_v_xcorr``,
  and a first guess of the delays in a train of electron holes.
- ``pyrf.c_4_v_xcorr``: the use of ``f_max`` against the noise, and the
  equations of Vogt et al. (2011) behind each error.
- ``pyrf.edb``: ``angle_lim`` is described the right way (with ``"E.B=0"``,
  Ez is computed where B is more than ``angle_lim`` above the spin plane),
  with the formula of each method.
- ``mms.hpca_spin_sum``: the samples after the last spin start are not used,
  as pyspedas.

2.5.4 (2026-10-22)
------------------

This release adds ``pyrf.c_4_v_xcorr``, four-spacecraft timing by
cross-correlation with error estimates, reads the MMS ancillary files from
the SDC, and lets ``psd_moments`` start the ion moments at FPI's
recommended energy channel. The look of the example notebooks becomes the
pyrfu style (``plot.use_pyrfu_style()``, ``plt.style.use("pyrfu")``). All
the example notebooks read their data from AWS, without ``db_init``, in
that style, and the results of several of them are fixed.

Changed behaviour
^^^^^^^^^^^^^^^^^

- ``plot.use_pyrfu_style()`` applies the ``pyrfu`` style sheet on
  matplotlib's defaults: the look of the example notebooks (pyrfu colour
  cycle, ``Spectral_r`` colormap, minor ticks, mathtext in DejaVu Sans,
  frameless legends in the upper right corner). Its colormap, and that of
  ``plot.set_color_cycle("pyrfu")``, is ``Spectral_r`` (was
  ``hot_white_desaturated``), and so the default of ``plot_spectr``. The
  ``pyrfu.mplstyle`` sheet (``plt.style.use("pyrfu")`` once ``pyrfu.plot``
  is imported) is this style: the former serif sheet (labels of size 8,
  ticks in, eps at 600 dpi) is removed.
- ``mms.load_ancillary`` reads the files from the resource of the
  configuration (``source="default"``, see ``mms.db_init``), or from
  ``source``: with ``"sdc"`` or ``"aws"`` (AWS has no ancillary files) it
  reads them from the SDC, where it read only local files. Use
  ``source="local"`` for the former behaviour.

New features
^^^^^^^^^^^^

- ``pyrf.c_4_v_xcorr``: four-spacecraft timing by cross-correlation, from
  irfu-matlab ``c_4_v_xcorr`` and ``irf_4_v_xcorr_errors``, for boundaries,
  current sheets, shocks or localised structures. The delays to a common
  pattern are continuous (band-limited shift of the signals), and the
  velocity and its errors follow Vogt et al. (2011). Scalar or vector
  signals, with cadences that may differ slightly. Without noise, the delays
  are within 5e-5 sample; on the interplanetary shock of 2018-01-08,
  356.8 +- 34.3 km/s (irfu-matlab: 357.5 +- 34.1). ``fit`` chooses what is
  fitted per spacecraft besides the delay: nothing (``"none"``, the default,
  as irfu-matlab), a scale (``"scale"``, for structures seen with amplitudes
  differing by more than a factor of 2, e.g. an electron hole crossed far
  from its centre: unscaled, the delay is wrong, with a poor correlation),
  or a scale and an offset (``"scale_offset"``, not for boundaries). Unlike
  irfu-matlab, no start guess is needed and the delays are not pulled
  towards half-samples (by up to 0.11 sample with linear interpolation).
  With noisy signals, the errors are underestimated unless the signals are
  low-passed to the band of the structure (see its Notes).
- ``mms.load_ancillary`` reads the ancillary files from the SDC (DEFATT,
  DEFEPH; not yet DEFQ, whose files cover the four spacecraft): the latest
  version of each file covering the interval.
- ``mms.psd_moments``: ``en_channels`` accepts a time series of first
  channels, e.g. FPI's recommended energy index ``partidxi_fpi_brst_l2``:
  at each time, the channels from it to the last. FPI's ion moments start
  at this index (0 in dense plasma, up to 11, about 100 eV, in the tenuous
  plasma sheet), and from it ``psd_moments`` agrees with FPI's ion density
  within 4 % on the intervals tested (with all the channels: 3.8 times on
  2017-07-11, MMS1). ``remove_idist_background`` is another correction.
- ``mms.get_data`` keys:

  - ``vpsp_edp_{brst,fast,slow}_l2``: the probe-to-spacecraft potential
    averaged over the probes, as irfu-matlab ``Vpsp_edp_*_l2``;
  - ``partidx{i,e}_fpi_{brst,fast}_l2``: the recommended energy index of
    the FPI partial moments.

- ``plot.plot_spectr`` accepts ``clim`` as a tuple or an array (only a list
  was used; others were ignored silently).
- ``plot.plot_heatmap`` and ``plot.annotate_heatmap`` accept lists (they
  passed the type check, then failed).

Other fixes
^^^^^^^^^^^

- ``plot.plot_projection``, ``plot.ion_brazil_plot_thresh``,
  ``plot.plot_clines``, ``plot.plot_reduced_2d`` and ``plot.plot_surf``
  draw their colour bar or legend in the figure of their axis (they used
  the current figure, e.g. after ``plt.figure()``).
- ``plot.plot_spectr`` with ``pad=0``: the colour bar is against the axis
  (0 was taken as 0.01).
- ``plot.plot_line`` and ``plot.plot_spectr`` use the concise date format
  for times in any unit (only nanoseconds; xarray keeps other units).
- ``plot.pl_tx`` draws the grid as ``plot_line`` (darker panels).
- Reloading ``pyrfu.plot`` (e.g. autoreload in notebooks) raised
  ``ValueError``: the colormaps are registered once.
- ``mms.eis_pad`` and ``mms.eis_pad_spinavg`` no longer warn for the empty
  pitch-angle bins (``Mean of empty slice``).
- The MMS configuration is read again when ``MMS_CFG_PATH`` points to
  another file with the same modification time (the cache was keyed by
  the time only).

Documentation
^^^^^^^^^^^^^

- The example notebooks read their data from AWS, without ``db_init``
  (``load_ancillary`` from the SDC), all in the pyrfu style, with panel
  labels. Fixed results:

  - ``ohmslaw``: the sign of the convection fields (E + V_i x B now matches
    the right-hand side);
  - ``electron_psd``: the units of the phase-space density and the 90 deg
    bin;
  - ``b_e_j``: \|div B\|/\|curl B\| (computed after scaling J), and a note
    on the quality of the curlometer estimate;
  - ``edr_signatures``: the spike filter (the first sample was compared
    with the last) and the units of E'.J;
  - ``particle_distributions``: the 90 deg bin and the angle labels;
  - ``reduced_electron_dist``: reduced in the (B, E x B) frame it is
    labelled with, with the spacecraft potential;
  - ``reduced_ion_dist_para``: the fitted time selected by value;
  - ``particle_pad``, ``walen_test``, ``hpca``: the densities plotted and
    labelled, and the HPCA flux units;
  - ``particle_deflux``: the potential lines below the energy range
    removed.

- ``plot.colorbar`` returns the colour-bar axis, ``plot.plot_spectr``
  ``(axis, cax)`` (not ``fig, axs, caxs``), and ``plot.plot_projection``
  takes velocities in km/s, with a colour bar on the right and matplotlib's
  colormap by default; ``plot.ion_brazil_plot_thresh`` documents
  ``legend`` and ``colors``.
- ``mms.psd_moments``: how its ion moments compare with FPI's.

Development
^^^^^^^^^^^

- ``codecov.yml``: 100 % coverage of the patch, and no drop of the project
  coverage (merges are not blocked).
- ``test_plot.py`` no longer opens 20 figures at import, and every test
  closes its figures.

2.5.3 (2026-10-21)
------------------

This release is the first published to PyPI by trusted publishing. It
fixes ``ebsp`` with ``de_dot_b0``, the time derivatives (``gradient``,
``sliding_derivative``), the reading of MMS files around midnight and of
overlapping ancillary files, and the joining of time series from several
files. It accepts the irfu-matlab variable names in ``get_data``, and
distributions with ``phi`` as ``(phi,)`` in more routines. Several fixes
change results: see `Fixes that change results <v2.5.3 fixes_>`_.

Changed behaviour
^^^^^^^^^^^^^^^^^

- ``mms.tokenize`` (and so ``mms.get_data``) accepts variable names in any
  case, as the irfu-matlab names (``"B_gse_fgm_srvy_l2"``); a name without
  4 or 5 parts and an unknown parameter raise ``ValueError``, as documented,
  instead of ``AssertionError``.
- ``pyrf.read_cdf`` raises ``FileNotFoundError`` for a missing or unreadable
  file (it raised ``AttributeError``).
- ``pyrf.sliding_derivative`` raises ``ValueError`` for an invalid
  ``t_units`` or ``method``, and ``pyrf.ts_convolve`` ``TypeError`` for an
  input that is not a ``DataArray`` (both raised ``AssertionError``).
- ``pyrf.ts_convolve`` returns float64 for integer data (see below).

New features
^^^^^^^^^^^^

- ``pyrf.datetime2iso8601`` accepts ``numpy.datetime64`` times (scalars and
  arrays, e.g. the times of a time series).
- ``pyrf.iso86012datetime64`` accepts a single str and tuples, and times
  ending with ``"Z"`` without warning.
- ``pyrf.ts_time`` accepts any float type and ``datetime64`` in any unit.
- ``pyrf.avg_4sc``, ``pyrf.c_4_grad`` and ``pyrf.c_4_j`` accept a tuple of
  the four spacecraft, as their type hints say.
- ``pyrf.sliding_derivative`` accepts vectors and tensors.
- ``pyrf.ebsp`` accepts ``fac_matrix`` as an array, ``(n, 3, 3)`` on the
  times of ``delta_b`` or a constant ``(3, 3)``, as documented (only a time
  series of matrices worked).
- ``mms.make_model_vdf``, ``mms.calculate_epsilon``, ``plot.plot_ang_ang``
  and ``pyrf.ts_skymap`` accept distributions with ``phi`` as ``(phi,)``,
  as ``vdf_omni`` and ``get_pitch_angle_dist`` (``ts_skymap`` repeats it at
  all times).

.. _v2.5.3 fixes:

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

- ``pyrf.ebsp`` with ``de_dot_b0`` and FAC (the default): E was rotated to
  field-aligned coordinates with B0 resampled to wrong times (in 1970), so
  the E powers, Poynting flux and polarization were wrong whenever B0
  varies (60-80 % perpendicular, x100 parallel, for B0 rotating by 90 deg).
  Identical to irfu-matlab's ``irf_ebsp`` now.
- ``pyrf.gradient`` divided by the median time step: wrong next to data
  gaps (65 times the slope around a 1 s gap in 128 Hz data) and with
  jittered times (15 % for +-1 ms at 128 Hz). It uses the actual time
  steps; unchanged for even sampling. ``pyrf.st_diff`` uses it for dB/dt.
- ``pyrf.sliding_derivative``: times as float64 epochs were rounded to
  256 ns, an error of 0.1 % on the derivative of 8192 Hz data.
- ``pyrf.ts_convolve`` truncated the convolution of integer data (a moving
  average of counts of 0 and 1 gave zeros).
- ``pyrf.ts_append`` (used to join files in ``mms.get_data``,
  ``mms.db_get_ts``, ``mms.get_eis_allt`` and the Solar Orbiter readers):
  a time-dependent 2-D attribute was appended along its second dimension
  (or raised ``ValueError``), a 0-d array became two values and a constant
  table was doubled. As ``time_clip``, only the arrays with the times along
  the first dimension are appended.
- ``mms.list_files`` (local data) missed the file that starts the day
  before the time interval, e.g. a burst segment across midnight: no file,
  or the first minutes of data missing. As ``list_files_aws``, the search
  starts the day before.
- ``mms.load_ancillary`` returned repeated times: DEFATT files repeat some
  times by design and consecutive files overlap (by about 5 minutes). As
  irfu-matlab, the last repeated row of a file is kept and, in an overlap,
  the earlier file (identical to irfu-matlab on MMS1 5-7 Jul 2017).
- ``pyrf.ts_time`` truncated Unix times to the nanosecond (6.5e-5 s gave
  64 999 ns), and ``pyrf.extend_tint`` the extension (0.0157 s added
  15 699 999 ns); both are rounded.
- ``pyrf.pvi_4sc`` gave NaN shear angles for parallel fields (cosines just
  above 1 from rounding) instead of 0.

Other fixes
^^^^^^^^^^^

- ``pyrf.sliding_derivative`` raised ``AttributeError`` with
  ``t_units="s"``, and a method in another case (``"Window"``) gave only
  NaN.
- ``pyrf.ts_skymap`` raised ``IndexError`` for a single time without
  ``energy1``; an invalid ``energy1`` named ``energy0`` in the error.
- ``pyrf.extend_tint`` returns ``str`` items, as documented (they were
  ``numpy.str_``).
- ``pyrf.calc_fs`` and ``pyrf.calc_dt`` give NaN without warnings for a
  series of one sample (documented; ``resample`` and ``avg_4sc`` accept such
  series).
- ``pyrf.magnetosphere``: the bow shock downloaded the OMNI data twice.
- ``mms.list_files`` walks each directory once (the month directory of
  survey data was walked for every day of the interval).
- The SDC file listings no longer request a doubled slash
  (``.../api/v1//file_info/``), and ``mms.list_files_sdc`` imports
  ``urllib.parse`` itself.

Documentation
^^^^^^^^^^^^^

- ``pyrf.plasma_calc``: the keys of the output (``w_pe``, ``v_a``, ``l_i``,
  ... none of the documented ones existed), and the example takes a third
  of the trace as the scalar temperature (it used the trace).
- ``pyrf.pres_anis``: the example passes the tensor in field-aligned
  coordinates (it passed the GSE one); the units are given.
- ``pyrf.wave_fft``: the return order (frequencies, time, spectrogram) and
  the required ``window``.
- ``pyrf.magnetosphere``: the example runs (it was irfu-matlab's, a
  ``TypeError``); both models and the default solar wind are documented.
- ``pyrf.read_cdf``: what it returns (epochs not decoded, size-1 dimensions
  removed).
- ``pyrf.pvi_4sc``: Delta B_ij = B_i - B_j (was B_i - B_i), the outputs
  are lists of the 6 pairs, the angles in radians.
- ``pyrf.sliding_derivative`` documents ``method``, ``pyrf.ts_convolve``
  ``mode``, and ``pyrf.ebsp`` the forms and rows of ``fac_matrix``; the
  ``pyrf.extend_tint`` example runs.

Development
^^^^^^^^^^^

- Releases are published by trusted publishing: the workflow checks that
  the tag is the package version, builds and tests the wheel, and uploads
  without an API token. The TestPyPI upload on every push is removed.
- The PyHC checks (PHEP 3 compliance and PyHC environment compatibility)
  run on ``master`` and ``devel``, from PR #38 by S. Polson.
- A CI job tests the lowest dependency versions that ``pyproject.toml``
  allows, on Python 3.12.
- The coverage is measured on the library only (93 %). The SDC download,
  the local copies and ``db_get_ts`` are tested offline (mocked SDC,
  temporary configuration), and so are the plot functions that had no
  tests; the colour cycle test never ran.

2.5.2 (2026-10-20)
------------------

This release fixes the routines that returned wrong values in common use
(``dft_time_shift``, ``make_model_kappa``, ``scpot2ne``, the ``shock_normal``
Monte Carlo, ``wavelet`` with data gaps, ...), ports the Solar Orbiter TNR
reader from irfu-matlab, and adds multi-spacecraft and probe timing
utilities (``mms4_displacement``, the ``V6`` probe potentials). Each fix is
checked against irfu-matlab, an analytic case or real data. Several fixes
change numerical results: see `Changed behaviour <v2.5.2 changed_>`_ and
`Fixes that change results <v2.5.2 fixes_>`_ before updating an analysis.

.. _v2.5.2 changed:

Changed behaviour
^^^^^^^^^^^^^^^^^

These changes can require updating your code.

- ``pyrf.iso86012unix`` returns Unix seconds (float64, always 1-D, NaN for
  NaT), as its name says and as before 2.3.7; it returned ``datetime64[ns]``,
  the output of ``iso86012datetime64``.
- ``pyrf.rotate_tensor``: the perpendicular rotation (``perp="pp"`` or
  ``"qq"``) is for field-aligned coordinates only, as irfu-matlab. A tensor
  rotated to user-given axes (``"rot"``, e.g. LMN) was also rotated about the
  first axis; an explicit ``"pp"`` or ``"qq"`` with another frame is ignored
  with a warning.
- ``mms.fk_power_spectrum_4sc``: ``k_y_f`` and ``k_z_f`` are on the
  dimensions ``k_y`` and ``k_z`` (both were on ``k_x``).
- ``pyrf.medfilt`` returns float64 (it returned float32).
- ``pyrf.mean_bins`` and ``pyrf.median_bins`` use the bins of
  ``numpy.histogram``: the samples on the bin edges, including ``min(x)`` and
  ``max(x)``, are counted (the first and last bins were often NaN), and the
  non-finite pairs are left out.
- ``pyrf.int_sph_dist`` (and ``mms.reduce``): ``weight="log"`` gives the bins
  1 + ln(f / min f) particles, whatever the units of the distribution. It was
  equal to ``"lin"`` for phase-space densities in SI units.
- ``solo.read_tnr`` returns every sweep, without the subtraction of the
  integral over frequency, and ``solo.read_tnr`` and
  ``solo.read_lfr_density`` read only the latest version of each daily file
  (see `Fixes that change results <v2.5.2 fixes_>`_).

Deprecations
^^^^^^^^^^^^

- ``pyrf.filt``: the default ``f_max`` = 1 Hz adds a 1 Hz low-pass to
  ``filt(x, f_min)``. It warns (``FutureWarning``) and will be ``f_max = 0``
  (high-pass only) in 3.0, as irfu-matlab ``irf_filt``; give ``f_max`` to
  keep the current behaviour without the warning.

New features
^^^^^^^^^^^^

- ``mms.mms4_displacement``: the separations of the six pairs of spacecraft
  along and across the field, and their angle to B (irfu-matlab
  ``mms.mms4_displacement``, to 1e-7).
- ``mms.get_data``: the keys ``v6_edp_{brst,fast,slow}_l2``, the six
  probe-to-spacecraft potentials (irfu-matlab ``V6_edp_*_l2``, identical
  samples).
- ``pyrf.pid_4sc_err`` (the error on Pi-D, Roberts et al., 2023) is exported
  by ``pyrfu.pyrf`` and documented.
- ``mms.dft_time_shift``: new ``f_s`` argument (irfu-matlab ``Freq``).
- ``mms.make_model_kappa``: new ``sc_pot`` argument, as ``make_model_vdf``.
- ``pyrf.shock_normal``: new ``random_state`` in the Monte-Carlo ``spec``.

.. _v2.5.2 fixes:

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

- ``mms.dft_time_shift`` shifted by whole samples and the wrong way, with a
  complex output: as irfu-matlab, it now shifts by any fraction of a sample
  (2e-15 from irfu-matlab).
- ``mms.make_model_kappa``: the units (1e6 too small), the particle
  directions and the azimuths of each time are fixed; the model gives back
  n, V and T through ``psd_moments`` and agrees with irfu-matlab
  ``generate_dist(..., 'kappa')`` to 2e-9.
- ``mms.scpot2ne`` fitted the second photoelectron population with the wrong
  sign (61 % from irfu-matlab on one hour of MMS1 data; now 4e-8).
- ``pyrf.shock_normal``: the time-series (Monte Carlo) branch ignored its
  draws; each of the ``n`` draws (default 100, as documented) now goes
  through the single-value calculation, as irfu-matlab.
- ``pyrf.c_4_v``: the crossing delays of ``datetime64`` inputs are taken in
  integer ns; float seconds since 1970 resolve only ~0.24 µs, 2–3 km/s on
  the velocity of structures crossing the tetrahedron in less than 1 ms.
- ``pyrf.wavelet``: one NaN (or inf) made the whole transform NaN. As
  irfu-matlab, the gaps are set to 0 for the transform and NaN at their own
  times only; ``mms.fk_power_spectrum_4sc`` now works on data with gaps.
- ``mms.estimate_phase_speed`` weighted the fit by the inverse of its
  weights (the weakest points the most).
- ``pyrf.pid_4sc`` mixed the time bases of P and V (``ValueError``, or
  misaligned on shifted grids): P is resampled onto the time base of V.
  ``pyrf.pid_4sc_err`` was NaN wherever Pi or D is 0 (every sample for an
  isotropic pressure).
- ``pyrf.medfilt`` rounded to float32 (0.031 off for values of 1e6).
- ``solo.read_tnr``, port of irfu-matlab ``read_TNR.m``: the first and last
  sweeps were dropped, the sweeps were split at every decrease of the sweep
  number (uint32), the times got out of step with the spectra, and the
  subtraction of the integral over frequency gave negative powers and
  all-NaN spectra (6.5 % on 2022-03-01). A file without the sensor is
  skipped.
- ``solo.read_tnr`` and ``solo.read_lfr_density`` read every version of a
  daily file, and the ``-cdag`` and public files, so a day could be read two
  or three times; ``read_lfr_density`` also read the 10-second product. They
  read the highest version of each date (the public file on a tie), and
  ``read_lfr_density`` sorts its output in time.

Other fixes
^^^^^^^^^^^

- ``pyrf.histogram`` raised ``ValueError`` on any NaN or inf with the
  automatic range; the non-finite samples are left out.
- ``pyrf.date_str`` rejected the standard ``tint`` format
  (``"2019-09-14T07:54:00.000"``), and ``pyrf.iso86012timevec`` any time
  without 9 fractional digits.
- ``pyrf.medfilt`` failed on (time, 9) and (time, 1) series and on a float
  kernel size.
- ``pyrf.ebsp`` with ``de_dot_b0=True`` failed when the full B had another
  cadence than E and dB; it is resampled onto their time line.
- ``mms.fk_power_spectrum_4sc`` failed on vector fields (the first component
  is used, as documented) and on data gaps; ``k_perp`` could be NaN from
  rounding.
- ``mms.scpot2ne`` accepts a scalar temperature, as documented.
- ``pyrf.rotate_tensor`` warned that every ``"rot"`` matrix was left-handed.

Documentation
^^^^^^^^^^^^^

- The example notebooks no longer emit ``SyntaxWarning`` (invalid escape
  sequences in the LaTeX labels).
- ``CONTRIBUTING.rst`` and the installation page give Python 3.12–3.15 and
  an https clone URL.
- The units of ``mms.fk_power_spectrum_4sc`` (rad/m for positions in km) and
  the float64 resolution of ``pyrf.iso86012unix`` are documented.

Development
^^^^^^^^^^^

- CI runs on pull requests (and on pushes to ``master`` and ``devel``), with
  the test extra of the package, and a new job runs the tests of the built
  wheel installed in a clean environment.
- The tests are reproducible (seeded), with a 300 s timeout per test, a
  ``network`` marker, ``--strict-markers`` and ``--strict-config``, and
  targeted warning filters instead of ignoring every ``RuntimeWarning``.
- The docs build with current Sphinx (``docs/requirements.txt``: Sphinx
  9.1, pydata-sphinx-theme 0.22).
- Two Jupyter checkpoint files are no longer tracked.

Requirements
^^^^^^^^^^^^

- Building needs setuptools 77 or later; the license is declared as an SPDX
  expression (PEP 639), and the ``wheel`` pin is removed.
- New test dependency: ``pytest-timeout``.

2.5.1 (2026-10-19)
------------------

This release follows a review of the FEEPS functions against IDL SPEDAS 6.1
and pyspedas, and ports the methods of the irfu-matlab particle distribution
class (``PDist``). The corrected chain ``get_feeps_alleyes`` →
``feeps_corrections`` → ``feeps_omni`` now matches pyspedas to round-off on
real burst and survey data, and the new FEEPS skymaps can be used as the FPI
distributions. The new ``vdf_*`` and ``pad_*`` functions (frame shift,
rebinning, macroparticles, cuts, ...) are each compared with irfu-matlab on
real FPI data. Most FEEPS products change: see
`Changed behaviour <v2.5.1 changed_>`_ and
`Fixes that change results <v2.5.1 fixes_>`_ before updating an analysis.
Where pyrfu deliberately differs from IDL SPEDAS, pyspedas or irfu-matlab,
the docstring says so.

.. _v2.5.1 changed:

Changed behaviour
^^^^^^^^^^^^^^^^^

These changes can require updating your code.

- ``mms.get_feeps_alleyes``: the samples flagged as not valid for science
  are NaN (new ``quality_flag``, default 3, as the pyspedas omni; ``None``
  keeps all samples; L2 only).
- ``mms.feeps_correct_energies``: the energy dimension of each eye is renamed
  ``energy_top-1``, ``energy_bottom-1``, ..., the name given by
  ``mms.get_feeps_alleyes`` (it was ``energy-top-1``). Code selecting the
  energies of corrected eyes by dimension name must use the new names.
- ``mms.feeps_omni``, ``mms.feeps_pad`` and ``mms.feeps_sector_spec`` raise
  ``ValueError`` on eyes whose integral channel isn't split (16 channels):
  call ``mms.feeps_split_integral_ch`` (or ``mms.feeps_corrections``) first.
  ``feeps_omni`` failed with an unclear broadcast error, and ``feeps_pad``
  and ``feeps_sector_spec`` averaged the integral channel as a spectrum
  channel.
- ``mms.feeps_pad``:

  - burst data use the pitch angles of the CDF (``pitch_angle``), as IDL
    SPEDAS and pyspedas; ``angles_from_bfield=True`` computes them from
    ``b_bcs`` as before;
  - there are floor(180 / ``bin_size``) bins of exactly ``bin_size`` from 0,
    labelled at their centres, as IDL SPEDAS and pyspedas. With a
    ``bin_size`` that doesn't divide 180 (e.g. 25), the bins used to spread
    over 0-180 with labels and windows of ``bin_size``;
  - a 32 keV start is accepted, the invalid inputs raise ``ValueError``, a
    range without energy channel warns (the PAD is NaN), and ``UNITS`` is
    that of the eyes (it was always intensity).

- ``mms.feeps_sector_spec`` returns one row per spin, timed at the spin
  start, and no longer ``spinsectnum`` (the spectra were padded with NaN to
  every sample of ``spinsectnum``).
- ``mms.get_feeps_alleyes``: ``"counts"`` raises ``ValueError`` for L2 data
  (counts are in L1b only), and ``"mask"`` returns the sector mask of each
  sample, ``(time, sectornum)``.

Deprecations
^^^^^^^^^^^^

- ``mms.feeps_pad_spinavg``: ``bin_size`` is ignored (the bins are those of
  the PAD) and will be removed.
- ``mms.vdf_frame_transformation``: the warning points to its replacement,
  ``mms.vdf_shift``; it will be removed in 3.0.

New features
^^^^^^^^^^^^

- The methods of the irfu-matlab ``PDist`` class, each compared with
  irfu-matlab on real FPI data (the differences are irfu-matlab bugs, or
  deliberate and documented in the docstrings):

  - ``mms.vdf_convert`` (``PDist.convertto``): phase-space densities
    (s\ :sup:`3` cm\ :sup:`-6`, m\ :sup:`-6` or km\ :sup:`-6`),
    differential energy and particle fluxes;
  - ``mms.vdf_velocity`` (``PDist.v``), ``mms.vdf_solid_angle``
    (``solidangle``) and ``mms.vdf_d3v`` (``d3v``): the velocities, solid
    angles and velocity-space volumes of the bins, from the ``delta_*``
    attributes when they are given;
  - ``mms.vdf_partial_density`` (``dn`` and ``dj``) and ``mms.vdf_flux``
    (``flux``);
  - ``mms.vdf_mask`` (``mask``) and ``mms.vdf_find_low_counts``
    (``find_low_counts``);
  - ``mms.pad_palim`` (``palim``) and ``mms.pad_diffusion``
    (``pitchangle_diffusion``, with the derivatives in radians);
  - ``mms.vdf_shift`` (``shift``): the distribution in a moving frame and in
    rotated coordinates;
  - ``mms.vdf_rebin`` (``rebin``): the distribution on new spherical or
    Cartesian bins;
  - ``mms.vdf_macroparticles`` (``macroparticles``), as one Dataset;
  - ``mms.vdf_cuts`` (``cuts``): cuts along and perpendicular to B, with
    their moments.

  The Monte-Carlo particles of ``vdf_shift``, ``vdf_rebin`` and
  ``vdf_macroparticles`` are uniform in the volume of each bin (in
  v\ :sup:`3` and cos θ); irfu-matlab draws them uniformly in energy and
  polar angle, which biases them towards the low speeds and the poles.

- ``mms.vdf_omni``: ``v_frame`` gives the omni-directional distribution in a
  moving frame, as irfu-matlab ``get_omni_dist_framedep``, e.g. in the normal
  incidence frame of a shock.
- ``plot.plot_pad_polar`` (irfu-matlab ``PDist.plot_pad_polar``): a
  pitch-angle distribution in the (v\ :sub:`∥`, v\ :sub:`⊥`) half plane,
  drawn from its bins or resampled with Monte-Carlo particles.
- ``mms.psd_moments``: ``pitch_angle_range`` with ``b_xyz`` gives the moments
  of the particles in a range of pitch angles, the bins selected by their
  centre (as the partial moments of the irfu-matlab examples) or weighted by
  the fraction of their solid angle in the range
  (``pitch_angle_weight="fraction"``, for wide bins).
- ``mms.get_dist``: the half widths of the accumulations, ``delta_time_minus``
  and ``delta_time_plus`` (s, per time), as irfu-matlab; ``pyrf.dist_append``,
  ``mms.vdf_to_e64``, ``pyrf.average_vdf`` and ``mms.vdf_shift`` carry them.
- ``mms.get_eis_allt``: ``source`` (``"default"``, ``"local"``, ``"sdc"`` or
  ``"aws"``); each file is read once.
- ``mms.feeps_skymap``: FEEPS skymaps, one per spin (time, energy, phi,
  theta), in DMPA and in relativistic phase-space density (s\ :sup:`3`
  cm\ :sup:`-6`), as the FPI distributions, for ``mms.psd_moments``,
  ``mms.reduce`` and ``mms.vdf_projection``. The look directions are despun with the spin
  sectors (a constant per spacecraft, measured on 2015-2024 FGM data), or with
  FGM (``b_bcs`` and ``b_dmpa``). The 4 polar rings of the eyes give coarse
  partial moments above about 30 keV; ``coverage`` gives the fraction of the
  sphere with data, and ``fill_empty`` optionally fills the bins without
  data.
- ``mms.reduce`` uses the angular widths of the skymap (``delta_theta_*`` and
  ``delta_phi_*``) when they are given, as for the FEEPS skymaps, whose 4
  polar bins have different widths; FPI and EIS skymaps are unchanged.
- ``mms.dpf2psd`` and ``mms.psd2dpf``: ``relativistic=True`` converts to
  and from the relativistic phase-space density, f = γ\ :sup:`3` m J /
  v\ :sup:`2` with the relativistic speed v, whose integral over the
  velocities is the density. For electrons, it is larger than the
  non-relativistic f = m J / v\ :sup:`2` (v\ :sup:`2` = 2E/m, the default, as
  FPI) by 4.5 % at 5 keV, 52 % at 50 keV and a factor 2.2 at 100 keV. The
  FEEPS skymaps use it.
- ``mms.psd_moments``: ``relativistic=True`` uses the relativistic speeds,
  momentum (pressure) and kinetic energy (heat flux), for the relativistic
  phase-space density; the default is the ``relativistic`` attribute of the
  distribution (True for the FEEPS skymaps), else False, as before. The
  density is then the integral of the intensity over the energy and the solid
  angle; the non-relativistic moments underestimate the FEEPS electron density
  by about 10 % (more for harder spectra).
- ``mms.get_gyrophase_dist``: gyrophase distributions of a skymap (FPI, EIS,
  FEEPS), optionally in a range of pitch angles. The gyrophase is measured
  right-handed about B from the component of a reference direction
  perpendicular to B (default [1, 0, 0], as ``pyrf.convert_fac``), as Li et
  al. (2022).
- ``mms.get_feeps_alleyes``: the lower and upper bounds of the energy
  channels of each eye, from the CDF, as coordinates along its energies
  (``energy_lower_bound_top-1``, ...).
- ``mms.psd_moments``: ``angle_integration="exact"`` integrates the angular
  kernels over each bin instead of taking them at the bin centre (the
  default, as irfu-matlab). On the FPI grid the moments change by less than
  1 %; on the wide FEEPS bins the midpoint rule underestimates the density by
  8 to 11 %. The FEEPS skymaps use "exact" by default (``angle_integration``
  attribute).
- ``mms.feeps_pad``: ``angles_from_bfield`` (see above).
- ``mms.feeps_remove_sunlit_sectors``: ``i_en``, the energy channel used to
  find the sunlit sectors (default 3, as before).
- The FEEPS sun-contamination masks of 2025-08-14 and 2025-12-26, and the
  updated MMS4 masks of 2025-02-16.

.. _v2.5.1 fixes:

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

Each of these returned wrong values before.

- ``mms.psd_moments`` took every distribution as s\ :sup:`3` cm\ :sup:`-6`
  (FPI): the moments of a distribution in s\ :sup:`3` m\ :sup:`-6`
  (``mms.dpf2psd``, ``mms.eis_skymap``) were 10\ :sup:`12` too large, and in
  s\ :sup:`3` km\ :sup:`-6` (``mms.make_model_vdf``) 10\ :sup:`30`. It now
  reads ``UNITS`` (s\ :sup:`3` cm\ :sup:`-6` if missing) and converts the
  differential energy and particle fluxes with ``mms.vdf_convert``, as
  irfu-matlab. The FPI moments are unchanged.
- ``mms.vdf_omni`` weighted the angles by sin θ, which is exact only on
  uniform polar grids: the weights are the solid angles of the bins. The FEEPS
  skymaps were 4 % off; the FPI omni is unchanged.
- ``mms.vdf_to_e64`` merged a distribution with a single energy table into 64
  duplicated channels at half the time resolution; it is returned unchanged,
  as irfu-matlab ``PDist.e64``.
- ``mms.feeps_remove_bad_data``:

  - used the 2017 bad-eye table for all dates. It now takes the table
    nearest in time, as pyspedas (data from 2018-04-01 12:00 UTC on use the
    2018 table);
  - never removed the ion eyes (6-8) or their bad channels, nor the bad
    lowest channels of eyes without energy calibration, as IDL SPEDAS.

- ``mms.read_feeps_sector_masks_csv`` (and ``mms.feeps_remove_sun``) used the
  2018-10-05 masks for all later data; the mask nearest in time is used, as
  IDL SPEDAS and pyspedas.
- ``mms.feeps_flat_field_corrections``: the eyes with a gain of 0 (MMS2
  top-7 and bottom-7, MMS4 top-7) are NaN; they were zeros, which pulled the
  ion omni down by about 20 %.
- ``mms.feeps_omni``: the channels of an eye whose energy is more than 10 %
  from the omni energy are left out, as IDL SPEDAS and pyspedas.
- ``mms.feeps_spin_avg`` and ``mms.feeps_pad_spinavg``: each spin is
  averaged from its first sample up to the first sample of the next spin
  (the windows were shifted by one sample, as in IDL SPEDAS and pyspedas),
  the partial spins at the ends are kept, a spin without data is NaN (the
  last rows were zeros), and the attributes are kept. ``feeps_spin_avg`` with
  a ``DataArray`` of spin sectors (as ``mms.get_feeps_omni(spin_avg=True)``)
  returned the samples unaveraged; ``feeps_pad_spinavg`` averages on the PAD
  bins (it interpolated onto the bin edges) and failed with NumPy spin
  sectors.
- ``mms.feeps_avg_4sc`` of spin-averaged spectra: the zero rows of the spin
  average counted as data, and ``combined_energies`` raised ``KeyError``.
- ``mms.feeps_sector_spec``: each spin is stamped at its own start (it was
  one row late, with a zero first row), and unsampled sectors are NaN (they
  were 0).
- ``mms.feeps_pitch_angles``: the survey pitch angles are interpolated onto
  the FEEPS times, as pyspedas (B was averaged over the 2.5 s accumulation,
  during which it turns by about 44° in body coordinates); B exactly along an
  eye gives 0° or 180° (it was NaN).
- ``mms.feeps_remove_sunlit_sectors``: the eye-sector pairs are averaged, as
  documented (they were summed), and the pairs without data are left out of
  the quantile. In survey data, the 56 empty sectors of each eye counted as
  zeros, so about 9 % of a survey day was masked at ``outliers_q=0.99``
  (1-3 % now).

Other fixes
^^^^^^^^^^^

- ``solo.read_tnr`` failed on every file with data: it called
  ``scipy.integrate.trapz``, removed in SciPy 1.14 (the known issue of 2.5.0).
- ``mms.reduce`` raised ``KeyError`` on skymaps without
  ``delta_energy_plus``; the default Cartesian grid then extends to the upper
  edge of the speed bins inferred from the channels.
- ``mms.get_eis_allt`` could not read any real EIS file: the variable names
  were wrong since 2020 and for the files of minor version 0, and the energy
  deltas failed in ``assign_coords``. Old (non-reprocessed) files, a species
  missing from the file and an energy table changing in the time interval
  raise ``ValueError``.
- ``mms.psd_moments`` refused the distributions whose ``FIELDNAM`` doesn't
  name the burst or fast rate (e.g. survey skymaps); the rate was only
  logged.
- ``mms.feeps_remove_bad_data``, ``mms.feeps_remove_sun`` and
  ``mms.feeps_pad`` no longer change the caller's data; ``feeps_pad`` works on
  integer counts.
- ``mms.feeps_split_integral_ch`` cut the last column of ``pitch_angle`` (the
  last bottom eye) and dropped the variables other than the eyes and
  ``spinsectnum``; only the eyes are split now.
- ``mms.get_feeps_alleyes`` failed for ``"mask"`` and read the L2 dataset for
  every level.
- ``mms.feeps_active_eyes`` accepts ``datetime.datetime`` and
  ``numpy.datetime64`` time intervals.
- ``mms.feeps_avg_4sc`` accepts tuples and no longer warns on all-NaN times.
- ``mms.feeps_correct_energies`` no longer shares its attributes with the
  input, and raises a clear ``ValueError`` on already split eyes.
- The sun-mask files of 2024-02-02 with a byte order mark are read.
- ``mms.feeps_remove_sunlit_sectors`` and ``mms.feeps_pad`` are 50 to 300
  times faster on long intervals.

Documentation
^^^^^^^^^^^^^

- ``mms.get_feeps_omni`` is documented as a quick look without the energy
  and flat-field corrections; the docstring gives the corrected chain.
- ``mms.feeps_remove_sun``: survey samples, which average 8 sectors, are
  masked only by the sector they are labelled with, as IDL SPEDAS and
  pyspedas.
- The FEEPS examples are updated for these changes.
- New example: ion gyrophase bunching by EMIC waves, reproducing Fig. 1 of
  Li et al. (2022) with ``mms.get_gyrophase_dist``.
- The IP shock example follows irfu-matlab ``Example_MMS_IPshock``: data from
  AWS, the omni-directional ion distribution in the normal incidence frame
  (``mms.vdf_omni`` with ``v_frame``) and the event of 2023-12-17.
- The README, the docs and ``CITATION.cff`` describe pyrfu on its own;
  IRFU-MATLAB stays credited as its origin.

Development
^^^^^^^^^^^

- The pre-commit hook that ran ``pre-commit autoupdate`` on every commit is
  removed (it failed the commits and updated the linters without review);
  black and pylint are updated.
- The CodeQL workflow, which never ran, and its badge are removed.
- The docs build again without warnings (``sphinx-build -W``).

2.5.0 (2026-10-07)
------------------

This release follows a function-by-function review of ``pyrf`` and ``mms``
against irfu-matlab. It fixes many functions that returned wrong values or
failed on every call, and makes MMS data available from AWS without a local
copy. Several fixes change numerical results: see
`Changed behaviour <v2.5 changed_>`_ and
`Fixes that change results <v2.5 fixes_>`_ before updating an analysis.

Requirements
^^^^^^^^^^^^

- Python 3.12 to 3.15. Python 3.10 and 3.11 are no longer supported, following
  PHEP 3.
- NumPy 2.0 or later (the ``<2.4`` upper bound is removed; NumPy 2.5 works).
- ``cdflib`` is no longer used: CDF time conversions use ``pycdfpp`` (now
  ``>=0.9.0``) and NumPy.
- New dependency: ``platformdirs``.

.. _v2.5 changed:

Changed behaviour
^^^^^^^^^^^^^^^^^

These changes can require updating your code.

- ``plot.make_labels``: ``num`` is replaced by ``pref`` and ``suff`` (text
  before and after the letter).
- ``pyrf.c_4_j``: ``b_avg`` is returned in nT, as labelled (it was in T).
- ``pyrf.pvi``: returns the PVI, :math:`|\delta x| / \sqrt{\langle|\delta x|^2\rangle}`
  (Greco et al., 2008), instead of its square.
- ``pyrf.l_shell``: returns L in Earth radii (it was in km).
- ``pyrf.dynamic_press``: takes the density in cm\ :sup:`-3` and the velocity
  in km/s and returns nPa, like the other ``pyrf`` plasma functions (it
  applied SI formulas to the raw values).
- ``pyrf.eb_nrf``: the default flag is ``"a"``, as in irfu-matlab (the old
  default raised an error).
- ``pyrf.find_closest`` returns integer indices, and ``pyrf.corr_deriv``
  returns datetime64 times.
- ``pyrf.wavepolarize_means``: outputs have dimensions ``(time, frequency)``;
  the windows advance by half a window, times are window centres and
  frequencies are those of the FFT bins (as IDL/pyspedas ``wavpol``).
- ``pyrf.psd``: vector and tensor inputs give one spectrum per component, with
  dimensions ``("f", "comp")``.
- ``pyrf.wavelet``: the default highest frequency is the Nyquist frequency (it
  was 100 times higher); a higher ``f_max`` is lowered with a warning.
- ``pyrf.new_xyz``: the output no longer keeps the input's
  ``COORDINATE_SYSTEM``, which made ``cotrans`` treat rotated data as still in
  the old frame. Pass ``coordinate_system`` to set it (``mva`` sets
  ``"lmn"``). ``pyrf.eb_nrf`` also sets ``"lmn"``.
- ``models.igrf`` uses IGRF-14 and the Hapgood (1997) dipole latitude, as
  irfu-matlab. ``pyrf.cotrans`` GSE↔GSM, GSM↔SM and GEO↔MAG change by up to
  0.2°.
- ``models.ion_anisotropy_thresh`` is a wrapper of
  ``pyrf.anisotropy_thresholds``; the proton-cyclotron threshold (and the
  ``plot.ion_brazil_plot_thresh`` curve) is about 6 % lower (coefficient of
  Verscharen et al., 2016).
- ``dispersion.disp_surf_calc``: the ``"(dn_e/n)/(dB/B)"`` key now holds that
  quantity; the one it held before is ``"dn_e/(k E eps0/e)"``. Keys with stray
  spaces still work with a ``FutureWarning``.
- ``dispersion.one_fluid_dispersion``: the branches are sorted by frequency,
  and the default wavenumber range scales with :math:`V_A / \Omega_p` (it was
  fixed).
- ``plot.add_position``: the labels are in Earth radii with an R row, as
  irfu-matlab (``units="km"`` keeps km).
- ``mms.remove_edist_background``: ``n_art`` defaults to ``None`` (the scaling
  factor from the moments file); ``n_art=0`` now removes no photoelectrons.
- ``mms.db_init`` saves the configuration in the user configuration directory
  (``pyrfu.mms.MMS_CFG_PATH``) instead of inside the package, and the SDC
  credentials in the system keyring. The existing configuration is copied the
  first time. Only the settings given change (each call used to reset the
  others to their defaults, e.g. the SDC rights to public); ``reset=True``
  restores the defaults. The credentials are stored only when both
  ``sdc_username`` and ``sdc_password`` are given (a placeholder
  "username"/"password" was stored otherwise).
- ``solo.db_init`` and ``maven.db_init`` also save their data path in the user
  configuration directory (``solo_config.json``, ``maven_config.json``)
  instead of the package ``config.json``. The package files no longer hold a
  local path: set yours again with ``db_init`` after updating.
- pyrfu logs to its own ``"pyrfu"`` logger and no longer configures the root
  logger or redirects all warnings at import. Silence it with
  ``logging.getLogger("pyrfu").setLevel(logging.WARNING)``.
- ``mms.get_data`` and ``mms.tokenize``: a variable name made of valid parts
  but not supported (not in ``mms_keys.json``, e.g. ``tsi_fpi_brst_l2``)
  raises ``ValueError`` (it was a bare ``KeyError``).
- ``mms.load_ancillary`` supports ``defatt``, ``defeph`` and ``defq`` and
  raises ``ValueError`` for the predicted products, which were documented but
  raised ``KeyError``; no file in the interval raises ``FileNotFoundError``.
- ``mms.psd_moments``: ``energy_range`` now restricts the integration (it was
  ignored). ``en_channels`` is documented as it works: 0-based
  ``[start, stop)`` indices, unlike irfu-matlab's 1-based ``[min max]``.
- ``mms.get_pitch_angle_dist``: each time step keeps its energy table (the
  energies were the mean of the first two time steps, mislabelling the
  alternating tables of early burst data).
- Invalid inputs raise ``ValueError``, ``TypeError`` or
  ``FileNotFoundError`` instead of ``AssertionError`` in many functions.

Deprecations
^^^^^^^^^^^^

- ``mms.vdf_reduce`` (use ``mms.reduce``) and ``mms.vdf_frame_transformation``
  (to be replaced with the EIS rework) raise a ``FutureWarning``; their known
  issues are listed in their docstrings.
- ``mms.load_brst_segments``: ``data_path`` and ``download`` are deprecated;
  the segments are read from the MMS SDC burst segment service.
- ``dispersion.disp_surf_calc``: keys with stray spaces will be removed in 3.0.

New features
^^^^^^^^^^^^

- MMS data from AWS: ``mms.db_init(default="aws")`` reads the public MMS
  archive on NASA HelioCloud, without AWS credentials. ``source`` arguments
  (``"local"``, ``"sdc"``, ``"aws"``) are added to ``mms.db_get_variable``,
  ``mms.get_feeps_alleyes``, ``mms.get_feeps_omni``, ``mms.hpca_pad`` and
  ``mms.remove_edist_background``.
- ``pyrfu.constants`` with the Earth radius ``R_E`` = 6371.2 km, now used
  throughout the package.
- ``pyrf.histogram2d``: ``scale`` for lin-lin, log-lin, lin-log and log-log
  histograms.
- ``pyrf.iplasma_calc``: ``b_0``, ``n_i``, ``t_e`` and ``t_i`` arguments,
  asking only for the missing ones.
- ``pyrf.anisotropy_thresholds``: 10\ :sup:`-3` and 10\ :sup:`-4` growth
  rates.
- ``mms.average_vdf``: ``n_pts=None`` averages the whole interval.
- ``mms.probe_align_times`` is fully ported, and ``mms.whistler_b2e`` also
  takes spectrograms.
- ``plot.plot_spectr`` and ``pyrf.ts_spectr``: spectrograms with
  time-varying energies; ``plot.colorbar``: ``width``.
- ``mms.psd_moments``: time-dependent ``energy_range``, as an ``(n_t, 2)``
  array or a ``DataArray`` resampled to the distribution times.
- ``mms.get_pitch_angle_dist``: ``meanorsum="sum_weighted"`` (solid-angle
  weighted mean, as irfu-matlab), which was documented but rejected.
- ``mms.get_data``: ``r_gse_mec_brst_l2``; the docstring lists all the keys.
- ``dispersion.one_fluid_dispersion``: ``k_vec``; ``mms.lh_wave_analysis``:
  ``vmax``; ``plot.add_position``: ``units``.

.. _v2.5 fixes:

Fixes that change results
^^^^^^^^^^^^^^^^^^^^^^^^^

Each of these returned wrong values before.

*Fields, waves and filtering*

- ``pyrf.resample``: averaging windows as irfu-matlab, ``thresh`` (always
  failed), sampling frequency from the median step, and numeric time axes.
- ``pyrf.vht``: error estimate (about 2.4 times too small) and bias from gaps.
- ``pyrf.poynting_flux``: the integral mixed the components.
- ``pyrf.filt``: high-order elliptic filters were unstable; high-pass filters.
- ``pyrf.wavelet``: with linear spacing, the frequencies ignored the requested
  range (``f=[1, 10]`` gave 1 to 64 Hz); they are now ``df``, ``2 df``, ...
  up to the highest frequency of ``f``, as irfu-matlab.
- ``pyrf.ebsp``, ``pyrf.compress_cwt`` (NaN averages, off-centre blocks),
  ``pyrf.movmean`` (NaNs spread to later samples), ``pyrf.mean_field``
  (overflow above 65535 samples), ``pyrf.mean`` (dipole sign per sample).

*Multi-spacecraft*

- ``pyrf.c_4_v``: transposed separation matrix (and it raised for every
  input).
- ``pyrf.nanavg_4sc`` averaged NaNs as zeros.
- ``pyrf.cross``, ``pyrf.convert_fac`` and ``pyrf.vht`` paired samples by
  index on offset time grids.

*Coordinates and time*

- ``pyrf.cotrans``: upper-case flags, µs/ms time coordinates (rotations of
  1970), and ``hapgood=False`` sidereal time from UT (0.29°).
- ``pyrf.mva``: ``"MVAR"`` ran the ``"td"`` analysis, and ``"<bn>=0"`` gave
  left-handed frames.
- ``mms.rotate_tensor``: GSE/GSM spin axis converted to radians twice.
- ``mms.dsl2gse``/``mms.dsl2gsm``: spin axes given as vectors are normalised.
- ``pyrf.calc_fs`` (µs/ms times), ``pyrf.unix2datetime64`` (truncation), and
  ``pyrf.ttns2datetime64`` across leap seconds.

*Plasma parameters and models*

- ``pyrf.plasma_beta`` was 10\ :sup:`9` too large.
- ``pyrf.calc_ag``: det P and det G assumed P22 = P33.
- ``pyrf.anisotropy_thresholds`` wrote NaN into the shared beta array.
- ``pyrf.iplasma_calc``: Te default and collision frequency.
- ``pyrf.estimate``: cylinder capacitance about 2 times too low.
- ``lp.thermal_current``: ``"Sphere"`` (not lower case) gave the cylinder
  current, up to 25 % different.
- ``models.magnetopause_normal``: distance and normal for z ≠ 0 and x < 0,
  and the bow-shock normal for z = 0.
- ``pyrf.shock_normal`` (model parameters, angle folding) and
  ``pyrf.shock_parameters`` (gyroradius 1000 times too small).
- ``pyrf.get_omni_data`` kept only the rows at the interval endpoints.
- ``dispersion.disp_surf_calc``: group velocity up to 34 times too small and
  ``E_part/E_field``; ``dispersion.one_fluid_dispersion`` lost branches.

*MMS particles*

- ``mms.psd_moments``: the speed widths of the energy channels now subtract
  the spacecraft potential from the channel edges, as irfu-matlab: electron
  densities increase by 4-20 % for large potentials on FPI data (cold
  electrons were 10-30 % low at 20 eV and 5-10 V); ion densities stay within
  0.5 % of the FPI moments. Also the Pxz and Pyz kernels, the energy-table and
  ``partial_moments`` checks, and the ``delta_phi``/``delta_theta``
  attributes, used in degrees as radians (nothing in pyrfu sets them yet).
- ``mms.reduce``: Monte-Carlo speed bias (n, V and T 6-12 % low) and speed
  bin widths.
- ``mms.psd_rebin`` (and ``mms.vdf_to_e64``, ``mms.vdf_projection`` and
  ``mms.reduce`` on burst data with alternating energy tables): when the
  azimuth labels restart between the two samples of a pair (20 % of DIS and
  5 % of DES pairs in 2015), the two energy tables at an azimuth came from
  directions 31° apart (20° in irfu-matlab, which also shifts the wrong way);
  also the time-step overflow (half a sample early), the empty last sample and
  the energy-table order.
- ``mms.vdf_projection``: rebinned angles in degrees used as radians, and phi
  from the wrong times.
- ``mms.hpca_pad``: sample pairing and directions.
- ``mms.remove_edist_background`` (parity 1 model, spin-phase alignment),
  ``mms.remove_imoms_background`` (dynamic pressure units; samples with a
  negative corrected density are NaN) and
  ``mms.eis_moments`` (P and T 1.5 times too large).
- ``mms.calculate_epsilon``: channels straddling the spacecraft potential.
- ``mms.make_model_vdf``: NaN at every point when the bulk velocity is along
  B (or zero), or when B is exactly along x (through ``mms.rotate_tensor``,
  which also gave NaN for a ``"rot"`` vector along y); ``mms.calculate_epsilon``
  was then 0. Channels below the spacecraft potential stay NaN, now
  documented (irfu-matlab gives f(v=0)); they have no weight in
  ``calculate_epsilon`` or moments.
- ``mms.average_vdf`` (window length) and ``mms.vdf_to_e64`` (energy widths).
- ``pyrf.int_sph_dist``: NaN values gave NaN bins (an all-zero projection with
  ``weight="lin"`` or ``"log"``), and the log weighting left values below
  10\ :sup:`-16` (SI units) without Monte-Carlo particles.

*Data access*

- ``mms.get_data``: ``vel_gsm_mec_srvy_l2`` and ``vel_gsm_mec_brst_l2``
  returned the GSE velocity.
- ``mms.list_files_aws`` always raised; ``mms.list_files`` returned several
  versions of a file.
- ``mms.get_ts``: dropped the 4th column of every (N, 4) variable (MEC
  quaternions) and gave NaT times for single records.
- ``mms.get_dist``: files without records.
- ``mms.load_ancillary``: the last sample of every DEFEPH file was dropped
  (only DEFATT files end with a ``DATA_STOP`` footer).
- ``mms.get_data`` failed for the whole interval when a file had no records
  for a variable with a time-varying table (FPI omnidirectional spectra), or
  had exactly 4 records.
- The SDC session sent the SITL username and password with every public
  request; they are now only read and sent for the SITL access.
- SDC downloads have timeouts, check the HTTP status and no longer leave
  temporary files; the SDC login happens once per session and retries on
  rate limiting and server errors; ``mms.db_init`` changes apply without
  restarting Python.

*Plots*

- ``plot.pl_scatter_matrix`` paired the samples by index when the two time
  series have different time grids; they are now paired in time, as for the
  histograms.

Other fixes
^^^^^^^^^^^

- Functions that failed on every call now work: ``pyrf.wavepolarize_means``,
  ``pyrf.waverage``, ``pyrf.corr_deriv``, ``pyrf.find_closest``,
  ``pyrf.remove_repeated_points``, ``pyrf.match_phibe_dir``,
  ``pyrf.match_phibe_v``, ``pyrf.eb_nrf``, ``mms.correct_edp_probe_timing``,
  ``mms.probe_align_times``, ``mms.whistler_b2e``, ``mms.lh_wave_analysis``,
  ``mms.load_brst_segments``, ``mms.feeps_flat_field_corrections``,
  ``pyrf.brazil``, ``plot.mms_pl_config``, ``plot.plot_clines``,
  ``plot.plot_ang_ang`` and ``plot.pl_scatter_matrix`` with ``pdf=True``.
- Functions that failed on common inputs:

  - ``mms.psd_moments`` on every ``mms.get_dist`` output (also after
    ``pyrf.time_clip`` or ``mms.dist_append``), on energy tables with fewer
    than 32 channels (``mms.vdf_elim`` output), and without
    ``delta_energy`` attributes;
  - ``pyrf.histogram2d`` with a NumPy ``bins=[nx, ny]``, and constant data
    (zero-width bins); it raises a clear ``ValueError`` when no sample is
    left;
  - ``pyrf.shock_normal`` with lists, ``pyrf.nanavg_4sc`` with skymaps
    (``Dataset``), ``pyrf.filt`` with NumPy scalar cut-offs and orders, and
    ``pyrf.gse2gsm`` with upper-case flags;
  - ``mms.def2psd``, ``mms.dpf2psd``, ``mms.psd2def`` and ``mms.psd2dpf`` on
    one time step, spectra with (time, energy) energies and pitch-angle
    distributions; the species are no longer case-sensitive and accept the
    singular (``"electron"``);
  - ``mms.vdf_elim`` on one time step, and its energy widths are now clipped
    with the energies;
  - ``mms.get_pitch_angle_dist`` and ``mms.vdf_omni`` with 1-D azimuths or one
    time step; the ``vdf_omni`` output for alternating energy tables now keeps
    the units and species, so that the unit conversions work on it;
  - ``lp.photo_current`` with upper-case materials (``"TiN"``) and its listing
    of the materials.

- ``pyrfu.solo`` is available after ``import pyrfu``.
- Memory: ``mms.psd_moments`` (burst speed widths of size n\ :sub:`t`\ :sup:`2`,
  1 GB for 2000 samples), ``mms.make_model_vdf`` and
  ``mms.get_pitch_angle_dist`` no longer tile 4-D arrays.
- The caller's data is no longer modified by ``pyrf.cotrans`` (a same-frame
  transformation returned the input), ``pyrf.shock_normal``, ``pyrf.edb``,
  ``pyrf.vht``,
  ``pyrf.ts_scalar``, ``pyrf.ts_vec_xyz``, ``mms.fft_bandpass``,
  ``mms.estimate_phase_speed``, ``mms.remove_idist_background``,
  ``mms.dist_append``, ``mms.vdf_to_e64`` and
  ``mms.feeps_flat_field_corrections``.
- ``import pyrfu`` no longer imports ``geopack``, which printed
  "Load IGRF coefficients ..." and queried NOAA at every import.
- ``plot.use_pyrfu_style(usetex=True)`` now renders text with LaTeX.
- ``pyrf.e_vxb``: the units are "mV/m" (they were labelled "mV/s").
- The wheel contains only ``pyrfu`` (it also shipped the documentation
  sources as a top-level ``docs`` package).

Documentation
^^^^^^^^^^^^^

- Topic-organised API reference (the former ``dev/`` pages redirect to it), a
  new landing page, and a build without warnings (now checked in CI).
- New examples: MMS data access (local, SDC and AWS, and downloads), time
  series, four-spacecraft methods, and minimum variance and de
  Hoffmann-Teller analysis.
- Explicit titles and a description for every example. The images of the
  HPCA and FEEPS four-spacecraft examples show again, and the polarization
  analysis example runs again.

Development
^^^^^^^^^^^

- The test suite runs offline (about 40 s): the SDC tests use a fake
  session, and one real query of the public SDC runs with
  ``PYRFU_NETWORK_TESTS=1``.

Known issues
^^^^^^^^^^^^

- ``solo.read_tnr`` fails on every file with data: it calls
  ``scipy.integrate.trapz``, which was removed in SciPy 1.14 (the minimum
  supported version). Fixed in 2.5.1.
