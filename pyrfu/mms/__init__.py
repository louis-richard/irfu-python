#!/usr/bin/env python
# -*- coding: utf-8 -*-

from pyrfu.mms._internal.cache import cache_info, clear_cache

from .calculate_epsilon import calculate_epsilon
from .copy_files import copy_files
from .copy_files_ancillary import copy_files_ancillary
from .correct_edp_probe_timing import correct_edp_probe_timing
from .db_get_ts import db_get_ts
from .db_get_variable import db_get_variable
from .db_init import _mms_cfg_path, db_init
from .def2psd import def2psd
from .dft_time_shift import dft_time_shift
from .download_ancillary import download_ancillary
from .download_data import download_data
from .dpf2psd import dpf2psd
from .dsl2gse import dsl2gse
from .dsl2gsm import dsl2gsm
from .edi_amb_pad import edi_amb_pad
from .eis_ang_ang import eis_ang_ang
from .eis_combine_proton_pad import eis_combine_proton_pad
from .eis_combine_proton_skymap import eis_combine_proton_skymap
from .eis_combine_proton_spec import eis_combine_proton_spec
from .eis_moments import eis_moments
from .eis_omni import eis_omni
from .eis_pad import eis_pad
from .eis_pad_combine_sc import eis_pad_combine_sc
from .eis_pad_spin_avg import eis_pad_spin_avg
from .eis_pad_spinavg import eis_pad_spinavg
from .eis_proton_correction import eis_proton_correction
from .eis_skymap import eis_skymap
from .eis_skymap_combine_sc import eis_skymap_combine_sc
from .eis_spec_combine_sc import eis_spec_combine_sc
from .eis_spin_avg import eis_spin_avg
from .estimate_phase_speed import estimate_phase_speed
from .feeps_active_eyes import feeps_active_eyes
from .feeps_avg_4sc import feeps_avg_4sc
from .feeps_correct_energies import feeps_correct_energies
from .feeps_corrections import feeps_corrections
from .feeps_energy_table import feeps_energy_table
from .feeps_flat_field_corrections import feeps_flat_field_corrections
from .feeps_omni import feeps_omni
from .feeps_pad import feeps_pad
from .feeps_pad_spin_avg import feeps_pad_spin_avg
from .feeps_pad_spinavg import feeps_pad_spinavg
from .feeps_pitch_angles import feeps_pitch_angles
from .feeps_remove_bad_data import feeps_remove_bad_data
from .feeps_remove_sun import feeps_remove_sun
from .feeps_remove_sunlit_sectors import feeps_remove_sunlit_sectors
from .feeps_sector_spec import feeps_sector_spec
from .feeps_skymap import feeps_skymap
from .feeps_spin_avg import feeps_spin_avg
from .feeps_split_integral_ch import feeps_split_integral_ch
from .fft_bandpass import fft_bandpass
from .fk_power_spectrum import fk_power_spectrum
from .fk_power_spectrum_4sc import fk_power_spectrum_4sc
from .fk_power_spectrum_e80 import fk_power_spectrum_e80
from .get_data import get_data
from .get_dist import get_dist
from .get_eis_allt import get_eis_allt
from .get_feeps_alleyes import get_feeps_alleyes
from .get_feeps_omni import get_feeps_omni
from .get_gyrophase_dist import get_gyrophase_dist
from .get_hpca_dist import get_hpca_dist
from .get_pitch_angle_dist import get_pitch_angle_dist
from .get_ts import get_ts
from .get_variable import get_variable
from .hires_moments import hires_moments
from .hpca_calc_anodes import hpca_calc_anodes
from .hpca_energies import hpca_energies
from .hpca_pad import hpca_pad
from .hpca_skymap import hpca_skymap
from .hpca_spin_sum import hpca_spin_sum
from .lh_wave_analysis import lh_wave_analysis
from .list_files import list_files
from .list_files_ancillary import list_files_ancillary
from .list_files_ancillary_sdc import list_files_ancillary_sdc
from .list_files_aws import list_files_aws
from .list_files_sdc import list_files_sdc
from .load_ancillary import load_ancillary
from .load_brst_segments import load_brst_segments
from .make_model_kappa import make_model_kappa
from .make_model_vdf import make_model_vdf
from .mms4_displacement import mms4_displacement
from .pad_diffusion import pad_diffusion
from .pad_palim import pad_palim
from .probe_align_times import probe_align_times
from .probe_fields import probe_fields
from .psd2def import psd2def
from .psd2dpf import psd2dpf
from .psd_anisotropy import psd_anisotropy
from .psd_moments import psd_moments
from .psd_moments_err import psd_moments_err
from .psd_rebin import psd_rebin
from .read_feeps_sector_masks_csv import read_feeps_sector_masks_csv
from .reduce import reduce
from .remove_edist_background import remove_edist_background
from .remove_idist_background import remove_idist_background
from .remove_imoms_background import remove_imoms_background
from .rotate_tensor import rotate_tensor
from .scpot2ne import scpot2ne
from .spectr_to_dataset import spectr_to_dataset
from .tokenize import tokenize
from .vdf_convert import vdf_convert
from .vdf_counts import vdf_counts
from .vdf_cuts import vdf_cuts
from .vdf_d3v import vdf_d3v
from .vdf_einterp import vdf_einterp
from .vdf_elim import vdf_elim
from .vdf_error import vdf_error
from .vdf_find_low_counts import vdf_find_low_counts
from .vdf_flux import vdf_flux
from .vdf_hires import vdf_hires
from .vdf_macroparticles import vdf_macroparticles
from .vdf_mask import vdf_mask
from .vdf_movmean import vdf_movmean
from .vdf_omni import vdf_omni
from .vdf_one_count import vdf_one_count
from .vdf_partial_density import vdf_partial_density
from .vdf_projection import vdf_projection
from .vdf_rebin import vdf_rebin
from .vdf_reduce import vdf_frame_transformation, vdf_reduce
from .vdf_remove_noise import vdf_remove_noise
from .vdf_shift import vdf_shift
from .vdf_solid_angle import vdf_solid_angle
from .vdf_spectr import vdf_spectr
from .vdf_to_e64 import vdf_to_e64
from .vdf_velocity import vdf_velocity
from .whistler_b2e import whistler_b2e

__all__ = [
    "cache_info",
    "calculate_epsilon",
    "clear_cache",
    "copy_files",
    "copy_files_ancillary",
    "correct_edp_probe_timing",
    "db_get_ts",
    "db_get_variable",
    "db_init",
    "def2psd",
    "dft_time_shift",
    "download_ancillary",
    "download_data",
    "dpf2psd",
    "dsl2gse",
    "dsl2gsm",
    "edi_amb_pad",
    "eis_ang_ang",
    "eis_combine_proton_pad",
    "eis_combine_proton_skymap",
    "eis_combine_proton_spec",
    "eis_moments",
    "eis_omni",
    "eis_pad",
    "eis_pad_combine_sc",
    "eis_pad_spin_avg",
    "eis_pad_spinavg",
    "eis_proton_correction",
    "eis_skymap",
    "eis_skymap_combine_sc",
    "eis_spec_combine_sc",
    "eis_spin_avg",
    "estimate_phase_speed",
    "feeps_active_eyes",
    "feeps_avg_4sc",
    "feeps_correct_energies",
    "feeps_corrections",
    "feeps_energy_table",
    "feeps_flat_field_corrections",
    "feeps_omni",
    "feeps_pad",
    "feeps_pad_spin_avg",
    "feeps_pad_spinavg",
    "feeps_pitch_angles",
    "feeps_remove_bad_data",
    "feeps_remove_sun",
    "feeps_remove_sunlit_sectors",
    "feeps_sector_spec",
    "feeps_skymap",
    "feeps_spin_avg",
    "feeps_split_integral_ch",
    "fft_bandpass",
    "fk_power_spectrum",
    "fk_power_spectrum_4sc",
    "fk_power_spectrum_e80",
    "get_data",
    "get_dist",
    "get_eis_allt",
    "get_feeps_alleyes",
    "get_feeps_omni",
    "get_gyrophase_dist",
    "get_hpca_dist",
    "get_pitch_angle_dist",
    "get_ts",
    "get_variable",
    "hires_moments",
    "hpca_calc_anodes",
    "hpca_energies",
    "hpca_pad",
    "hpca_skymap",
    "hpca_spin_sum",
    "lh_wave_analysis",
    "list_files",
    "list_files_ancillary",
    "list_files_ancillary_sdc",
    "list_files_aws",
    "list_files_sdc",
    "load_ancillary",
    "load_brst_segments",
    "make_model_kappa",
    "make_model_vdf",
    "mms4_displacement",
    "MMS_CFG_PATH",  # pylint: disable=undefined-all-variable
    "pad_diffusion",
    "pad_palim",
    "probe_align_times",
    "probe_fields",
    "psd2def",
    "psd2dpf",
    "psd_anisotropy",
    "psd_moments",
    "psd_moments_err",
    "psd_rebin",
    "read_feeps_sector_masks_csv",
    "reduce",
    "remove_edist_background",
    "remove_idist_background",
    "remove_imoms_background",
    "rotate_tensor",
    "scpot2ne",
    "spectr_to_dataset",
    "tokenize",
    "vdf_convert",
    "vdf_counts",
    "vdf_cuts",
    "vdf_d3v",
    "vdf_einterp",
    "vdf_elim",
    "vdf_error",
    "vdf_find_low_counts",
    "vdf_flux",
    "vdf_frame_transformation",
    "vdf_hires",
    "vdf_macroparticles",
    "vdf_mask",
    "vdf_movmean",
    "vdf_omni",
    "vdf_one_count",
    "vdf_partial_density",
    "vdf_projection",
    "vdf_rebin",
    "vdf_reduce",
    "vdf_remove_noise",
    "vdf_shift",
    "vdf_solid_angle",
    "vdf_spectr",
    "vdf_to_e64",
    "vdf_velocity",
    "whistler_b2e",
]


def __getattr__(name):
    # MMS_CFG_PATH computed on first use (PEP 562), as in pyrfu.mms.db_init,
    # so that import pyrfu does not create the user configuration file
    if name == "MMS_CFG_PATH":
        return _mms_cfg_path()

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
