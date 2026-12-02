#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Local imports
from pyrfu._core.deprecation import deprecated_alias

from .feeps_pad_spin_avg import feeps_pad_spin_avg

# Former name of feeps_pad_spin_avg, deprecated since 2.6.6
feeps_pad_spinavg = deprecated_alias(
    feeps_pad_spin_avg, "feeps_pad_spinavg", "2.6.6", "3.0.0"
)
