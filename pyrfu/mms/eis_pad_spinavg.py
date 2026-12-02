#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Local imports
from pyrfu._core.deprecation import deprecated_alias

from .eis_pad_spin_avg import eis_pad_spin_avg

# Former name of eis_pad_spin_avg, deprecated since 2.6.6
eis_pad_spinavg = deprecated_alias(
    eis_pad_spin_avg, "eis_pad_spinavg", "2.6.6", "3.0.0"
)
