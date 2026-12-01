#!/usr/bin/env python
# -*- coding: utf-8 -*-

r"""Coordinate systems of the inputs of the routines that combine vectors or
tensors: the same for all the inputs that say which (COORDINATE_SYSTEM)."""

# The despun spacecraft frames, a few tenths of a degree apart, taken as one
_DESPUN = ("dsl", "dmpa", "dbcs")


def _frame_code(frame):
    r"""Code of a coordinate system: the lower-case label before ">" (the MMS
    labels, e.g. "GSE>Geocentric Solar Ecliptic", as cotrans), "despun" for
    the despun spacecraft frames."""

    code = str(frame).lower().split(">", maxsplit=1)[0].strip()

    if code in _DESPUN:
        return "despun"

    return code


def _check_frames(inps):
    r"""Common coordinate system of the inputs, {name: time series or list of
    time series (e.g. of the four spacecraft)}: ValueError if two differ,
    else the label of the first one that has a COORDINATE_SYSTEM, None if
    none has (the inputs without it are not checked)."""

    labelled = []

    for name, inp in inps.items():
        if isinstance(inp, (list, tuple)):
            items = [(f"{name}[{i}]", item) for i, item in enumerate(inp)]
        else:
            items = [(name, inp)]

        for item_name, item in items:
            frame = getattr(item, "attrs", {}).get("COORDINATE_SYSTEM")

            if frame:
                labelled.append((item_name, str(frame)))

    for item_name, frame in labelled[1:]:
        if _frame_code(frame) != _frame_code(labelled[0][1]):
            raise ValueError(
                f"{labelled[0][0]} ({labelled[0][1]}) and {item_name} ({frame}) "
                "must be in the same coordinate system"
            )

    if labelled:
        out = labelled[0][1]
    else:
        out = None

    return out


def _frame_attrs(frame):
    r"""Attributes of an output in the coordinate system frame:
    {"COORDINATE_SYSTEM": frame}, empty for None."""

    if frame is None:
        return {}

    return {"COORDINATE_SYSTEM": frame}


def _check_frame_is(inp, codes, name):
    r"""ValueError if inp has a COORDINATE_SYSTEM whose code (_frame_code) is
    not one of codes, e.g. a transformation from DSL applied to GSE data; no
    check without it."""

    frame = getattr(inp, "attrs", {}).get("COORDINATE_SYSTEM")

    if frame and _frame_code(frame) not in codes:
        raise ValueError(
            f"{name} must be in {' or '.join(codes)} coordinates, not {frame}"
        )
