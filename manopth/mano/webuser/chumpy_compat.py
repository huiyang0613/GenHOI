"""Compatibility helpers for importing chumpy with newer NumPy versions."""

import builtins

import numpy as np


def patch_numpy_aliases():
    aliases = {
        "bool": builtins.bool,
        "int": builtins.int,
        "float": builtins.float,
        "complex": builtins.complex,
        "object": builtins.object,
        "unicode": builtins.str,
        "str": builtins.str,
    }
    for name, value in aliases.items():
        if name not in np.__dict__:
            setattr(np, name, value)
