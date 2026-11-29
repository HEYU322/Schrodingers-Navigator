"""Opt-in debug output for the FlashWorld dream pipeline."""

import os


DREAM_VERBOSE_ENV = "INSTRUCTNAV_DREAM_VERBOSE"
_TRUTHY_VALUES = {"1", "true", "yes", "on"}


def dream_verbose_enabled():
    return os.getenv(DREAM_VERBOSE_ENV, "").strip().lower() in _TRUTHY_VALUES


def dream_debug_print(*args, **kwargs):
    """Print only when INSTRUCTNAV_DREAM_VERBOSE is enabled."""
    if dream_verbose_enabled():
        print(*args, **kwargs)
