"""Stable public entry points, loaded lazily to keep debug utilities lightweight."""

__all__ = ["DreamPipeline", "DreamResult"]


def __getattr__(name):
    if name in __all__:
        from dream_utils.dreamer import DreamPipeline, DreamResult
        return {"DreamPipeline": DreamPipeline, "DreamResult": DreamResult}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
