"""Neural network potential generation workflow toolkit."""

__version__ = "0.5.0.dev0"
__all__ = ["ELEMENT_ORDER", "SCHEMA_VERSION", "__version__"]


def __getattr__(name):
    # Keep version and installation diagnostics independent of site settings.
    if name in {"ELEMENT_ORDER", "SCHEMA_VERSION"}:
        from . import config

        return getattr(config, name)
    raise AttributeError(name)
