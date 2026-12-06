from app.engines.contyer_3d import Contyer3DAdapter
from app.engines.manimater_2d import Manimater2DAdapter

_REGISTRY: dict[str, object] = {}


def register(engine: str, adapter: object) -> None:
    _REGISTRY[engine] = adapter


def get_engine(engine: str) -> object:
    if engine not in _REGISTRY:
        raise ValueError(f"Unknown engine: {engine}")
    return _REGISTRY[engine]


# Auto-register built-in adapters.
register("3d_contyer", Contyer3DAdapter())
register("2d_math", Manimater2DAdapter())

__all__ = ["register", "get_engine"]
