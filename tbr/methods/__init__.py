"""Box-refinement methods. Each: (box, image_height, **params) -> box. None read GT."""
from collections.abc import Callable
from itertools import product

from ..config import CFG, Box
from .adaptive import adaptive
from .fixed import asymmetric, original, symmetric

Method = Callable[..., Box]
METHODS: dict[str, Method] = {
    "original": original, "symmetric": symmetric,
    "asymmetric": asymmetric, "adaptive": adaptive,
}


def param_grid(name: str) -> list[dict[str, float]]:
    """All parameter settings swept for a method."""
    r = CFG.pad_ratios
    return {
        "original": [{}],
        "symmetric": [{"r": x} for x in r],
        "asymmetric": [{"rt": a, "rb": b} for a, b in product(r, r)],
        "adaptive": [{"alpha": a} for a in CFG.alphas],
    }[name]
