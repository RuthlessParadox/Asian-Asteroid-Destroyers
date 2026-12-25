from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from .weight_codec import get_clean_weight_string

if TYPE_CHECKING:
    from typing import Callable


def clear_dynamic_namespace_cache(
    cache: dict[tuple[float, ...], type[object]],
    prefix: str,
    *,
    on_clear: Callable[[], None] | None = None,
) -> None:
    main_module = sys.modules.get("__main__")

    if main_module is not None:
        for weight_key in list(cache.keys()):
            clean_weight_string = get_clean_weight_string(weight_key)
            class_name = f"{prefix}{clean_weight_string}"
            if hasattr(main_module, class_name):
                delattr(main_module, class_name)

    cache.clear()

    if on_clear is not None:
        on_clear()
