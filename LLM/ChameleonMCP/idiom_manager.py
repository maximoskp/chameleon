"""Lazy-loading and cached access to trusted idiom pickle files."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path
from threading import RLock
from typing import Any

from .idiom_registry import (
    IDIOM_DATA_DIR,
    IDIOM_REGISTRY,
    idiom_path,
)
# if __package__:
#     from .idiom_registry import IDIOM_DATA_DIR, IDIOM_REGISTRY, idiom_path
# else:
#     PROJECT_ROOT = Path(__file__).resolve().parent
#     if str(PROJECT_ROOT) not in sys.path:
#         sys.path.insert(0, str(PROJECT_ROOT))
#     from LLM.ChameleonMCP.idiom_registry import IDIOM_DATA_DIR, IDIOM_REGISTRY, idiom_path


class IdiomManager:
    def __init__(self, registry=None):
        self.registry = registry or IDIOM_REGISTRY
        self._cache: dict[str, Any] = {}
        self._lock = RLock()

    def list_idioms(self, check_files: bool = False) -> list[dict[str, Any]]:
        result = []
        for name, metadata in self.registry.items():
            path = IDIOM_DATA_DIR / metadata["filename"]
            item = {
                "name": name,
                "description": metadata["description"],
                "kind": metadata.get("kind"),
            }
            if check_files:
                item["available_on_disk"] = path.is_file()
            result.append(item)
        return result

    def get_idiom(self, idiom_name: str):
        if idiom_name not in self.registry:
            choices = ", ".join(self.registry)
            raise ValueError(f"Unknown idiom '{idiom_name}'. Available idioms: {choices}")
        with self._lock:
            if idiom_name in self._cache:
                return self._cache[idiom_name]
            path = idiom_path(idiom_name)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Pickle for '{idiom_name}' was not found: {path}. "
                    "Place the file in trained_idioms/ or set IDIOM_DATA_DIR."
                )
            # Security: only load pickle files created by/trusted by the project owner.
            with path.open("rb") as f:
                idiom = pickle.load(f)
            self._cache[idiom_name] = idiom
            return idiom

    def clear_cache(self):
        with self._lock:
            self._cache.clear()

    def is_loaded(self, idiom_name: str) -> bool:
        return idiom_name in self._cache
