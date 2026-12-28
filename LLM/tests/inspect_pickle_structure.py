"""Print the attribute names needed to adapt the MCP to the real pickle schema.

This intentionally avoids printing full objects or dumping the pickle contents.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from LLM.ChameleonMCP.idiom_manager import IdiomManager


def names(obj):
    try:
        return sorted(vars(obj).keys())
    except TypeError:
        return [name for name in dir(obj) if not name.startswith("_")]


def main():
    manager = IdiomManager()
    for entry in manager.list_idioms(check_files=True):
        name = entry["name"]
        print(f"\n### {name}")
        if not entry["available_on_disk"]:
            print("MISSING:", name)
            continue
        idiom = manager.get_idiom(name)
        print("idiom attributes:", names(idiom))
        print("idiom.name:", getattr(idiom, "name", None))
        modes = getattr(idiom, "modes", {})
        for mode_key, mode in (modes.items() if hasattr(modes, "items") else enumerate(modes)):
            print(f"  mode key={mode_key!r}; attributes={names(mode)}")
            gct_info = getattr(mode, "gct_info", None)
            if gct_info is not None:
                print("    gct_info attributes:", names(gct_info))
                labels = getattr(gct_info, "gcts_labels", [])
                print("    number of GCT labels:", len(labels))
                print("    first GCT label:", labels[0] if len(labels) else None)
                matrix = getattr(gct_info, "gcts_markov", None)
                print("    Markov shape:", getattr(matrix, "shape", None))


if __name__ == "__main__":
    main()
