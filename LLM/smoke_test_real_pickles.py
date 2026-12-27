"""Check that the four configured pickle files can be loaded and inspected.

Run from the project directory after copying the pickle files into trained_idioms/.
"""
from idiom_manager import IdiomManager
from idiom_operations import list_modes, get_mode_info


def main():
    manager = IdiomManager()
    failed = False
    for entry in manager.list_idioms(check_files=True):
        name = entry["name"]
        print(f"\n=== {name} ===")
        if not entry["available_on_disk"]:
            print("MISSING PICKLE")
            failed = True
            continue
        try:
            idiom = manager.get_idiom(name)
            modes = list_modes(idiom)
            print(f"Loaded: {getattr(idiom, 'name', name)}")
            print(f"Modes: {len(modes)}")
            for mode in modes:
                print(f"  {mode['mode_name']}: {mode['chord_count']} chords; "
                      f"pitches={mode['mode_pitches']}")
                get_mode_info(idiom, mode["mode_name"])
        except Exception as exc:
            print(f"ERROR: {type(exc).__name__}: {exc}")
            failed = True
    if failed:
        raise SystemExit("One or more idioms failed the smoke test.")
    print("\nAll configured idioms loaded and basic mode inspection passed.")


if __name__ == "__main__":
    main()
