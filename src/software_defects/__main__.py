"""Module entry point. Allow ``python -m software_defects`` to run the command-line interface."""

from software_defects.cli import main

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nTerminated. Process stopped gracefully")
        raise SystemExit(130)  # noqa: B904
