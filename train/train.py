"""Original Stage 1 and raw Stage 2 training entry point."""
from .engine import *  # Re-export existing helpers for callers of train.train.
from .engine import main as _main


def main():
    _main(expected_mode='raw')


if __name__ == '__main__':
    main()
