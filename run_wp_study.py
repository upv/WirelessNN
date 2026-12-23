#!/usr/bin/env python3
"""Convenient entry point; equivalent to python -m wp_study.

Example: ``python run_wp_study.py all --config configs/wp_study/study.json --out runs/study``.
"""
from wp_study.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
