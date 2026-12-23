"""Reproducible LS-to-clean-channel dataset and linear CE baselines.

generate.py writes independent rank-1, 4-RX records (LS estimate, true channel and
every additive term); dataset.py reads them for training; losses.py has the channel
MSE and a BCE surrogate after MRC; analyze.py fits and scores linear baselines;
compare_runs.py compares a pilot and a large dataset; audit.py checks the sampling.
"""
