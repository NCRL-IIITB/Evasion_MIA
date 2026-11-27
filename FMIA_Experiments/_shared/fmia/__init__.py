"""fmia — fluctuation-based membership inference: zoo training, signal extraction,
attacks (existing baselines + fluctuation variants), metrics and reports.

This package is copied verbatim into every experiment folder (E1 ... E5) so that
each folder runs on its own.  Edit the master copy in FMIA_Experiments/_shared/
and run `python FMIA_Experiments/_shared/sync.py` to refresh the copies.
"""
__version__ = "2.0.0"
EVASION_VERSION = 2          # evasion JSONs older than this get the strong-attack block added
