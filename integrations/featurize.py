"""
Featurize module removed — functionality inlined into `scripts/train.py` per project refactor.

If this file is imported by mistake, raise an informative error so maintainers know to update imports.
"""

def featurize_df(*args, **kwargs):
    raise ImportError("`integrations.featurize` has been deprecated and its logic moved into scripts/train.py. Import featurize_df from there instead.")
