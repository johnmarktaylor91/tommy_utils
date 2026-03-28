"""fMRI preprocessing and analysis utilities.

This subpackage provides:
- fMRIPrep confound extraction
- AFNI regressor creation
- Brain atlas manipulation and parcellation
"""

from . import afni, atlas, fmriprep

__all__ = ["fmriprep", "afni", "atlas"]
