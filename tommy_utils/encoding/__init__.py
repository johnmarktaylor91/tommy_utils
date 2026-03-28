"""Encoding model subpackage for fMRI encoding analysis.

This subpackage provides functionality for:
- Feature extraction (vision, audio, language)
- Building encoding pipelines
- Custom solvers for Himalaya
- HRF delay modeling
- Utilities (validation, evaluation, I/O)
"""

# Re-export config model dicts for convenience
from ..config.models import (
    AUDIO_MODELS_DICT,
    CLM_MODELS_DICT,
    ENCODING_FEATURES,
    MLM_MODELS_DICT,
    MULTIMODAL_MODELS_DICT,
    WORD_MODELS,
)

# Import submodules
from . import decomposition, delayer, solvers, utils

# Feature extraction
from .features import (
    PYMOTEN_DEFAULT_PARAMS,
    VISION_MODELS_DICT,
    create_articulation_features,
    create_audio_features,
    create_motion_energy_features,
    create_multimodal_features,
    create_phoneme_features,
    create_phoneme_rate_features,
    create_scene_cut_features,
    create_spectral_features,
    create_transformer_features,
    create_vision_features,
    create_word_features,
    create_word_rate_features,
    load_audio_model,
    load_multimodal_model,
    load_torchaudio_model,
    load_torchvision_model,
)

# Pipeline building
from .pipeline import (
    build_encoding_pipeline,
    create_banded_model,
    refine_encoding_model,
)

# Utilities (expose at encoding level for convenience)
from .utils import (
    BANDED_RIDGE_MODELS,
    KERNEL_RIDGE_MODELS,
    check_cv,
    create_banded_features,
    generate_leave_one_run_out,
    get_all_banded_metrics,
    get_concatenated_data,
    get_modality_features,
    get_primal_weights,
    get_train_test_splits,
    lanczosfun,
    lanczosinterp2D,
    load_banded_features,
    load_gentle_transcript,
    load_model_from_parameters,
    rescale_primal_weights,
    save_model_parameters,
)

__all__ = [
    # Submodules
    "solvers",
    "delayer",
    "utils",
    "decomposition",
    # Model configuration dicts
    "ENCODING_FEATURES",
    "WORD_MODELS",
    "CLM_MODELS_DICT",
    "MLM_MODELS_DICT",
    "AUDIO_MODELS_DICT",
    "MULTIMODAL_MODELS_DICT",
    "VISION_MODELS_DICT",
    # Feature extraction - language
    "create_phoneme_features",
    "create_articulation_features",
    "create_phoneme_rate_features",
    "create_word_features",
    "create_word_rate_features",
    "create_transformer_features",
    # Feature extraction - vision
    "create_vision_features",
    "create_motion_energy_features",
    "create_scene_cut_features",
    "load_torchvision_model",
    "PYMOTEN_DEFAULT_PARAMS",
    # Feature extraction - audio
    "create_spectral_features",
    "create_audio_features",
    "load_torchaudio_model",
    "load_audio_model",
    # Feature extraction - multimodal
    "create_multimodal_features",
    "load_multimodal_model",
    # Utilities
    "get_modality_features",
    "load_gentle_transcript",
    "create_banded_features",
    "load_banded_features",
    "get_concatenated_data",
    "get_train_test_splits",
    "lanczosinterp2D",
    "lanczosfun",
    # Validation
    "generate_leave_one_run_out",
    "check_cv",
    # Pipeline
    "create_banded_model",
    "build_encoding_pipeline",
    "refine_encoding_model",
    # Evaluation
    "get_all_banded_metrics",
    "get_primal_weights",
    "rescale_primal_weights",
    "BANDED_RIDGE_MODELS",
    "KERNEL_RIDGE_MODELS",
    # I/O
    "save_model_parameters",
    "load_model_from_parameters",
]
