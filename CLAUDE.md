# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

Always use conda activate dark_matter before running any scripts.

## First Use – jCodeMunch-MCP

Open a project in Claude Code (or Claude Desktop).
Ask: "Index this project" — Claude will call index_folder on the current directory.
Ask: "Find the authenticate function" — Claude calls search_symbols, then get_symbol_source. No file reads.
Verify it's working: ask "Is this project indexed?" — Claude should call resolve_repo with the current directory. To see all indexed repos, ask "What repos do you have indexed?" — Claude will call list_repos.

## Code Exploration Policy
Always use jCodemunch-MCP tools — never fall back to Read, Grep, Glob, or Bash for code exploration.
- Before reading a file: use get_file_outline or get_file_content
- Before searching: use search_symbols or search_text
- Before exploring structure: use get_file_tree or get_repo_outline
- Call resolve_repo with the current directory first; if not indexed, call index_folder.

## Overview

`tommy_utils` is a Python utility package for neuroscience research, specifically focused on fMRI analysis and encoding model development. This package is maintained by Tommy Botch at the FinnLab, Dartmouth College.

## Environment Setup

**Install the package:**
```bash
# Create conda environment from environment.yml
conda env create -f environment.yml
conda activate tommy_utils

# Install the package in development mode
pip install -e .
```

**Key dependencies:**
- Python 3.9+
- PyTorch (deep learning)
- Nibabel, Nilearn (neuroimaging)
- Himalaya (ridge regression for neuroimaging)
- Transformers, Gensim (NLP models)
- Seaborn, Matplotlib (visualization)
- gdist (geodesic distance — optional, install with `pip install gdist`)
- See `environment.yml` for complete list

## Architecture

### Module Organization

**Note:** The package has been refactored for better modularity. See `REFACTORING_SUMMARY.md` for details.

The package is organized into domain-specific modules:

1. **`config/`** - Centralized configuration ⭐ NEW
   - Model dictionaries (ENCODING_FEATURES, CLM_MODELS_DICT, etc.)
   - Path utilities (get_data_dir(), get_phonemes_path(), etc.)

2. **`encoding/`** - Core encoding model infrastructure ⭐ REFACTORED
   - **`features/`** - Feature extraction subpackage
     - `language.py` - Phoneme, word, and transformer features
     - `vision.py` - CNN and CLIP vision features
     - `audio.py` - Spectral and mel-spectrogram features
   - **`pipeline.py`** - Model building with optimized helper functions
     - `build_encoding_pipeline()` - Main pipeline constructor
     - `refine_encoding_model()` - Gradient-descent refinement of MultipleKernelRidgeCV (warm-start from random_search)
   - **`decomposition.py`** ⭐ NEW (experimental) - SVD-based low-rank analysis of encoding model outputs
     - `compute_svd_normalized()` - SVD with per-column variance normalization (aligns with Pearson correlation structure)
     - `reconstruct_rank_k()` - Rank-k reconstruction at a single column, rescaled to original amplitude
     - `compute_richness_metrics()` - Summarize metric-vs-rank curves into floor and k_pct; works with ISC, R², correlation, etc.
   - **`utils/evaluation.py`** - Model metrics and scoring
     - `get_all_banded_metrics()` - Compute correlations, R², and residuals
     - `get_primal_weights()` - Extract raw primal regression weights split by feature space; shape `(n_delays, n_features_i, n_voxels)` per space
     - `rescale_primal_weights()` - Average over HRF delays, L2-normalize, rescale by correlation
   - **`utils/io.py`** - Save/load model parameters
   - **`utils/helpers.py`** - Helper functions (Lanczos interpolation, data handling)
   - Ridge regression and kernel ridge regression pipelines using Himalaya
   - Custom group-level solvers for multi-subject modeling
   - HRF delay modeling via the `Delayer` class

3. **`nlp.py`** - Natural language processing utilities
   - Loading and managing word embeddings (GloVe, Word2Vec, FastText)
   - Transformer model interfaces (GPT-2, BERT, RoBERTa, LLaMA, etc.)
   - Contextualized word embedding extraction
   - Word prediction and probability metrics
   - Semantic similarity calculations

4. **`plotting.py`** - Visualization for neuroimaging and statistics
   - Brain surface plotting using `surfplot` and `neuromaps`
   - Volume-to-surface transformations (MNI152 to fsaverage/fslr/civet)
   - Statistical plots (scatter-boxplots, scatter-barplots, KDE-boxplots)
   - Correlation matrices and brain map visualizations
   - Depth map creation for cortical surfaces

5. **`stats.py`** - Statistical testing for neuroimaging
   - Permutation testing (block permutation, timeshift permutation)
   - P-value calculation from null distributions
   - Array-wise correlation (from BrainIAK)
   - Multiple comparison correction
   - `partial_correlation(X, Y, Z)` - Partial correlation between X and Y controlling for Z
   - `semi_partial_correlation(X, Y, Z)` - Semi-partial correlation removing Z from X only

6. **`fmriprep.py`** - fMRIPrep confound extraction
   - CompCor component extraction (aCompCor, tCompCor)
   - Flexible confound selection from fMRIPrep outputs

7. **`afni.py`** - AFNI regressor creation
   - Amplitude-modulated regressors
   - Duration-modulated regressors

8. **`fmri/atlas.py`** - Brain atlas utilities
   - Loading and combining brain atlases (Fedorenko, Glasser, visual ROIs, visfAtlas)
   - Atlas manipulation (masking, parcellation, region extraction)
   - Converting data to parcels using atlas definitions
   - Handling overlapping regions with priority-based combination
   - **Geodesic distance functions** ⭐ NEW (requires `pip install gdist`):
     - `get_surface_coordinates()` - Load fsaverage vertex coordinates (LH then RH)
     - `get_seed_vertices_from_atlas()` - Get per-hemisphere vertex indices for a named region
     - `compute_geodesic_distance()` - Exact geodesic distance from seed vertices along one hemisphere; medial wall vertices set to `np.inf`
     - `create_voronoi_zones()` - Assign parcel vertices to spatially contiguous Voronoi zones respecting cortical topology
     - `create_geodesic_bins()` - Bin parcel vertices into distance-ordered spatially contiguous zones
     - `data_to_parcel_geodesic()` - Convert vertex-wise data to spatially-binned parcels; returns DataFrame with label, bin, bin_center, value, coverage

9. **`custom_solvers.py`** - Custom Himalaya solvers
   - Group-level banded ridge regression
   - Group-level multiple kernel ridge regression

10. **`delayer.py`** - HRF delay modeling
   - Creates time-lagged features for encoding models

11. **`misc.py`** - Miscellaneous utilities

## Refactoring Benefits

### Lazy Loading
The refactored `encoding` module uses lazy imports to dramatically improve import times:
```python
import tommy_utils  # Fast - doesn't load torch/transformers yet
from tommy_utils.encoding.features import create_vision_features  # Loads torch only when called
```

### Helper Functions
The `pipeline.py` module now uses helper functions with **kwargs to eliminate duplication:
- `_create_base_solver_params()` - Creates solver parameter dictionaries
- `_validate_group_level_shapes()` - Validates group-level modeling inputs
- `_create_ridge_model()` - Unified model instantiation with flexible kwargs

### Modular Structure
Each component has a clear responsibility:
- `features/` - Feature extraction only
- `pipeline.py` - Model building only
- `evaluation.py` - Metrics only
- `io.py` - Serialization only

## Key Workflows

### Encoding Model Pipeline

The typical encoding model workflow:

1. **Feature Extraction** - Use functions in `encoding.py` to extract features:
   - Vision: `create_vision_features()` for video/image features
   - Audio: `create_spectral_features()` for audio spectrograms
   - Language: `create_transformer_features()` or `create_word_features()` for text

2. **Feature Organization** - Use `create_banded_features()` to organize multiple feature spaces for banded ridge regression

3. **Cross-Validation Setup** - Use `generate_leave_one_run_out()` to create CV folds that respect run structure

4. **Model Building** - Use `build_encoding_pipeline()` to construct a complete pipeline with:
   - StandardScaler (mean-centering)
   - Delayer (HRF modeling)
   - BandedRidgeCV or MultipleKernelRidgeCV (depending on feature/sample ratio)

5. **Model Evaluation** - Use `get_all_banded_metrics()` to compute correlations, R², and residuals

6. **Parameter Saving** - Use `save_model_parameters()` to serialize trained models

### Brain Visualization

For visualizing brain maps:

1. **Volume to Surface** - Use `vol_to_surf()` or `numpy_to_surface()` to transform volumetric data
2. **Layer Creation** - Use `make_layers_dict()` to organize data, colormaps, and transparency
3. **Plotting** - Use `plot_surf_data()` with optional depth maps for publication-quality figures

### Statistical Testing

For significance testing:

1. Create null distribution using `block_permutation_test()` or `timeshift_permutation_test()`
2. Calculate p-values using `p_from_null()`
3. Apply multiple comparison correction as needed

### Atlas-Based Analysis

For working with brain atlases:

1. **Load Individual Atlases** - Use atlas-specific loaders:
   - `load_fedorenko_atlas()` for language, ToM, or MD networks
   - `load_glasser_atlas()` for HCP multi-modal parcellation
   - `load_visual_rois()` for NSD visual streams or Kastner2015 atlases
   - `load_visfatlas_atlas()` for the visfAtlas (Rosenke et al. 2021) functional visual atlas:
     - 17 functionally-defined regions (faces, bodies, characters, places, hMT, retinotopic v1-v3)
     - `atlas_format='surface'` (fsaverage `.annot`) or `'volume'` (MNI152 NIfTI)
     - `aggregate=True` collapses regions into 6 categories (faces, bodies, characters, places, motion, retinotopic)
     - `regions=` accepts fine region names or category names
     - Volume is asymmetric (33 parcels: 17 lh + 16 rh) — read from the bundled FSL `.xml`; rh has no character regions but adds a volume-only `TOS-places`. Volume labels include a `Hemisphere` column
     - Atlas distribution downloadable from http://download.brainvoyager.com/data/visfAtlas.zip

2. **Combine Multiple Atlases** - Use `load_combined_atlas()` to merge atlases with priority ordering, or `load_atlas_set()` to pick a custom set (supports `'visual'`, `'MD'`, `'language'`, `'ToM'`, `'auditory'`, `'visfatlas'`)

3. **Convert to Parcels** - Use `data_to_parcel()` to aggregate voxel/vertex-wise data into parcels

4. **Create Masks** - Use `create_atlas_mask()` to extract specific regions of interest

### Geodesic Distance Analysis

For computing geodesic distances on cortical surfaces (requires `pip install gdist`):

1. **Load Surface Coordinates** - Use `get_surface_coordinates()` to get fsaverage vertex positions
2. **Get Seed Vertices** - Use `get_seed_vertices_from_atlas()` to retrieve per-hemisphere vertex indices for a named atlas region
3. **Compute Geodesic Distances** - Use `compute_geodesic_distance()` to compute exact distances from seeds along the cortical surface; medial wall vertices are set to `np.inf`
4. **Create Spatial Zones** - Choose between:
   - `create_voronoi_zones()` - Spatially contiguous Voronoi parcellation (cannot span disconnected regions)
   - `create_geodesic_bins()` - Distance-ordered bins combining Voronoi zones with distance ranking
5. **Aggregate Data** - Use `data_to_parcel_geodesic()` to convert vertex-wise data into geodesic bins; returns a DataFrame with `label`, `bin`, `bin_label`, `bin_center`, `value`, `coverage`

```python
from tommy_utils.fmri.atlas import (
    load_glasser_atlas, get_seed_vertices_from_atlas,
    compute_geodesic_distance, create_geodesic_bins, data_to_parcel_geodesic
)

atlas, labels = load_glasser_atlas(target_density='10k')
seeds = get_seed_vertices_from_atlas(atlas, labels, 'V1', hemi='lh')
distances = compute_geodesic_distance(seeds, hemi='lh', target_density='10k')
bins = create_geodesic_bins(atlas, labels, distances, n_bins=5)
df = data_to_parcel_geodesic(vertex_data, atlas, labels, distances, n_bins=5)
```

## Important Implementation Details

### GPU Acceleration for Vision Features

Vision feature extraction functions automatically use GPU if available:
- `create_vision_features()` - Main dispatcher for all vision models
- `extract_image_features()` - CNN models (AlexNet, ResNet50)
- `extract_video_features()` - Temporal video models (X3D)
- `extract_multimodal_features()` - CLIP multimodal features

GPU usage:
- By default, automatically detects and uses CUDA if available
- Pass `device='cuda'` or `device='cpu'` to override automatic selection
- Models and input tensors are automatically moved to the specified device
- Outputs are returned on CPU as numpy arrays

Example:
```python
# Automatic GPU detection
times, features = create_vision_features(decoder, 'alexnet')

# Force CPU usage
times, features = create_vision_features(decoder, 'resnet50', device='cpu')

# Force GPU usage
times, features = create_vision_features(decoder, 'x3d_s', device='cuda')
```

### Himalaya Integration

This package extends Himalaya with custom solvers:
- `BandedRidgeCV.ALL_SOLVERS['group_level_random_search']` - registered in `encoding.py:48`
- `MultipleKernelRidgeCV.ALL_SOLVERS['group_level_random_search']` - registered in `encoding.py:49`

These enable group-level modeling where all subjects share the same features but have different brain responses.

### Backend Management

Himalaya uses configurable backends (NumPy, PyTorch, CuPy). The `get_backend()` function determines the current backend. When working with model outputs, always use `backend.to_cpu()` and `backend.asarray_like()` for type consistency.

### Feature Space Configuration

When using multiple feature spaces (e.g., visual + audio + language):
- Features are concatenated horizontally
- Each feature space gets its own regularization parameter
- Use tuples of `(name, preprocessing_pipeline, slice)` to configure `ColumnTransformerNoStack`

### Model Selection Logic

In `build_encoding_pipeline()`:
- If `n_samples > n_features`: Use BandedRidgeCV (more efficient)
- If `n_samples < n_features`: Use MultipleKernelRidgeCV (kernelized)
- Can force BandedRidge with `force_banded_ridge=True`

### Optional Dependency: gdist

The geodesic distance functions in `tommy_utils/fmri/atlas.py` require `gdist`:
```bash
pip install gdist
```
`gdist` is listed in `environment.yml` under the `pip:` section. The functions raise a clear `ImportError` with install instructions if the package is absent. The implementation (`_dist_calc`) is self-contained in `atlas.py` and does not depend on `surfdist`.

### Surface Mesh Densities

When working with surface data, be aware of valid densities:
- fsaverage: '3k', '10k', '41k', '164k'
- fslr: '4k', '8k', '32k', '164k'
- civet: '41k', '164k'

### Data Directory Structure

The package includes data files organized by module in `tommy_utils/data/`:
- `data/nlp/` - NLP-related data (CMU phoneme dictionary)
- `data/atlases/` - Brain atlas files:
  - `fedorenko/language/` - Language network atlas files
  - `fedorenko/MD/` - Multiple demand network atlas files
  - `fedorenko/ToM/` - Theory of mind network atlas files
  - `glasser/` - HCP multi-modal parcellation atlas
  - `nsd_streams/` - NSD visual streams atlas
  - `Kastner2015/` - Kastner 2015 visual atlas

Atlas functions in `atlas.py` automatically use the packaged data directory, but you can override this by passing a custom `data_dir` parameter.

## Development Practices

### Modifying Encoding Pipelines

When adding new feature extraction methods:
1. Add the model name to `ENCODING_FEATURES` dict in `encoding.py`
2. Create a feature extraction function following the pattern `create_*_features()`
3. Return `(times, features)` where times are onset timestamps

### Adding New Solvers

To add a custom solver to Himalaya:
1. Define the solver function following Himalaya's interface
2. Register it: `BandedRidgeCV.ALL_SOLVERS['your_solver_name'] = your_solver_function`

### Working with Transformers

The package supports both causal LM (GPT-style) and masked LM (BERT-style) models:
- CLM models: Use `load_clm_model()` - models defined in `CLM_MODELS_DICT`
- MLM models: Use `load_mlm_model()` - models defined in `MLM_MODELS_DICT`
- Always call `model.eval()` before inference

## Testing

Run the formal test suite with pytest:
```bash
conda activate dark_matter
python -m pytest tests/ -v
```

- `tests/test_decomposition.py` - SVD decomposition utilities (experimental — some tests may be marked xfail)
- `tests/test_stats.py` - Stats functions including partial/semi-partial correlation
- `tests/test_encoding_evaluation.py` - Encoding model evaluation utilities
- `tests/test_atlas_geodesic.py` - Geodesic distance functions (auto-skipped if gdist not installed)
- `tests/test_atlas_visfatlas.py` - visfAtlas loader (surface test auto-skipped if neuromaps not installed)

Lint with ruff:
```bash
ruff check tommy_utils/ tests/
```

<!-- rtk-instructions v2 -->
# RTK (Rust Token Killer) - Token-Optimized Commands

## Golden Rule

**Always prefix commands with `rtk`**. If RTK has a dedicated filter, it uses it. If not, it passes through unchanged. This means RTK is always safe to use.

**Important**: Even in command chains with `&&`, use `rtk`:
```bash
# ❌ Wrong
git add . && git commit -m "msg" && git push

# ✅ Correct
rtk git add . && rtk git commit -m "msg" && rtk git push
```

## RTK Commands by Workflow

### Build & Compile (80-90% savings)
```bash
rtk cargo build         # Cargo build output
rtk cargo check         # Cargo check output
rtk cargo clippy        # Clippy warnings grouped by file (80%)
rtk tsc                 # TypeScript errors grouped by file/code (83%)
rtk lint                # ESLint/Biome violations grouped (84%)
rtk prettier --check    # Files needing format only (70%)
rtk next build          # Next.js build with route metrics (87%)
```

### Test (90-99% savings)
```bash
rtk cargo test          # Cargo test failures only (90%)
rtk vitest run          # Vitest failures only (99.5%)
rtk playwright test     # Playwright failures only (94%)
rtk test <cmd>          # Generic test wrapper - failures only
```

### Git (59-80% savings)
```bash
rtk git status          # Compact status
rtk git log             # Compact log (works with all git flags)
rtk git diff            # Compact diff (80%)
rtk git show            # Compact show (80%)
rtk git add             # Ultra-compact confirmations (59%)
rtk git commit          # Ultra-compact confirmations (59%)
rtk git push            # Ultra-compact confirmations
rtk git pull            # Ultra-compact confirmations
rtk git branch          # Compact branch list
rtk git fetch           # Compact fetch
rtk git stash           # Compact stash
rtk git worktree        # Compact worktree
```

Note: Git passthrough works for ALL subcommands, even those not explicitly listed.

### GitHub (26-87% savings)
```bash
rtk gh pr view <num>    # Compact PR view (87%)
rtk gh pr checks        # Compact PR checks (79%)
rtk gh run list         # Compact workflow runs (82%)
rtk gh issue list       # Compact issue list (80%)
rtk gh api              # Compact API responses (26%)
```

### JavaScript/TypeScript Tooling (70-90% savings)
```bash
rtk pnpm list           # Compact dependency tree (70%)
rtk pnpm outdated       # Compact outdated packages (80%)
rtk pnpm install        # Compact install output (90%)
rtk npm run <script>    # Compact npm script output
rtk npx <cmd>           # Compact npx command output
rtk prisma              # Prisma without ASCII art (88%)
```

### Files & Search (60-75% savings)
```bash
rtk ls <path>           # Tree format, compact (65%)
rtk read <file>         # Code reading with filtering (60%)
rtk grep <pattern>      # Search grouped by file (75%)
rtk find <pattern>      # Find grouped by directory (70%)
```

### Analysis & Debug (70-90% savings)
```bash
rtk err <cmd>           # Filter errors only from any command
rtk log <file>          # Deduplicated logs with counts
rtk json <file>         # JSON structure without values
rtk deps                # Dependency overview
rtk env                 # Environment variables compact
rtk summary <cmd>       # Smart summary of command output
rtk diff                # Ultra-compact diffs
```

### Infrastructure (85% savings)
```bash
rtk docker ps           # Compact container list
rtk docker images       # Compact image list
rtk docker logs <c>     # Deduplicated logs
rtk kubectl get         # Compact resource list
rtk kubectl logs        # Deduplicated pod logs
```

### Network (65-70% savings)
```bash
rtk curl <url>          # Compact HTTP responses (70%)
rtk wget <url>          # Compact download output (65%)
```

### Meta Commands
```bash
rtk gain                # View token savings statistics
rtk gain --history      # View command history with savings
rtk discover            # Analyze Claude Code sessions for missed RTK usage
rtk proxy <cmd>         # Run command without filtering (for debugging)
rtk init                # Add RTK instructions to CLAUDE.md
rtk init --global       # Add RTK to ~/.claude/CLAUDE.md
```

## Token Savings Overview

| Category | Commands | Typical Savings |
|----------|----------|-----------------|
| Tests | vitest, playwright, cargo test | 90-99% |
| Build | next, tsc, lint, prettier | 70-87% |
| Git | status, log, diff, add, commit | 59-80% |
| GitHub | gh pr, gh run, gh issue | 26-87% |
| Package Managers | pnpm, npm, npx | 70-90% |
| Files | ls, read, grep, find | 60-75% |
| Infrastructure | docker, kubectl | 85% |
| Network | curl, wget | 65-70% |

Overall average: **60-90% token reduction** on common development operations.
<!-- /rtk-instructions -->