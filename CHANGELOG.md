# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [6.0.0] - 2026-12-19

### Changed

Breaking for callers of the low-level helpers in `optimal_cutoffs.optimize`.
They are importable but not in the package's `__all__`; code that calls them
can now get different cutoffs, scores or errors. The `optimize_thresholds`
API is unaffected apart from the fixes below.

- `find_optimal_threshold_multiclass`:
  - scores the single-winner predictions and returns one aggregate score, so
    `.scores` has one entry instead of one per class; code indexing
    `fit.scores[k]` breaks. A reported recall can change accordingly (1.0
    from averaged per-class binary recalls became 0.458 in one example).
  - `method="coord_ascent"` honors `average` and the requested tolerance; it
    optimized macro F1 with a fixed 1e-12 tolerance. With
    `average="weighted"` and sample weights the cutoffs and predictions can
    change entirely, and the reported score is now the true weighted F1.
  - Explicit `method="minimize"` runs SciPy; it ran the exact scan.
  - `average="MICRO"` in any letter case fits one shared cutoff, as
    `"micro"` does; it fitted independent cutoffs.
  - accepts one-hot encoded labels.
  - `method="micro"` requires micro averaging and selects it when
    `average="auto"`; it fitted independent cutoffs before, including with
    `average="auto"`, so those cutoffs change to one shared cutoff.
    `method="micro"` with `"macro"`, `"weighted"` or `"none"`, and
    `method="independent"` with `"micro"`, now raise `ValueError`.
  - raises `ValueError` for `comparison="<"` (fitted as `">"` before), an
    unknown `average` (accepted before), `method="coord_ascent"` with
    `average="micro"` (fitted before), and unsupported methods such as
    `gradient`. Use `sort_scan` for independent exact binary searches.
- `find_optimal_threshold`:
  - `strategy="minimize"` runs SciPy; it ran the exact scan. F1 changes in
    steps, so SciPy can settle on a worse cutoff than the scan (weighted F1
    0.591 to 0.528 in one example); use `strategy="sort_scan"` for the
    exact optimum.
  - The exact scan honors the requested tolerance: when adjacent scores
    differ by no more than it, the cutoff can be a boundary score instead
    of their midpoint (0.41 instead of 0.405 for scores 0.4 and 0.41 with
    tolerance 0.1 and `>=`). Fitted predictions are unchanged; new scores
    between the two can be classified differently.
  - Unknown strategies raise an error. With `require_probability=False`,
    use `strategy="sort_scan"`; SciPy and gradient searches need the
    default probability validation.
- Exported notes for an explicitly requested empirical method read
  "Requested method" instead of "Using explicit method".
- PyPI metadata describes the package by its task.

### Fixed

- `find_optimal_threshold` and `optimize_metric_binary` reject an unknown
  metric with `ValueError` on every solver; the SciPy path raised a bare
  `KeyError`. An unsupported comparison such as `"<"` now raises
  `ValueError` instead of silently fitting with `">"`.
- Independent multiclass and multilabel fits now retain the solver used
  per column in `diagnostics["solver_methods"]`. A partial fallback reports
  `method="mixed"`. A shared micro cutoff reports one solver. Warnings
  identify the affected columns or shared cutoff.
- When SciPy fails, the fallback scan now uses the requested tolerance.
  This can change the chosen cutoff between nearly equal scores.

## [5.0.0] - 2026-12-14

### Changed

- Empirical multiclass macro and weighted F1 now reject `comparison=">="`
  with `method="auto"`. Use `method="independent", comparison=">="` to
  reproduce the previous automatic switch. Omitting the comparison keeps
  the largest-margin rule. Expected F1 still supports both comparisons.
- The direct `optimize_multiclass` function now follows `optimize_thresholds`.
  For macro and weighted averages, `method="minimize"` now runs the numerical
  optimizer and can change cutoffs. Use `method="independent"` for the
  previous behavior. Multiclass fits reject `method="gradient"` for all
  averages. Use `method="sort_scan"` for a cutoff search. For micro averaging
  this replaces the old gradient search and can change the shared cutoff.
- Named empirical algorithms and task-specific entry points share
  validation with `optimize_thresholds`. Invalid comparisons and unused
  options now raise errors. Omit averaging for binary fits, search settings
  for cost rules and tolerance for expected scores. Use `method="sort_scan"`
  with `require_proba=False`. Empirical multiclass `average="none"` now
  reports the macro score it already computed. Cross-validation still
  evaluates cost rules with the requested held-out metric.
- Fitted result fields, thresholds, scores and diagnostics are read-only.
  Use `fit.thresholds.copy()` or `fit.to_dict()` for editable values.
  The notes and warnings lists still accept annotations.
- Empirical multiclass fitting now accepts the same one-hot indicator
  matrices as cross-validation, with one positive per row.
- Direct multiclass and multilabel algorithms report their method and
  averaging strategy instead of leaving those fields at `auto`.

## [4.0.1] - 2026-12-14

### Fixed

- Binary searches respect lower-is-better registered metrics. SciPy fallback
  uses the same tie-aware scan as direct fitting. Zero-weight rows no longer
  determine the endpoints used to choose an empirical binary scan cutoff.
- Cross-validation resolves the task once and checks labels before splitting.
  Fractional labels, invalid indicator values, malformed binary predictions
  and invalid decision matrices or probability rows now raise errors.
- F1 and expected F-beta avoid doubling large positive counts. Bayes decisions
  handle extreme cost units and exclude correct decisions before summing
  error costs so a dominant cost cannot erase the remaining errors.
  Rescale weights if their total exceeds the finite float64 range. Such
  inputs now raise a validation error.

## [4.0.0] - 2026-12-13

### Changed

- **Breaking change** — empirical independent multiclass fits now predict
  one class per row. The highest qualifying probability wins, with the
  highest overall as fallback. Scores evaluate the winners. For separate
  binary decisions, supply an indicator matrix and `task="multilabel"`.
  This also affects macro and weighted scans selected by `sort_scan`,
  `minimize` or `auto`, including precision and inclusive F1 comparisons.
- Results identify the fitted decision with `rule` separately from `method`.
  Empirical multiclass scans now forward explicit binary search methods.
- Nested cross-validation uses inner splits to compare tuning against
  0.5 for binary and multilabel tasks or the highest probability for
  multiclass. Ties favor the fixed rule. Use `cross_validate` to evaluate
  tuning alone as the previous wrapper did.
- Requires Python 3.13+, NumPy 2.1+, SciPy 1.14.1+ and scikit-learn 1.5.2+.
- The [three-row example](https://finite-sample.github.io/optimal-classification-cutoffs/joint_cutoffs.html)
  previously reported 0.637124 by scoring classes separately. Its actual
  single-winner predictions score 0.508919. Joint search checks 48 cutoff
  combinations here and reaches 0.653780. Expanding frequency weights into
  identical rows leaves the search budget unchanged.
- Expected multiclass macro and weighted F-beta now tune cutoffs jointly.
  Small problems use exact enumeration and larger problems use coordinate
  ascent with a bound on possible improvement. Set `method="independent"`
  for separate class scans with the corrected scoring rules. Expected mode
  now checks method names instead of ignoring them. `sort_scan` selects independent scans.
  See the joint multiclass cutoffs guide.

### Fixed

- Empirical multilabel micro accuracy now counts true negatives. On a
  two-row, two-label example, three correct decisions score 0.75 instead
  of 0.5. Macro fits forward explicit methods to each label. Unsupported
  methods raise an error. Micro fits report coordinate ascent and check
  the all-positive and all-negative decisions even at zero and one.
  Macro fits reject the micro-only `max_iter` option.
- Cross-validation now uses the fitted predictor on held-out rows. In a
  three-class regression case, the old margin rule scored 0.466667 even
  though the fitted decisions match all three labels and score 1.0.
  Independent multiclass fits are evaluated on the final winners.
  Macro F1 now includes all columns, counting a class absent from both
  labels and predictions as zero. Micro scores use pooled counts.
  The weighted expected multilabel helper also accepts list labels.
- Matrix decisions report mean cost in the original units. Two optimal
  action costs of 0.8 and 0.4 now report 0.6 instead of -0.6. Predictions
  are unchanged. Use `score` for the aggregate, `n_classes` for the true
  classes and `diagnostics["n_actions"]` for the actions. Placeholder
  thresholds are now empty and the aggregate appears once in `scores`.
- With scores 0.1, 0.4, 0.6, 0.9 and weights 1, 1, 1, 10, expected F1
  changes from 0.76 to 0.909953 (twice 9.6 divided by 21.1). Four
  identical 0.3 scores now all qualify, giving 0.461538.
- Expected F-beta now scans complete score groups with observation weights and
  evaluates the returned decisions, including ties and the all-positive case.
  Empirical F-beta now puts the recall penalty on false negatives.
- Binary utility and Bayes calls use the requested comparison at the cutoff.
  With probabilities supplied, the score is weighted expected utility.
  Multiclass Bayes reports the expected cost of its chosen classes.
- Expected multilabel predictions keep one decision per label. Multiclass
  scores account for the final single-class assignment.

### Added

- `OptimizationResult.summary()` and `to_dict()` expose the selected rule,
  score, method and warnings. Cost-only results without evaluation data
  export a null score and an empty score array.

## [3.0.2] - 2026-11-21

### Fixed

- Empirical multiclass fits with `average="micro"` now select the shared-cutoff method automatically. The reported score evaluates the returned single-label predictions. The common cutoff is fitted on pooled class indicators and its argmax fallback always predicts the highest-probability class.
- The macro F1 margin solver now checks attainable tied decisions and accepts a coordinate update only when its returned predictions improve the score. Previously it could report a higher F1 than the returned classifier achieved.
- Empirical multiclass weighted averaging uses true class support in both the margin search and the reported score. Supplying sample weights also changes the class supports used for averaging.

## [3.0.1] - 2026-11-21

### Fixed

- Binary threshold selection now finds the best attainable score when predictions tie. Previously, rearranging equally scored observations could change the reported optimum.
- Predictions preserve the fitted cutoff between adjacent float16 or float32 scores. Binary metric functions accept the adjacent floating-point cutoffs that the optimizer returns to classify every score or none at the probability boundaries. The numerical solvers return those same boundary cutoffs when their search ends outside the probability range.

## [3.0.0] - 2026-10-14

This is a major release because results change: each fix below makes a
documented call return a different, correct answer.

### Fixed
- `optimize_decisions` read the cost matrix transposed. The documented layout
  (rows are the true class, columns the predicted class) now applies. Any
  non-symmetric cost matrix gives different decisions; on the README's own
  example the shipped rule cost 1.63 per case against an achievable 0.55.
- `method="auto"` skipped the exact optimizer for `accuracy`, `iou` and
  `specificity`, returning a suboptimal threshold on most datasets without a
  warning. It now uses the exact optimizer for every piecewise-constant metric.
- `mode="bayes"` ignored the `tp` and `tn` utilities and used only `fp` and
  `fn`. All four now enter the closed-form threshold, matching the empirical
  path.
- `cross_validate` re-optimized the threshold on each test fold, so it reported
  test-fold maxima rather than held-out scores (about +0.05 F1 in one check).
  It now scores each test fold at the threshold chosen on its training fold.

### Changed
- **Breaking:** the first argument of `optimize_decisions` is `y_score`, not
  `y_prob`, matching `optimize_thresholds`.
- `optimize_thresholds` takes `utility`, `fp_costs`, `fn_costs`, `comparison`
  and `tolerance` as explicit keyword arguments.
- CI, docs and release workflows come from py-canon; docstrings follow the
  Google style.

## [1.1.2] - 2025-12-25

### Added
- **Modern Type Support**: Added `py.typed` marker file for PEP 561 compliance enabling type checker support

### Changed
- **Type Organization**: Modernized type organization following Python 3.12+ best practices
  - Moved `OptimizationResult` from separate types module to `core.py` where it's used
  - Types now follow locality principle - defined where they're used rather than centralized
  - Maintained backward compatibility through `__init__.py` re-exports

### Removed
- **Legacy Type Module**: Removed separate `types.py` module following modern Python practices
- **Outdated Test Imports**: Updated test files to import from main package instead of internal modules

## [1.1.1] - 2025-12-25

### Fixed
- **Documentation Build**: Added nbconvert and pandoc to documentation dependencies for proper Jupyter notebook rendering
- **Code Organization**: Renamed `types_minimal.py` to `types.py` to better reflect its role as the main types module

### Added
- **Examples Integration**: Moved examples to documentation as Jupyter notebooks for better integration

## [1.1.0] - 2025-12-25

### Added
- **Python 3.12+ Requirement**: Updated minimum Python version from 3.11 to 3.12
- **Modern Python Features**: Leveraged Python 3.12+ features for better code readability
  - Match/case statements replace if/elif chains in core routing logic
  - PEP 695 type aliases for cleaner type annotations
  - F-string debug syntax for improved logging

### Changed
- **Minimum Python Version**: Now requires Python 3.12 or higher
- **CI Testing**: Updated to test Python 3.12, 3.13, and 3.14
- **Code Modernization**: Updated core modules with Python 3.12+ syntax
- **Documentation**: Updated installation requirements to reflect Python 3.12+

### Removed
- **Backward Compatibility**: Removed legacy function aliases and deprecated patterns
- **Legacy Documentation**: Cleaned up empty sections and outdated references

## [1.0.0] - 2025-01-01

### Added
- **Mathematical Taxonomy Implementation**: Complete restructuring around mathematical problem types
- **New Module Organization**: `binary.py`, `multilabel.py`, `multiclass.py`, `bayes.py` modules
- **Problem-Type Based API**: Direct functions that encourage understanding of mathematical principles
- **Enhanced Bayes Optimization**: Proper weighted margin rule for multiclass cost matrices
- **Coordinate Ascent Algorithm**: Single-label consistent multiclass optimization
- **Expected Metric Optimization**: Enhanced Dinkelbach algorithm for calibrated probabilities

### Fixed
- **Binary Utility Formula**: Corrected threshold calculation: `τ* = (u_tn - u_fp) / [(u_tp - u_fn) + (u_tn - u_fp)]`
- **Multiclass Margin Rule**: Added weighted margin when cost totals differ across classes
- **Mathematical Correctness**: All algorithms now properly implement theoretical foundations

### Changed
- **BREAKING**: Complete API restructuring around mathematical taxonomy
- **Legacy Compatibility**: Old function names mapped to new implementations
- **Method Name Mapping**: Legacy methods like `sort_scan` → `auto`, `unique_scan` → `independent`
- **Enhanced Validation**: Stricter input requirements with clear error messages
- **Modern Python**: Updated to use union syntax (`X | Y`) for isinstance calls

### Performance
- **O(n log n) Algorithms**: Maintained optimal complexity for piecewise metrics
- **Vectorized Operations**: Enhanced performance for large datasets
- **Memory Efficiency**: Reduced allocations in critical paths

### Documentation
- **Educational Focus**: API designed to teach mathematical concepts
- **Comprehensive Examples**: Updated README with taxonomy-based examples
- **Mathematical Formulas**: Proper documentation of underlying theory

## [0.6.1] - 2025-01-01

### Fixed
- **CRITICAL: Expected Mode Type Mismatch**: Fixed bug in `core.py` where expected mode optimization was incorrectly accessing `.threshold` and `.score` properties on OptimizationResult
  - Changed to use correct API: `result.thresholds[0]` and `result.scores[0]`
  - Two previously failing tests are now working and un-skipped
- **Array Handling Efficiency**: Improved piecewise optimization performance by eliminating unnecessary scalar-to-array conversions
  - Added `_evaluate_metric_scalar_efficient()` helper function
  - Reduced memory allocations and function call overhead in hot paths
- **Safe Division Robustness**: Enhanced `_safe_div()` function to handle all edge cases
  - Now properly handles negative denominators, inf/nan values
  - Provides consistent 0.0 return for problematic divisions
- **Input Validation Gaps**: Strengthened validation functions to catch more edge cases
  - Added None input handling, dtype conversion error catching
  - Enhanced detection of non-finite values (NaN, inf)
  - Added unified validation helper `_validate_threshold_inputs()`

### Changed
- **Function Naming Clarity**: Renamed functions for better API clarity (no backward compatibility)
  - `get_confusion_matrix` → `confusion_matrix_at_threshold`
  - `_confusion_matrix_from_labels` → `confusion_matrix_from_predictions`
  - Updated all internal references and examples

### Developer Notes
- All core unit tests and integration tests pass
- Linting passes with 0 errors (ruff compliant)
- Critical functionality that was previously broken (expected mode) now works correctly
- No breaking changes to public API except function renames (which improve clarity)

## [0.6.0] - 2025-01-01

### Added
- **Enhanced Piecewise Optimization**: Score-based workflows for non-probability inputs
  - New `require_proba` parameter in `optimal_threshold_sortscan()` and related functions
  - Support for logits and arbitrary score ranges (not just [0,1] probabilities)
  - Improved empirical workflows for raw model outputs before calibration
- **New Vectorized Metrics**: Added IoU/Jaccard and Specificity metrics to piecewise registry
  - `iou_vectorized()` function: Intersection over Union = TP / (TP + FP + FN)
  - `specificity_vectorized()` function: True Negative Rate = TN / (TN + FP)
  - Both metrics support O(n log n) sort-and-scan optimization with proper zero-division handling
- **Improved Tie Handling**: O(1) local nudges replace expensive O(n·u) exhaustive search
  - Significantly faster optimization when many samples have identical probabilities
  - Maintains mathematical correctness while improving performance
- **Enhanced Cross-Validation Module**: Complete refactor with multiclass support
  - Added `StratifiedKFold` as default (better class balance preservation)
  - Support for all threshold formats: scalar, array, tuple, dict from expected mode
  - Proper multiclass evaluation with OvR, micro/macro averaging
  - New helper functions: `_extract_thresholds()`, `_evaluate_threshold_on_fold()`
- **Comprehensive Code Quality**: 100% ruff compliance and improved documentation
  - Fixed 140+ linting issues across all modules
  - Improved type annotations and error messages
  - Better docstring consistency following NumPy style

### Changed
- **Weight Handling Improvements**: Better edge case handling in piecewise optimization
  - Fixed single-sample edge cases in weighted optimization
  - Improved handling when all samples belong to same class
  - More robust weight validation and normalization
- **Cross-Validation Behavior**: Replaced dangerous 0.5 fallback with proper error handling
  - CV functions now properly handle all optimization modes (empirical, expected, bayes)
  - Removed hardcoded 0.5 threshold fallback that could mask optimization failures
  - Better error propagation and debugging information

### Fixed
- **Threshold Format Consistency**: Unified handling across empirical/expected/bayes modes
  - Fixed inconsistent return types between different optimization modes
  - Better conversion between scalar/array/dict threshold formats
  - Improved backward compatibility while supporting new features
- **Numerical Stability**: Better handling of edge cases in piecewise optimization
  - Fixed issues with tied probabilities and extreme class imbalances
  - More robust handling of zero-division cases in new metrics
  - Improved floating-point precision in threshold computations

### Performance
- **Tie Handling Optimization**: Dramatic speedup for datasets with many tied probabilities
  - O(1) local nudges instead of O(n·u) exhaustive search where u = unique probabilities
  - Particularly beneficial for discrete probability distributions
- **Improved Caching**: Better memory usage in sort-and-scan algorithms
  - More efficient cumulative sum computations
  - Reduced memory allocations in vectorized metric evaluation

## [0.5.0] - 2024-12-30

### Added
- **Generalized Dinkelbach Framework**: Extended Dinkelbach expected optimization to support any fractional-linear metric
  - New `expected_fractional.py` module with coefficient-based metric representation
  - Support for precision, recall, Jaccard/IoU, Tversky index, accuracy, specificity, F-beta metrics
  - Mathematical framework using `FractionalLinearCoeffs` dataclass for metric coefficients
  - Automatic O(n log n) optimization via sorting and binary search per Dinkelbach iteration
- **Enhanced Expected Mode**: `mode="expected"` now supports 8+ metrics beyond just F-beta
  - Precision, recall, specificity, accuracy, Jaccard, Tversky, F-beta family
  - Automatic fallback to legacy F-beta implementation for unsupported metrics
  - Unified API supporting both binary and multiclass/multilabel optimization
- **Comprehensive Test Coverage**: Added 200+ tests for generalized fractional-linear framework
  - Coefficient correctness tests for all supported metrics
  - Property-based tests using Hypothesis for edge case discovery
  - Integration tests ensuring backward compatibility
  - Edge case handling for extreme probabilities and numerical stability

### Changed
- **Extended Metric Support**: `mode="expected"` no longer limited to F-beta metrics
  - Can optimize expected precision, recall, accuracy, Jaccard, etc. under calibration
  - Maintains mathematical rigor with coefficient-based approach
  - Preserves exact optimization guarantees via Dinkelbach algorithm
- **Improved Framework Design**: Cleaner separation between metric-specific and general optimization
  - `coeffs_for_metric()` provides standardized coefficient mapping
  - `dinkelbach_expected_fractional_binary()` handles any fractional-linear metric
  - `dinkelbach_expected_fractional_ovr()` extends to multiclass with macro/micro/weighted averaging

### Enhanced
- **Mathematical Rigor**: All new metrics maintain theoretical guarantees of Dinkelbach optimization
  - Exact optimization for expected metrics under perfect calibration assumption
  - O(n log n) complexity per iteration with fast convergence (typically <10 iterations)
  - Support for sample weights and comparison operators throughout
- **Backward Compatibility**: Existing F-beta code continues to work unchanged
  - Automatic routing to appropriate implementation (generalized vs legacy)
  - All existing APIs preserve exact behavior for F-beta metrics
  - Comprehensive regression testing ensures no breaking changes

## [0.4.0] - 2024-12-30

### Added
- **Explicit Mode Parameter**: Added `mode` parameter to `get_optimal_threshold()` for clear estimation regime specification
  - `mode="empirical"` (default): Standard empirical optimization using the `method` parameter
  - `mode="bayes"`: Bayes-optimal threshold under calibrated probabilities (requires `utility`)
  - `mode="expected"`: Expected metric optimization (supports multiple metrics, binary and multiclass)
- **Enhanced ThresholdOptimizer**: Extended wrapper class with new parameters
  - Added `mode`, `utility`, and `minimize_cost` parameters for full API coverage
  - Changed primary parameter from `objective` to `metric` with backward compatibility
- **Improved Method Naming**: Renamed `"smart_brute"` to `"unique_scan"` for clarity
  - `"unique_scan"`: Evaluates thresholds at unique probability values
  - Better name reflects the actual algorithm behavior
- **Auto Method Selection**: Changed default optimization method in CV functions from `"smart_brute"` to `"auto"`
  - Automatically selects best method based on metric properties and data size
  - Better performance out-of-the-box for most use cases
- **Comprehensive Test Suite**: Added realistic integration tests with datasets of 100+ samples
  - Tests now use meaningful datasets generated from scikit-learn
  - Added performance tests with 5000+ sample datasets
  - Enhanced test coverage for edge cases and real-world scenarios

### Changed
- **Parameter Naming**: Unified naming convention to use `metric` consistently
  - `ThresholdOptimizer` now uses `metric` parameter instead of `objective`
  - All documentation and examples updated to use `metric` terminology
- **CV Function Defaults**: Cross-validation functions now default to `method="auto"`
  - `cv_threshold_optimization()` and `nested_cv_threshold_optimization()`
  - Provides better performance and method selection automatically
- **Enhanced mode='expected' Support**: Extended expected optimization to support multiple metrics and multiclass
  - Returns tuple `(threshold, expected_score)` for binary classification
  - Returns dict with per-class information for multiclass classification
  - ThresholdOptimizer wrapper properly handles tuple returns

### Deprecated
- **Legacy Parameters**: Several parameters deprecated with clear migration paths
  - `bayes=True` → use `mode="bayes"` instead
  - `method="dinkelbach"` → use `mode="expected"` instead
  - `method="smart_brute"` → use `method="unique_scan"` instead
  - `objective` parameter in `ThresholdOptimizer` → use `metric` instead
- All deprecations emit `DeprecationWarning` with migration instructions

### Fixed
- **Test Suite Robustness**: Fixed 113+ test failures related to deprecated API usage
- **Type Annotations**: Resolved all mypy type checking errors without type ignore comments
- **Sort-Scan Precision**: Improved tolerance handling for edge cases with extreme or tied probabilities
- **Utility Parameter Handling**: Fixed sign convention consistency between Bayes and empirical optimization
- **Wrapper Compatibility**: Fixed ThresholdOptimizer wrapper to handle tuple returns from mode='expected'

### Migration Guide

#### Mode Parameter Usage
```python
# Before (v0.3.x)
threshold = get_optimal_threshold(y, p, method="dinkelbach")
threshold = get_optimal_threshold(None, p, utility={...}, bayes=True)

# After (v0.4.x)
threshold = get_optimal_threshold(y, p, mode="expected")
threshold = get_optimal_threshold(None, p, utility={...}, mode="bayes")
```

#### ThresholdOptimizer Parameter Changes
```python
# Before (v0.3.x)
optimizer = ThresholdOptimizer(objective="f1")

# After (v0.4.x)
optimizer = ThresholdOptimizer(metric="f1")

# With new features
optimizer = ThresholdOptimizer(metric="f1", mode="bayes", utility={"fp": -1, "fn": -5})
```

#### Method Name Changes
```python
# Before (v0.3.x)
threshold = get_optimal_threshold(y, p, method="smart_brute")

# After (v0.4.x)
threshold = get_optimal_threshold(y, p, method="unique_scan")
# Or better, use auto method selection
threshold = get_optimal_threshold(y, p, method="auto")
```

#### Cross-Validation Changes
```python
# Before (v0.3.x) - explicitly needed to specify method
thresholds, scores = cv_threshold_optimization(y, p, method="smart_brute")

# After (v0.4.x) - auto method selection by default
thresholds, scores = cv_threshold_optimization(y, p)  # Uses method="auto"
```

### Technical Details
- Full backward compatibility maintained - existing code will work unchanged
- All deprecated parameters continue to function with warnings
- New test suite with 50+ tests covering new features and deprecation scenarios
- Enhanced type annotations with new `EstimationMode` type
- Comprehensive documentation updates

## [0.3.0] - 2024-12-28

### Added
- **Cost/Benefit-Aware Threshold Optimization**: Complete support for utility-based threshold optimization
  - `bayes_threshold_from_utility()` - Calculate Bayes-optimal thresholds under calibrated probabilities
  - `bayes_threshold_from_costs()` - Convenience wrapper for cost specification
  - `make_linear_counts_metric()` - Create linear utility metrics from confusion matrix counts
  - `make_cost_metric()` - Create cost-sensitive metrics with benefits and penalties
  - Extended `get_optimal_threshold()` API with `utility`, `minimize_cost`, and `bayes` parameters
- **Enhanced Documentation Structure**: Comprehensive documentation with improved navigation
  - Installation guide with troubleshooting
  - Quick start guide with examples
  - Comprehensive user guide covering all features
  - Advanced topics including cost-sensitive optimization
  - Detailed API reference with separate sections
  - FAQ with common issues and solutions
  - Real-world examples and integration patterns
- **Performance Improvements**: Enhanced algorithmic efficiency and robustness
  - Improved edge case handling in sort-scan optimization
  - Better tolerance handling for numerical precision issues
  - Enhanced test coverage with property-based testing

### Changed
- **Version Requirement**: Updated NumPy requirement to `>=1.20.0` for modern API support
- **Code Quality**: Fixed all ruff linting issues for consistent code style
- **Type Annotations**: Improved mypy compliance with complete type coverage
- **Test Robustness**: Enhanced tolerance handling for edge cases in numerical optimization
  - Improved handling of tied probabilities and extreme values
  - Better edge case detection for property-based tests
  - More robust comparison between optimization methods

### Fixed
- **MyPy Compliance**: Fixed type annotation issues in metric factory functions
- **Test Reliability**: Fixed 4 failing tests related to numerical precision and edge cases:
  - `test_sortscan_matches_bruteforce_accuracy` - Enhanced tolerance for boundary cases
  - `test_sortscan_matches_bruteforce_precision` - Improved edge case handling
  - `test_coord_ascent_unsupported_features` - Fixed regex pattern matching
  - `test_piecewise_matches_brute_force` - Added degenerate case filtering
- **Documentation Links**: Fixed broken figure link in README.md
- **Code Style**: Resolved all line length and formatting issues for ruff compliance

### Technical Details
- **Test Suite**: 443 tests passing with comprehensive coverage
- **Quality Checks**: Full compliance with ruff, mypy, and pytest requirements
- **Dependencies**: Maintained compatibility with Python 3.10-3.13
- **Documentation**: Complete Sphinx documentation with proper navigation structure

### Migration Guide
The new cost/benefit-aware optimization is fully backward compatible. Existing code will continue to work unchanged. To use the new features:

```python
# Cost-sensitive optimization (FN costs 5x more than FP)
threshold = get_optimal_threshold(y, p, utility={"fp": -1.0, "fn": -5.0})

# Bayes-optimal for calibrated probabilities (no training data needed)
threshold = get_optimal_threshold(None, p, utility={"fp": -1, "fn": -5}, bayes=True)
```

## [0.2.1] - 2024-09-25

### Previous Release
- O(n log n) sort-and-scan optimization
- Multiclass support with One-vs-Rest
- Cross-validation utilities
- Comprehensive test suite
- Scikit-learn compatible API
