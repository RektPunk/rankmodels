pub(crate) const EPS: f64 = 1e-12;
pub(crate) const MIN_ITEMS: usize = 2;
pub(crate) const RIDGE: f64 = 1e-10;
pub(crate) const MAX_EXACT_ITEMS: usize = 16;
pub(crate) const MAX_ABILITY: f64 = 30.0;
pub(crate) const MAX_LOG_TIE: f64 = 30.0;
pub(crate) const MIN_LOG_TIE: f64 = 1e-8;
pub(crate) const DEFAULT_TOL: f64 = 1e-10;
pub(crate) const DEFAULT_MAX_ITER: usize = 100;
pub(crate) const DERIVATIVE_FLOOR: f64 = 1e-10;
pub(crate) const COMPLEMENT_TOL: f64 = 1e-8;
pub(crate) const MIN_SAMPLING_WEIGHT: f64 = 1e-300;
pub(crate) const NEUTRAL_PROBABILITY: f64 = 0.5;
pub(crate) const SMOOTHING_COUNT: f64 = 0.5;
pub(crate) const UNIFORM_PAIR_FACTOR: f64 = 4.0;
pub(crate) const MCMC_BURN_IN_FACTOR: usize = 20;
pub(crate) const MCMC_THIN_FACTOR: usize = 2;
pub(crate) const BISECTION_STEPS: usize = 64;
pub(crate) const MAX_SWEEPS: usize = 128;
pub(crate) const MIN_SWEEPS: usize = 8;
pub(crate) const DATA_STARTS: usize = 16;
pub(crate) const DATA_START_ITEM_LIMIT: usize = 64;
pub(crate) const PLAYER_PREFIX: &str = "player:";
pub(crate) const ITEM_PREFIX: &str = "item:";

pub(crate) const MISSING_RANKINGS: &str = "rankings must contain at least one ranking";
pub(crate) const SAME_ITEMS: &str = "each ranking must contain the same items";
pub(crate) const DUPLICATE_ITEMS: &str = "rankings must not contain duplicate items";
pub(crate) const EMPTY_RANKING: &str = "each ranking must contain at least one item";
pub(crate) const UNKNOWN_ITEM: &str = "ranking contains an unknown item";
pub(crate) const UNIQUE_ITEMS: &str = "items must be unique";
pub(crate) const PAIR_COLUMN: &str = "pair column must be a level or the baseline";
pub(crate) const PAIR_LENGTH: &str = "pair columns must have the same length";
pub(crate) const TOL_ERROR: &str = "tol must be a positive finite number";
pub(crate) const MAX_ITER_ERROR: &str = "max_iter must be at least one";
pub(crate) const MATCH_MATRIX_ITEMS: &str = "probability matrix must match items";
pub(crate) const MATCH_ABILITY_LEVELS: &str = "abilities must match levels";
pub(crate) const FINITE_ABILITIES: &str = "abilities must contain finite numbers";
pub(crate) const FINITE_COEFFICIENTS: &str = "coefficients must contain finite numbers";
pub(crate) const COEFFICIENT_LENGTH: &str = "coefficients must match items minus one baseline";
pub(crate) const PHI_RANGE: &str = "phi must be a finite number in [0, 1]";
pub(crate) const DIMENSION_MISMATCH: &str = "matrix and vector dimensions do not match";
pub(crate) const FINITE_MATRIX: &str = "matrix and vector must contain finite numbers";
pub(crate) const SINGULAR_MATRIX: &str = "singular matrix";
pub(crate) const MATRIX_SQUARE: &str = "probability matrix must be square";
pub(crate) const PAIR_PROB_RANGE: &str = "pairwise probabilities must be in (0, 1)";
pub(crate) const PAIR_PROB_COMPLEMENTARY: &str = "pairwise probabilities must be complementary";
pub(crate) const MISSING_COMPARISONS: &str = "at least one comparison is required";
pub(crate) const COEFFICIENT_REQUIRED: &str = "at least one coefficient is required";
pub(crate) const DESIGN_RESPONSE_LENGTH: &str =
    "design and response must have the same number of rows";
pub(crate) const SELF_COMPARISON: &str = "a player cannot be compared with itself";
pub(crate) const Y_RANGE: &str = "y must contain finite probabilities in [0, 1]";
pub(crate) const OUTCOME_RANGE: &str = "outcome must contain -1, 0, or 1";
pub(crate) const OUTCOME_WEIGHTS_LENGTH: &str =
    "outcome and weights must match the number of pairs";
pub(crate) const TIE_PARAMETER_RANGE: &str = "tie parameter must be positive and finite";
pub(crate) const RAO_KUPPER_TIE_PARAMETER_RANGE: &str =
    "tie parameter must be finite and at least 1";
pub(crate) const WEIGHTS_RANGE: &str = "weights must be finite and non-negative";
pub(crate) const Y_WEIGHTS_LENGTH: &str = "y and weights must match the number of pairs";

pub(crate) fn min_items_error(model: &str) -> String {
    format!("{model} supports at least {MIN_ITEMS} items")
}
