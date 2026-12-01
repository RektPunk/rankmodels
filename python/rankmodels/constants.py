DEFAULT_TOL = 1e-10
DEFAULT_MAX_ITER = 100
DEFAULT_SEED = 42
DEFAULT_N_SAMPLES = 1
MAX_SEED = 2**64 - 1
NEUTRAL_PROBABILITY = 0.5

COEF_PREFIX_PLAYER = "player:"
COEF_PREFIX_ITEM = "item:"

FIT_REQUIRED = "fit must be called before using the model"
FIT_REQUIRED_EVALUATION = "fit must be called before evaluating rankings"
FIT_REQUIRED_SAMPLING = "fit must be called before sampling rankings"
MISSING_RANKINGS = "rankings must contain at least one ranking"
MISSING_COMPARISONS = "comparisons must contain at least one comparison"
N_SAMPLES_ERROR = "n_samples must be a non-negative integer"
SEED_TYPE_ERROR = "seed must be an integer"
SEED_RANGE_ERROR = "seed must be between 0 and 2**64 - 1"
Y_RANGE = "y must contain finite probabilities in [0, 1]"
OUTCOME_RANGE = "outcome must contain -1, 0, or 1"
WEIGHTS_RANGE = "weights must be finite and non-negative"
