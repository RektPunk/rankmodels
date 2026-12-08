DEFAULT_TOL = 1e-10
DEFAULT_MAX_ITER = 100
DEFAULT_SEED = 42
DEFAULT_N_SAMPLES = 1

COEF_PREFIX_PLAYER = "player:"

FIT_REQUIRED = "fit must be called before using the model"
FIT_REQUIRED_EVALUATION = "fit must be called before evaluating rankings"
FIT_REQUIRED_SAMPLING = "fit must be called before sampling rankings"
MISSING_RANKINGS = "rankings must contain at least one ranking"
MISSING_COMPARISONS = "comparisons must contain at least one comparison"
Y_RANGE = "y must contain finite probabilities in [0, 1]"
OUTCOME_RANGE = "outcome must contain -1, 0, or 1"
