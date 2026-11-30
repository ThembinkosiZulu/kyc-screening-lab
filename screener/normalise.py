from rapidfuzz import utils

from shared.normalise import normalise_name

# The single cleaning method, shared with the generator.
normalise_improved = normalise_name

# Plain cleaning, kept only so the old comparison can still be run.
normalise_baseline = utils.default_process