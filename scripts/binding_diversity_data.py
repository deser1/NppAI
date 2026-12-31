"""TRAIN-only argument diversity; no development answers or generated-code rewriting."""
from scripts.neutral_binding_data import banks, view

# Exclude all historical development identifiers, including ee/ff and input_left/right.
ARGUMENT_PAIRS = (
    ('aa', 'bb'), ('cc', 'dd'), ('gg', 'hh'), ('ii', 'jj'),
    ('kk', 'll'), ('mm', 'nn'), ('oo', 'pp'), ('qq', 'rr'),
    ('left', 'right'), ('first', 'second'), ('values', 'other'), ('items', 'extra'),
    ('number', 'limit'), ('data', 'offset'), ('text', 'count'), ('operand', 'bound'),
)


def training_views():
    bank, _ = banks()
    # Same 144 draws in both arms. One draw selects a reviewed family/name/wording;
    # intervention changes only the argument identifiers consistently in target code.
    return bank


def renamed(row, pair):
    return view(row, row['function'], list(pair[:len(row['arguments'])]), 0,
                row['id'], 'training')
