"""Tests of the paper scripts (paper/): shared helpers, float writers and the element lists."""
import importlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest

PAPER = Path(__file__).resolve().parents[1] / 'paper'
sys.path.insert(0, str(PAPER))
import common as C  # noqa: E402

THEMES = ['data_description', 'compute', 'accuracy', 'ablation', 'event_detection',
          'subpopulations']


def test_bold_set_keeps_ties_and_non_significant_values():
    values = {'a': 10.0, 'b': 10.004, 'c': 12.0, 'd': 15.0}
    p = {('c', 'a'): 0.2, ('d', 'a'): 0.001}
    bold = C.bold_set(values, lower_better=True, p_of=lambda x, y: p.get((x, y), 0.0))
    assert bold == {'a', 'b', 'c'}  # b ties a once rounded; c is not significantly worse
    assert C.bold_set({'a': np.nan}, True) == set()


def test_labels_and_model_names():
    assert C.label_of('main_fig_rmse_by_horizon') == 'fig:main_rmse_by_horizon'
    assert C.label_of('supp_tab_event_rates') == 'tab:supp_event_rates'
    assert C.model_name('lstm', 'cgm') == 'lstm-cgm'
    assert C.model_name('lstm', 'insulin-carbs') == 'lstm-cgm-insulin-carbs'
    assert C.model_name('ridge', 'carbs') == 'ridge-carbs'


def test_table_float(tmp_path, monkeypatch):
    monkeypatch.setattr(C, 'FLOAT_DIR', tmp_path)
    C.write_table_float('supp_tab_example', 'A caption.', 'lc', [r'Model & RMSE \\'],
                        [r'LSTM & 1.00 \\'], wide=True)
    tex = (tmp_path / 'supp_tab_example.tex').read_text()
    assert r'\begin{table*}[t]' in tex and r'\end{table*}' in tex
    assert r'\label{tab:supp_example}' in tex
    assert tex.index(r'\caption') < tex.index(r'\begin{tabular}')  # caption above (ICML)


def test_run_rejects_unknown_elements():
    calls = []

    def one():
        calls.append('one')

    C.run([one], [])
    assert calls == ['one']
    with pytest.raises(SystemExit, match='unknown element'):
        C.run([one], ['two'])


@pytest.mark.parametrize('theme', THEMES)
def test_elements_are_listed_in_the_readme(theme):
    """Every element function of a theme is listed in paper/README.md, and named as its
    label (main_/supp_ + fig_/tab_), except describe_data."""
    module = importlib.import_module(theme)
    readme = (PAPER / 'README.md').read_text()
    row = next(line for line in readme.splitlines() if f'[{theme}.py]' in line)
    for f in module.ELEMENTS:
        assert f.__name__ == 'describe_data' or re.match(r'(main|supp)_(fig|tab)_', f.__name__)
        assert f'`{f.__name__}`' in row or f.__name__.startswith('supp_tab_performance_all_')
