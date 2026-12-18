"""Rebuild the two-model data, figures, and tables from saved forty-task records.

The default requires the complete corrected 720-response collection.
--baseline audits the earlier sample while that collection is running.
Neither mode calls a model provider or writes to a remote repository.
Since 2026-10-31 the main version comes from paper/pnas/build_pnas.py --nber,
so the command needs --no-render and writes no manuscript file.
"""
import argparse
import builtins
import json
import os
from pathlib import Path
import sys

import dataset

ROOT = dataset.ROOT
sys.path.insert(0, str(ROOT / 'code/benchmark'))
import paper_appendix_numbers
import paper_robustness
import production_paper_assets as assets


def analysis_open(path, *args, **kwargs):
    if str(path) == '/private/tmp/agents_metrics_native_stata.lock':
        path = '/private/tmp/agents_metrics_paper_stata_mp.lock'
    return builtins.open(path, *args, **kwargs)


def build(out, baseline=False, render=True, cost_valuation='list', output_rule=dataset.OUTPUT_RULE):
    if render:
        # Since 2026-10-31 the Overleaf main version carries the six-model PNAS text, written by
        # paper/pnas/build_pnas.py --nber. The two-model render would put its numbers, tables, and figures
        # under that text, so the command stops before it writes any file.
        raise SystemExit('The main version now comes from paper/pnas/build_pnas.py --nber. '
                         'Use --no-render to rebuild the two-model data only.')
    receipt = dataset.build(out, use_replacements=not baseline, output_rule=output_rule)
    (out / 'data/task_eligibility.json').unlink(missing_ok=True)
    catalog = json.loads((out / 'data/catalog.json').read_text())
    # Figure 3 and the appendix task tables share the method-only labels in task_labels.py.
    unlabeled = sorted(set(catalog) - set(assets.TASK_LABELS))
    if unlabeled:
        raise ValueError(f'Tasks without a paper label in code/benchmark/task_labels.py: {unlabeled}')
    # The saved inference used Stata/MP 14 with boottest. STATA_BIN selects another Stata binary.
    assets.fa.STATA_BIN = os.environ.get('STATA_BIN', '/Applications/Stata/StataMP.app/Contents/MacOS/stata-mp')
    assets.open = analysis_open
    old_args = sys.argv
    try:
        sys.argv = [__file__, '--out', str(out), '--bootstrap', '--cost-valuation', cost_valuation]
        assets.main()
    finally:
        sys.argv = old_args
    # Appendix D: tables/appendix_robustness.tex and data/robustness.json (numRob* macros).
    paper_robustness.build(out)
    # Appendices B and C: joint figure points, self-repair first attempts, hand-audit causes.
    paper_appendix_numbers.build(out)
    print(json.dumps(dict(complete=True, provisional=baseline, rendered=render, **receipt)))


def parse_args(argv=None):
    """Parse the command line. Only the canonical rule may write data/analysis/main."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=dataset.OUT)
    parser.add_argument('--baseline', action='store_true', help='Build the saved sample before the two complete task replacements')
    parser.add_argument('--no-render', action='store_true', help='Build data, figures, and tables only')
    parser.add_argument('--cost-valuation', choices=['list', 'sonnet_all_input'], default='list',
                        help='Token valuation for costs; sonnet_all_input reproduces the earlier Sonnet rule')
    parser.add_argument('--output-rule', choices=dataset.OUTPUT_RULES, default=dataset.OUTPUT_RULE,
                        help='channel_se (default): channel plus the V3 standard-error check in nine tasks; '
                             'channel: estimates only, also read Stata final-execution files and stdout; '
                             'log: earlier estimate-only rule. A non-default rule needs --out')
    args = parser.parse_args(argv)
    if args.output_rule != dataset.OUTPUT_RULE and args.out.resolve() == dataset.OUT.resolve():
        parser.error('a non-default --output-rule needs a separate --out folder')
    args.out = args.out.resolve()
    return args


if __name__ == '__main__':
    args = parse_args()
    build(args.out, args.baseline, not args.no_render, args.cost_valuation, args.output_rule)
