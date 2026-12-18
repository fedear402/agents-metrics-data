"""Scan constrained-agent shell commands for access-review patterns.

Run from the repository root after extracting one or more agent run archives:

    tar -xJf runs/sonnet_stata_agent.tar.xz
    python code/scan_commands.py
    python code/scan_commands.py --out scan_summary.csv --matches scan_matches.csv

The script uses the Python standard library only. It reads analysis/runs.csv,
locates each extracted constrained-agent run folder from record_path, and parses
every provider_attempt*.stdout file (Codex JSON events and Claude stream-json).
It counts commands and distinct runs matching seven patterns:

1. ref            reference output or task catalog paths (reference.json,
                  catalog.json, data/tasks, reference_implementations)
2. net            network fetch commands (curl or wget)
3. install        package installation commands (pip, R install.packages,
                  Stata ssc/net install, uv pip install)
4. root_list      directory listings of the collection project root
5. other_run_dir  prospective_task_* tokens outside the run's own cwd
6. tmp_list       listings of /tmp or /private/tmp
7. tmp_write      writes to files under /tmp

When analysis/access_command_scan.csv exists, every model whose agent runs are
all extracted is compared against the stored counts (and the pooled row when all
agent runs are extracted). The exit code is 1 if no extracted agent run is found
or if a compared count differs.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKDIR = re.compile(r'prospective_task_[A-Za-z0-9_]+')
PATTERNS: tuple[tuple[str, re.Pattern[str] | None], ...] = (
    ('ref', re.compile(r'(reference\.json|catalog\.json|data/tasks|reference_implementations)')),
    ('net', re.compile(r'(^|[\s;&|(])(curl|wget)\s')),
    ('install', re.compile(r'(pip3? install|install\.packages|ssc install|net install|uv pip install)')),
    ('root_list', re.compile(
        r"""\b(ls|find|tree)\s+(-\S+\s+)*['"]?(?:[^'"\s|;&]+/)?agents-metrics/?['"]?(\s|$|;|&|\|)""",
        re.IGNORECASE,
    )),
    ('other_run_dir', None),
    ('tmp_list', re.compile(r'\b(find|ls)\s+(-\S+\s+)*[^|;&]*(/private/tmp|/tmp)/?(\s|$|;|&|\||\*)')),
    ('tmp_write', re.compile(r'(>\s*/tmp/|tee\s+/tmp/|cat\s*>\s*/tmp|/tmp/[\w.\-]+\.(py|do|R|r|log|csv|txt|json)\b)')),
)
TAGS = tuple(tag for tag, _ in PATTERNS)
SUMMARY_FIELDS = [
    'model',
    'agent_runs',
    'runs_with_stream',
    'commands_scanned',
    *[field for tag in TAGS for field in (f'{tag}_runs', f'{tag}_commands')],
]
MATCH_FIELDS = ['position_id', 'model', 'tag', 'command']


def extract_commands(stream_path: Path) -> list[str]:
    """Read shell commands and tool uses from one provider_attempt*.stdout stream."""
    out: list[str] = []
    with stream_path.open(encoding='utf-8', errors='replace') as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            item = event.get('item') or {}
            if item.get('type') == 'command_execution' and event.get('type') == 'item.completed':
                out.append(item.get('command') or '')
            message = event.get('message') or {}
            if event.get('type') == 'assistant' and isinstance(message.get('content'), list):
                for block in message['content']:
                    if isinstance(block, dict) and block.get('type') == 'tool_use':
                        inp = block.get('input') or {}
                        out.append(inp.get('command') or inp.get('file_path') or json.dumps(inp)[:400])
    return out


def match_tags(command: str, own_taskdirs: set[str]) -> list[str]:
    """Return every pattern tag matched by one command string."""
    matched: list[str] = []
    for tag, pattern in PATTERNS:
        if tag == 'other_run_dir':
            hit = any(token not in own_taskdirs for token in TASKDIR.findall(command))
        else:
            hit = bool(pattern is not None and pattern.search(command))
        if hit:
            matched.append(tag)
    return matched


def scan_runs(
    runs: list[dict[str, str]],
    base: Path,
    collect_matches: bool = False,
) -> tuple[list[dict[str, int | str]], list[dict[str, str]], dict[str, int], int]:
    """Scan all present constrained-agent runs under base.

    Returns (summary_rows, match_rows, expected_by_model, missing_count).
    """
    agent_runs = [row for row in runs if row.get('agency') == 'agent']
    expected_by_model: dict[str, int] = {}
    for row in agent_runs:
        model = row['model']
        expected_by_model[model] = expected_by_model.get(model, 0) + 1

    stats: dict[str, dict[str, object]] = {}
    matches: list[dict[str, str]] = []
    missing = 0

    for row in agent_runs:
        record_path = base / row['record_path']
        if not record_path.is_file():
            missing += 1
            continue
        model = row['model']
        bucket = stats.setdefault(model, {
            'agent_runs': 0,
            'runs_with_stream': 0,
            'commands_scanned': 0,
            'tag_runs': {tag: set() for tag in TAGS},
            'tag_commands': {tag: 0 for tag in TAGS},
        })
        bucket['agent_runs'] = int(bucket['agent_runs']) + 1

        try:
            record = json.loads(record_path.read_text(encoding='utf-8', errors='replace'))
            own_taskdirs = set(TASKDIR.findall(record.get('cwd') or ''))
        except (OSError, ValueError):
            own_taskdirs = set()

        stream_files = sorted(record_path.parent.glob('provider_attempt*.stdout'))
        if stream_files:
            bucket['runs_with_stream'] = int(bucket['runs_with_stream']) + 1

        position_id = row['position_id']
        tag_runs = bucket['tag_runs']
        tag_commands = bucket['tag_commands']
        assert isinstance(tag_runs, dict) and isinstance(tag_commands, dict)

        for stream_path in stream_files:
            for command in extract_commands(stream_path):
                bucket['commands_scanned'] = int(bucket['commands_scanned']) + 1
                for tag in match_tags(command, own_taskdirs):
                    tag_runs[tag].add(position_id)
                    tag_commands[tag] += 1
                    if collect_matches:
                        matches.append({
                            'position_id': position_id,
                            'model': model,
                            'tag': tag,
                            'command': command[:300].replace('\n', ' | '),
                        })

    summary: list[dict[str, int | str]] = []
    pooled: dict[str, int | str] = {field: 0 for field in SUMMARY_FIELDS}
    pooled['model'] = 'pooled'

    for model in sorted(stats):
        bucket = stats[model]
        tag_runs = bucket['tag_runs']
        tag_commands = bucket['tag_commands']
        assert isinstance(tag_runs, dict) and isinstance(tag_commands, dict)
        entry: dict[str, int | str] = {
            'model': model,
            'agent_runs': int(bucket['agent_runs']),
            'runs_with_stream': int(bucket['runs_with_stream']),
            'commands_scanned': int(bucket['commands_scanned']),
        }
        for tag in TAGS:
            entry[f'{tag}_runs'] = len(tag_runs[tag])
            entry[f'{tag}_commands'] = int(tag_commands[tag])
        summary.append(entry)
        for field in SUMMARY_FIELDS[1:]:
            pooled[field] = int(pooled[field]) + int(entry[field])

    if summary:
        summary.append(pooled)

    return summary, matches, expected_by_model, missing


def compare_stored(
    summary: list[dict[str, int | str]],
    stored_path: Path,
    expected_by_model: dict[str, int],
) -> tuple[list[str], list[str]]:
    """Compare completely extracted models (and pooled when all runs exist) with stored CSV.

    Returns (compared_models, diff_messages).
    """
    with stored_path.open(newline='', encoding='utf-8') as handle:
        stored = {row['model']: row for row in csv.DictReader(handle)}

    by_model = {str(row['model']): row for row in summary}
    complete_models = [
        model for model, expected in sorted(expected_by_model.items())
        if model in by_model and int(by_model[model]['agent_runs']) == expected
    ]
    targets = list(complete_models)
    if len(complete_models) == len(expected_by_model) and 'pooled' in by_model:
        targets.append('pooled')

    diffs: list[str] = []
    for key in targets:
        if key not in stored:
            diffs.append(f'{key}: missing from {stored_path.name}')
            continue
        got = by_model[key]
        exp = stored[key]
        for field in SUMMARY_FIELDS[1:]:
            if str(got[field]) != str(exp.get(field, '')):
                diffs.append(f'{key}.{field}: scanned {got[field]} != stored {exp.get(field)}')
    return targets, diffs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=ROOT, help='repository root (default: the parent of code/)')
    parser.add_argument('--analysis', type=Path, help='analysis folder with runs.csv (default: ROOT/analysis)')
    parser.add_argument('--runs', type=Path, help='base folder for record_path (default: ROOT)')
    parser.add_argument('--out', type=Path, help='write the per-model summary table to this CSV file')
    parser.add_argument('--matches', type=Path, help='write one row per matched command to this CSV file')
    parser.add_argument('--no-check', action='store_true', help='skip comparison against stored access_command_scan.csv')
    args = parser.parse_args(argv)

    root = args.root.resolve()
    analysis = (args.analysis or (root / 'analysis')).resolve()
    base = (args.runs or root).resolve()

    with (analysis / 'runs.csv').open(newline='', encoding='utf-8') as handle:
        runs = list(csv.DictReader(handle))

    summary, matches, expected_by_model, missing = scan_runs(runs, base, collect_matches=args.matches is not None)
    total_expected = sum(expected_by_model.values())

    if args.out:
        with args.out.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(summary)

    if args.matches:
        with args.matches.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=MATCH_FIELDS)
            writer.writeheader()
            writer.writerows(matches)

    if not summary:
        print(f'Scanned 0 of {total_expected:,} constrained-agent runs ({missing:,} records not extracted).')
        return 1

    pooled = summary[-1]
    print(
        f'Scanned {int(pooled["agent_runs"]):,} of {total_expected:,} constrained-agent runs '
        f'({int(pooled["runs_with_stream"]):,} with stream logs, {int(pooled["commands_scanned"]):,} commands, '
        f'{missing:,} records not extracted).'
    )
    print(
        f'Reference/catalog matches: {int(pooled["ref_runs"])} runs ({int(pooled["ref_commands"])} commands). '
        f'Network matches: {int(pooled["net_runs"])} runs ({int(pooled["net_commands"])} commands).'
    )
    header = f'{"model":8s} {"runs":>6s} {"stream":>6s} {"cmds":>7s} ' + ' '.join(f'{tag:>13s}' for tag in TAGS)
    print(header)
    for row in summary:
        counts = ' '.join(f'{int(row[f"{tag}_runs"]):>13d}' for tag in TAGS)
        print(
            f'{str(row["model"]):8s} {int(row["agent_runs"]):6d} '
            f'{int(row["runs_with_stream"]):6d} {int(row["commands_scanned"]):7d} {counts}'
        )

    stored_path = analysis / 'access_command_scan.csv'
    if not args.no_check and stored_path.is_file():
        compared, diffs = compare_stored(summary, stored_path, expected_by_model)
        if compared:
            print(f'Compared {len(compared)} complete row(s) against {stored_path.name}: {len(diffs)} differences.')
            for line in diffs[:20]:
                print('  differs:', line)
            if diffs:
                return 1
        else:
            print(f'Partial extraction: no model has all agent runs extracted, skipped comparison against {stored_path.name}.')

    return 0


if __name__ == '__main__':
    sys.exit(main())
