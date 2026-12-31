"""Score previously saved JSON responses. Only identifiers enter stability."""
import argparse
import json
from pathlib import Path
from evigraph_esg_core import stability


def evaluate(folder, expected):
    queries = {}
    for path in sorted(folder.glob('*.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        if record['status'] != 'ok':
            raise ValueError(f'Incomplete response in {path.name}')
        runs = queries.setdefault(record['query_id'], {})
        repeat = record['repeat']
        if repeat in runs:
            raise ValueError(f'Duplicate run in {path.name}')
        runs[repeat] = {c['pid'] for c in record['result']['citations'] if c.get('pid')}
    return stability(queries, expected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('responses', type=Path)
    parser.add_argument('--expected', type=int, required=True)
    args = parser.parse_args()
    if args.expected < 1:
        parser.error('Positive query count required')
    print(json.dumps(evaluate(args.responses, args.expected), indent=2))
