"""Read-only matrix inventory; an incomplete directory does not prove liveness."""
import argparse
import json
from pathlib import Path


def inspect(configs, results):
    output = dict(planned=0, complete=[], failed=[], incomplete=[], pending=[])
    for source in sorted(configs.glob('*.json')):
        output['planned'] += 1
        directory = results/source.stem
        if not directory.exists():
            output['pending'].append(source.stem)
            continue
        record = dict(name=source.stem, last_evaluation_step=None)
        evaluations = directory/'evaluations.jsonl'
        if evaluations.exists():
            # Ignore only a trailing partial write while the trainer is appending.
            lines = evaluations.read_text().splitlines()
            for index, line in enumerate(lines):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if index == len(lines)-1:
                        break
                    raise
                record['last_evaluation_step'] = row['step']
        status = directory/'status.json'
        state = json.loads(status.read_text())['status'] if status.exists() else None
        category = 'complete' if state == 'complete' else 'failed' if state == 'failed' else 'incomplete'
        output[category].append(record)
    output['counts'] = {name:len(output[name]) for name in ['complete','failed','incomplete','pending']}
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--configs',type=Path,required=True)
    parser.add_argument('--results',type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(inspect(args.configs,args.results),indent=2))
