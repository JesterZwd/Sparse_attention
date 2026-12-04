"""Pair the PV32 candidate with the checked Round 13 float M receipts."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import sys

from run_independent import PROTOCOL, digest, load_frozen_panel, read_json


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_ledger(row, geometry):
    groups = geometry['layers'] * geometry['kv_heads']
    require(row['kv_group_calls'] == row['decode_tokens'] * groups
            and row['over_budget_group_steps'] == 0 and row['read'] <= row['cap_bytes'],
            f"Invalid physical read ledger: {row['sample_id']}")


def archived_reference(repo, name, panel, policy):
    data, _ = load_frozen_panel(repo, panel)
    split = read_json(data / 'manifest.json')['splits']['test']
    with (data / split['path']).open(encoding='utf-8') as source:
        samples = [json.loads(line) for line in source]
    identities = [(r['task'], r['sample_id']) for r in samples]
    config_path = repo / panel['published_receipt']
    source = config_path.parent
    old = read_json(config_path)
    config_hash = digest(config_path)
    require(config_hash == panel['published_receipt_sha256'], 'Archived configuration changed')
    require(old['split'] == 'test' and old['context'] == panel['context'] and policy in old['policies']
            and old['decoder'] == 'greedy' and old['prefill_chunk'] == 2048
            and old['dataset']['manifest_sha256'] == panel['manifest_sha256']
            and old['dataset']['instance_sha256'] == [r['source_metadata']['instance_sha256'] for r in samples]
            and old.get('channel_mask_sha256', old.get('mask_sha256')) == panel['mask_sha256'],
            f'Archived M configuration differs: {name}')
    model = old['model'].get('files_sha256', old['model'])
    require(all(model.get(k) == v for k, v in panel['weight_sha256'].items()), 'Archived model differs')
    require(all(digest(repo / path) == sha for path, sha in old['sources'].items()),
            'Archived source revisions differ from the GPU checkout')

    receipt_path = source / 'complete.json'
    receipt = read_json(receipt_path)
    prediction_path = source / 'predictions.json'
    predictions = read_json(prediction_path)
    require(receipt['config_sha256'] == config_hash and receipt['predictions'] == len(predictions),
            'Archived completion receipt differs')
    bundles = receipt['bundles']
    require(len(bundles) == panel['prompts'], 'Archived outcome bundle count differs')
    verified = []
    for filename, sha in sorted(bundles.items()):
        path = source / 'bundles' / filename
        require(digest(path) == sha, f'Archived bundle changed: {path}')
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            verified.extend(json.load(f))
    require(predictions == verified, 'Archived predictions differ from checksummed bundles')
    rows = [r for r in predictions if r['policy'] == policy['name']
            and r.get('budget_percent', policy['budget']) == policy['budget']]
    require(len(rows) == panel['prompts'] and [(r['task'], r['sample_id']) for r in rows] == identities,
            f'Archived M rows differ from the frozen test split: {name}')
    for row in rows:
        check_ledger(row, old['geometry'])
    provenance = dict(config_sha256=config_hash, completion_sha256=digest(receipt_path),
                      predictions_sha256=digest(prediction_path), path=panel['published_receipt'],
                      gpu=old['gpu'], torch=old['torch'])
    return old, rows, provenance


def summary(rows):
    read = sum(r['read'] for r in rows)
    steps = sum(r['decode_tokens'] for r in rows)
    return dict(official_score_pct=100 * sum(r['official_score'] for r in rows) / len(rows),
                complete_correct=sum(r['complete_correct'] for r in rows),
                generated_tokens=sum(r['generated_tokens'] for r in rows),
                bytes_per_decode=read / max(1, steps), bytes_per_answer=read / len(rows),
                group_steps=sum(r['kv_group_calls'] for r in rows),
                over_budget_group_steps=sum(r['over_budget_group_steps'] for r in rows),
                logit_saturations=sum(r.get('logit_saturations', 0) for r in rows))


def main():
    protocol = read_json(PROTOCOL)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--panel', required=True, choices=protocol['panels'])
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    panel = protocol['panels'][args.panel]
    old, reference, provenance = archived_reference(args.repo, args.panel, panel, protocol['policy'])
    if args.preflight:
        print(f'{args.panel}: {len(reference)} archived M prompts and physical ledgers verified')
        return

    folder = args.output / args.panel / 'uint16'
    config_path = folder / 'config.json'
    config = read_json(config_path)
    require(config['panel'] == args.panel and config['pv_exp_steps'] == 32
            and config['route'] == 'uint16' and config['split'] == 'test'
            and config['protocol_sha256'] == digest(PROTOCOL)
            and config['manifest_sha256'] == panel['manifest_sha256']
            and config['mask_sha256'] == panel['mask_sha256']
            and config['model'] == old['model'].get('files_sha256', old['model'])
            and config['torch'] == old['torch'] and config['geometry'] == old['geometry']
            and config['policy'] == protocol['policy'] and config['prefill_chunk'] == old['prefill_chunk'],
            'Candidate and archived reference have different inputs')
    predictions_path = folder / 'predictions.json'
    fixed = read_json(predictions_path)
    require(len(fixed) == len(reference)
            and [(r['task'], r['sample_id']) for r in fixed] == [(r['task'], r['sample_id']) for r in reference],
            'Candidate outcomes do not cover the frozen reference')
    for row in fixed:
        check_ledger(row, config['geometry'])

    sys.path.insert(0, str(args.repo.resolve()))
    from gqa_probe.paired_statistics import paired_bootstrap

    paired = [dict(row, method=route)
              for route, rows in (('reference', reference), ('uint16', fixed)) for row in rows]
    ci = paired_bootstrap(paired, 'reference', 'uint16', 'official_score',
                          confidence=protocol['confidence'], seed=protocol['bootstrap_seed'],
                          repetitions=protocol['bootstrap_repetitions'])
    result = dict(panel=args.panel, prompts=len(fixed), reference=summary(reference),
                  uint16=summary(fixed), delta_pp=100 * ci['point_delta'],
                  ci95_pp=[100 * ci['ci_low'], 100 * ci['ci_high']],
                  margin_pp=protocol['noninferiority_margin_pp'],
                  passes_noninferiority=ci['ci_low'] >= protocol['noninferiority_margin_pp'] / 100,
                  reference_source=provenance, candidate_config_sha256=digest(config_path),
                  candidate_predictions_sha256=digest(predictions_path), protocol_sha256=digest(PROTOCOL))
    output = args.output / f'{args.panel}.archived-reference.paired.json'
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    tmp.replace(output)
    print(output)


if __name__ == '__main__':
    main()
