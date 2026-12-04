"""Run and report the frozen CoMRAD fixed-attention test panels."""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / 'independent_protocol.json'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        digestor = sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            digestor.update(block)
        return digestor.hexdigest()


def load_frozen_panel(repo, panel, *, data_override=None):
    data = data_override or repo / panel['data']
    paths = dict(manifest=data / 'manifest.json', mask=repo / panel['mask'])
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing frozen inputs: ' + ', '.join(missing))
    for name, path in paths.items():
        if digest(path) != panel[f'{name}_sha256']:
            raise ValueError(f'Frozen {name} digest differs: {path}')
    manifest = read_json(paths['manifest'])
    split = manifest['splits']['test']
    rows_path = data / split['path']
    if split['count'] != panel['prompts'] or digest(rows_path) != split['sha256']:
        raise ValueError(f'Frozen test rows differ: {rows_path}')
    return data, paths['mask']


def run(panel_name, panel, route, repo, output, data_override):
    data, expected_mask = load_frozen_panel(repo, panel, data_override=data_override)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('This registered BF16 model and affine32 route require CUDA')

    import fixed_backend as fx
    from gqa_probe.paired_statistics import score_prediction
    from gqa_probe.round13_comrad import M
    from gqa_probe.round13_models import prefill_generic
    from gqa_probe.ruler_experiment import _sha, _write_json
    from gqa_probe.ruler_inference import generate_from_prefill
    from run_calibration import load_rows, model_setup, prefix_layers, prompt_bundle, r13, read_bundle, seal

    loader = 'llama_32k' if panel_name.startswith('llama') else panel_name
    manifest, context, rows = load_rows(data, 'test')
    if context != panel['context'] or len(rows) != panel['prompts']:
        raise ValueError('Frozen panel geometry differs')
    bits = None if route == 'reference' else int(route[4:])
    if bits is not None:
        fx.install_cache()
    with torch.inference_mode():
        model, tokenizer, eos, files, mask_path, masks = model_setup(loader, manifest)
        model_hashes = files.get('files_sha256', files)
        if any(model_hashes.get(k) != value for k, value in panel['weight_sha256'].items()):
            raise ValueError('The loaded model does not match the published test panel')
        if mask_path.resolve() != expected_mask.resolve():
            raise ValueError('Loaded channel mask differs from the frozen mask')
        geom = r13.geometry(model.config)
        block = asdict(M)
        if block != read_json(PROTOCOL)['policy']:
            raise ValueError('The registered 112 B M workpoint differs')
        samples = [row['sample_id'] for row in rows]
        output.mkdir(parents=True, exist_ok=True)
        config = dict(panel=panel_name, split='test', route=route, samples=samples, context=context,
                      protocol_sha256=digest(PROTOCOL), runner_sha256=digest(Path(__file__)),
                      manifest_sha256=panel['manifest_sha256'], mask_sha256=panel['mask_sha256'],
                      model=model_hashes, geometry=geom, policy=block, torch=str(torch.__version__),
                      backend_sha256=_sha(Path(fx.__file__)), pv_exp_steps=32 if bits else None,
                      prefill_chunk=2048)
        seal(output / 'config.json', config)
        predictions = []
        for index, row in enumerate(rows, 1):
            path = output / 'bundles' / f'{index:04d}.json.gz'
            if not path.is_file():
                print(f'{panel_name} {route} {index}/{len(rows)}', flush=True)
                state = (prefill_generic(model, row['input_ids'], max_new_tokens=row['max_new_tokens'])
                         if loader == 'llama_32k' else r13.make_prefill(loader, model, row, 4))
                if bits is None:
                    item = r13.evaluate(M, model, tokenizer, eos, state, row, masks, geom)
                else:
                    attention = fx.FixedAttention(M, prefix_layers(state, M, masks), masks, r13.gold_spans(row),
                                                  cache=state.cache, bits=bits, pv_exp_steps=32,
                                                  fixture_dir=None, prompt=index, layers=geom['layers'])
                    generated = generate_from_prefill(model, state, row['max_new_tokens'], eos, attention)
                    answer = tokenizer.decode(generated.token_ids, skip_special_tokens=True)
                    answer = re.sub(r'[\x00-\x1f]', '\n', answer.strip()).strip()
                    item = dict(sample_id=row['sample_id'], task=row['task'], policy=M.name,
                                **score_prediction(answer, row['references']), output_ids=generated.token_ids,
                                generated_tokens=len(generated.token_ids), decode_tokens=len(generated.token_ids)-1,
                                **generated.attention_stats)
                    del attention
                del state
                prompt_bundle(path, item)
            item = read_bundle(path)
            if item['sample_id'] != row['sample_id'] or item['task'] != row['task']:
                raise ValueError(f'Prompt bundle differs from the registered identity: {path}')
            if (item['kv_group_calls'] != item['decode_tokens'] * geom['layers'] * geom['kv_heads']
                    or item.get('over_budget_group_steps', 0) or item['read'] > item['cap_bytes']):
                raise ValueError(f'Incomplete or over-cap physical ledger: {path}')
            predictions.append(item)
        _write_json(output / 'predictions.json', predictions)


def report(protocol, panels, output):
    from gqa_probe.paired_statistics import paired_bootstrap
    from gqa_probe.ruler_experiment import _write_json

    results = {}
    for panel_name in panels:
        routes = {}
        paired_rows = []
        base = None
        for route in protocol['routes']:
            folder = output / panel_name / route
            config, rows = (read_json(folder / filename) for filename in ('config.json', 'predictions.json'))
            if config['protocol_sha256'] != digest(PROTOCOL) or config['panel'] != panel_name:
                raise ValueError(f'Unexpected protocol receipt: {folder}')
            expected_steps = None if route == 'reference' else 32
            if config['route'] != route or config['pv_exp_steps'] != expected_steps or config['split'] != 'test':
                raise ValueError(f'Unexpected route receipt: {folder}')
            match = {key: val for key, val in config.items() if key not in ('route', 'pv_exp_steps')}
            if base is None:
                base = match
            if match != base or [item['sample_id'] for item in rows] != config['samples']:
                raise ValueError(f'Routes do not share frozen inputs: {folder}')
            if len(rows) != protocol['panels'][panel_name]['prompts']:
                raise ValueError(f'Incomplete panel: {folder}')
            read = sum(item['read'] for item in rows)
            steps = sum(item['decode_tokens'] for item in rows)
            routes[route] = dict(official_score_pct=100 * sum(item['official_score'] for item in rows)/len(rows),
                                 complete_correct=sum(item['complete_correct'] for item in rows),
                                 generated_tokens=sum(item['generated_tokens'] for item in rows),
                                 bytes_per_decode=read / max(1, steps), bytes_per_answer=read / len(rows),
                                 group_steps=sum(item['kv_group_calls'] for item in rows),
                                 over_budget_group_steps=sum(item.get('over_budget_group_steps', 0) for item in rows),
                                 logit_saturations=sum(item.get('logit_saturations', 0) for item in rows))
            paired_rows.extend(dict(item, method=route) for item in rows)
        for route in protocol['routes'][1:]:
            ci = paired_bootstrap(paired_rows, 'reference', route, 'official_score',
                                  confidence=protocol['confidence'], repetitions=protocol['bootstrap_repetitions'],
                                  seed=protocol['bootstrap_seed'])
            routes[route].update(delta_pp=100 * ci['point_delta'], ci95_pp=[100 * ci['ci_low'], 100 * ci['ci_high']],
                                 passes_noninferiority=ci['ci_low'] >= protocol['noninferiority_margin_pp']/100
                                 and not routes[route]['over_budget_group_steps'])
        results[panel_name] = routes
    destination = output / ('paired.json' if len(panels) != 1 else f'{panels[0]}.paired.json')
    _write_json(destination, results)
    print(destination)


def main():
    protocol = read_json(PROTOCOL)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path, help='Sparse_attention checkout with frozen data')
    parser.add_argument('--panel', choices=protocol['panels'])
    parser.add_argument('--route', choices=protocol['routes'])
    parser.add_argument('--data', type=Path, help='Alternate location for the same frozen manifest and rows')
    parser.add_argument('--output', type=Path, default=HERE / 'results' / 'independent_pv32')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--report', action='store_true')
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.output.resolve()
    data_override = args.data.resolve() if args.data else None
    if not (repo / 'gqa_probe').is_dir():
        parser.error('expected a Sparse_attention checkout with gqa_probe')
    if args.report:
        sys.path.insert(0, str(repo))
        report(protocol, [args.panel] if args.panel else list(protocol['panels']), output)
    elif args.panel is None or (not args.preflight and args.route is None):
        parser.error('specify --panel and --route, or use --preflight with --panel')
    elif args.preflight:
        load_frozen_panel(repo, protocol['panels'][args.panel], data_override=data_override)
        print(f'{args.panel}: frozen dataset and channel mask hashes verified')
    else:
        sys.path.insert(0, str(repo))
        os.chdir(repo)
        run(args.panel, protocol['panels'][args.panel], args.route, repo,
            output / args.panel / args.route, data_override)


if __name__ == '__main__':
    main()
