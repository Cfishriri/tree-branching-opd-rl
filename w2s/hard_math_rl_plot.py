"""Plot measured development curves; sealed-test results stay in a separate summary."""
import argparse
import csv
import json
import math
from pathlib import Path


def read_runs(path, batch=False):
    runs = []
    for file in sorted(path.rglob('metrics.csv')) if batch else [path/'metrics.csv']:
        if any(p.name.endswith('_control') or p.name == 'control' for p in file.parents):
            continue
        manifest = json.loads((file.parent/'manifest.json').read_text(encoding='utf-8'))
        args = manifest['args']
        if args.get('preflight'):
            if batch: continue
            raise ValueError('Engineering preflight is excluded from method comparisons')
        status = json.loads((file.parent/'status.json').read_text(encoding='utf-8'))
        with file.open(encoding='utf-8',newline='') as stream:
            rows = list(csv.DictReader(stream))
        budget = args['total_tokens']
        if (status['status'] != 'completed' or status['rollout_tokens'] != budget or not rows
                or int(rows[-1]['rollout_tokens']) != budget or manifest['generated_tokens'] != budget):
            raise ValueError('Incomplete run or unequal training budget: '+str(file.parent))
        if any(not 0<=float(r['accuracy'])<=1 or any(not math.isfinite(float(r[k]))
                for k in ('accuracy','rollout_tokens','total_generated_tokens','wall_seconds'))
                or int(r['total_generated_tokens']) != int(r['rollout_tokens'])+int(r['eval_tokens']) for r in rows):
            raise ValueError('Invalid development metric or token ledger')
        final = file.parent/'final_test.json'
        final = json.loads(final.read_text(encoding='utf-8')) if final.exists() else None
        if (manifest['ledger'] != status['ledger'] or int(rows[-1]['eval_tokens'])
                +(final['generated_tokens'] if final else 0) != status['ledger']['eval_tokens']):
            raise ValueError('Final evaluation token ledger differs')
        shared = {k:v for k,v in args.items() if k not in ('output','method','seed','scorer_path','scorer_head')}
        shared.update({k:manifest.get(k) for k in ('kind','data_manifest_sha256','source_sha256',
            'actor_precision','candidate_version','eval_ids')})
        shared['train_ids'] = sorted(manifest.get('train_ids',[]))
        label = args['method']+(' / '+args['scorer_head'] if args['method']=='utility' else '')
        if runs and (shared != runs[0]['shared'] or [r['rollout_tokens'] for r in rows]
                != [r['rollout_tokens'] for r in runs[0]['rows']]):
            raise ValueError('Incomparable experiment settings or checkpoint grids')
        if any(r['label']==label and r['seed']==args['seed'] for r in runs):
            raise ValueError('Duplicate method/head/seed')
        runs.append(dict(label=label,seed=args['seed'],shared=shared,rows=rows,final=final,ledger=status['ledger']))
    if not runs: raise ValueError('No completed non-preflight RL runs')
    return runs


def plot(path, batch=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path = Path(path)
    runs = read_runs(path,batch)
    output = path/'plots'; output.mkdir(exist_ok=True)
    for key,label in [('rollout_tokens','Training generation tokens'),
            ('total_generated_tokens','Generated tokens at development checkpoints'),('wall_seconds','Wall-clock seconds')]:
        fig,ax = plt.subplots(figsize=(7,4),layout='constrained')
        for run in runs:
            ax.plot([float(r[key]) for r in run['rows']],[float(r['accuracy']) for r in run['rows']],
                'o-',label=run['label']+'; seed='+str(run['seed']))
        count = len(runs[0]['shared'].get('eval_ids') or [])
        ax.set(xlabel=label,ylabel=f'Development accuracy (n={count})',ylim=(0,1),
            title='SYNTHETIC ENGINEERING SMOKE' if runs[0]['shared']['kind']=='synthetic_smoke' else 'RL development evaluation')
        ax.grid(alpha=.2); ax.legend(fontsize=8)
        for extension in ('png','svg'): fig.savefig(output/f'accuracy_vs_{key}.{extension}',dpi=150)
        plt.close(fig)
    for name,data in [('development_summary',[dict(label=r['label'],seed=r['seed'],
            final_checkpoint=r['rows'][-1],final_ledger=r['ledger']) for r in runs]),
            ('final_test_summary',[dict(label=r['label'],seed=r['seed'],sealed_test=r['final']) for r in runs if r['final']])]:
        (output/(name+'.json')).write_text(json.dumps(data,indent=2),encoding='utf-8')
    return output


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--run',type=Path); group.add_argument('--root',type=Path)
    args = parser.parse_args()
    plot(args.root or args.run,batch=args.root is not None)
