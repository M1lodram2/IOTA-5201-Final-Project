"""Export compact IEEE LaTeX tables directly from validated raw experiments.

Default full scope requires the complete 48-run design. The explicit Hopper
preview uses only its 15 completed main/A runs and writes clearly marked files.
"""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import re
import statistics

from analyze import collect
from factorial_effects import factorial_effects
from plot_paired_effects import MAIN, NORMALIZERS, select_scope

NAMES={'sac_w256':'SAC-256', 'sac_w1024':'SAC-1024',
       'crossq_w256':'CrossQ-256', 'crossq_w1024':'CrossQ-1024',
       'sac_w256_utd4':'SAC-256, UTD 4'}
NORMS={'joint_bn':'Joint BN', 'separate_bn':'Separate BN', 'layer':'LayerNorm'}


def rounded(value, digits=0):
    """Fixed decimal places, decimal half-up, and no misleading negative zero."""
    number=Decimal(str(value)).quantize(Decimal(1).scaleb(-digits),rounding=ROUND_HALF_UP)
    if number==0:
        number=abs(number)
    return f'{number:.{digits}f}'


def cell(summary,metric,digits):
    value=summary[metric]
    return '$'+rounded(value['mean'],digits)+r'\pm'+rounded(value['sample_sd'],digits)+'$'


def summarize(runs):
    groups={}
    for run in runs:
        c=run['config']
        groups.setdefault((c['group'],c['env'],c['name']),[]).append(run)
    result={}
    for key,values in groups.items():
        values=sorted(values,key=lambda r:r['config']['seed'])
        if [r['config']['seed'] for r in values]!=[0,1,2]:
            raise ValueError(f'Exactly seeds 0/1/2 required: {key}')
        workers={r['execution_workers'] for r in values}
        if len(workers)!=1:
            raise ValueError(f'Mixed workers inside condition: {key}')
        result[key]={'execution_workers':next(iter(workers))}
        for metric in ['final','auc']:
            data=[r[metric] for r in values]
            result[key][metric]=dict(by_seed={str(i):v for i,v in enumerate(data)},
                                    mean=statistics.mean(data),sample_sd=statistics.stdev(data))
    return result


def main_table(data,digits,label,preview):
    environments=['Hopper-v4'] if preview else ['Hopper-v4','Walker2d-v4']
    mode='table' if preview else 'table*'
    lines=['% Auto-generated from validated raw episode returns. Do not hand-edit.',
           r'\begin{'+mode+r'}[t]',
           r'\caption{'+('PREVIEW: complete Hopper main/A group only. ' if preview else 'Main reproduction and critic-width study. ')+
           r'Final return and normalized AUC are mean $\pm$ sample SD across three training seeds at 300k transitions. '
           r'$q$ is the recorded queue limit; UTD is one unless stated.}',
           r'\label{'+label+'}',r'\centering',r'\small',r'\setlength{\tabcolsep}{3pt}',
           r'\begin{tabular}{l'+'rrc'*len(environments)+'}',r'\toprule']
    lines.append('Condition & '+' & '.join(r'\multicolumn{3}{c}{'+env.replace('-v4','')+'}' for env in environments)+r' \\')
    lines.append(' & '+' & '.join(r'Final return & AUC & $q$' for _ in environments)+r' \\')
    lines.append(r'\midrule')
    for name in MAIN:
        row=[NAMES[name]]
        for env in environments:
            s=data['main_A',env,name]
            row += [cell(s,'final',digits),cell(s,'auc',digits),str(s['execution_workers'])]
        lines.append(' & '.join(row)+r' \\')
    return '\n'.join(lines+[r'\bottomrule',r'\end{tabular}',r'\end{'+mode+'}',''])


def b_table(data,digits,label):
    lines=['% Auto-generated from validated raw episode returns. Do not hand-edit.',
           r'\begin{table}[t]',r'\caption{Critic normalization and batch size on Hopper. '
           r'Final return and normalized AUC are mean $\pm$ sample SD across three training seeds at 300k transitions. '
           r'Critic width is 1024, UTD is one, and $q$ denotes the queue limit.}',
           r'\label{'+label+'}',r'\centering',r'\small',r'\setlength{\tabcolsep}{3pt}',
           r'\begin{tabular}{lcrrc}',r'\toprule',r'Normalizer & $B$ & Final return & AUC & $q$ \\',r'\midrule']
    for norm in NORMALIZERS:
        for batch in [256,32]:
            s=data['B','Hopper-v4',f'{norm}_b{batch}']
            lines.append(' & '.join([NORMS[norm],str(batch),cell(s,'final',digits),cell(s,'auc',digits),str(s['execution_workers'])])+r' \\')
    return '\n'.join(lines+[r'\bottomrule',r'\end{tabular}',r'\end{table}',''])


def export(configs,results,output,scope='full',digits=0,label_prefix='tab:results',allow_mixed_concurrency=False):
    if scope not in {'full','hopper-main-a-preview'}:
        raise ValueError(f'Unknown scope: {scope}')
    if digits not in [0,1,2]:
        raise ValueError('digits must be 0, 1 or 2')
    if re.fullmatch(r'[A-Za-z][A-Za-z0-9:._-]*',label_prefix) is None:
        raise ValueError('Unsafe LaTeX label prefix')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite: {output}')
    runs,missing=collect(configs,results,allow_mixed_concurrency=allow_mixed_concurrency)
    preview=scope!='full'
    selected=select_scope(runs,missing,'hopper-main-a' if preview else 'full')
    data=summarize(selected)
    effects=factorial_effects(selected)
    main_label=label_prefix+(':preview-hopper-main' if preview else ':main')
    labels={'main':main_label}
    files={('PREVIEW_hopper_main_A.tex' if preview else 'table_main_results.tex'):
           main_table(data,digits,main_label,preview)}
    if not preview:
        labels['B']=label_prefix+':normalization'
        files['table_B_results.tex']=b_table(data,digits,labels['B'])
    raw_hashes={}
    for path in configs.glob('*.json'):
        cfg=json.loads(path.read_text(encoding='utf-8'))
        if any(r['config']==cfg for r in selected):
            raw_hashes[path.stem]=hashlib.sha256((results/path.stem/'evaluations.jsonl').read_bytes()).hexdigest()
    output.mkdir(parents=True,exist_ok=False)
    for name,body in files.items():
        (output/name).write_text(body,encoding='utf-8')
    (output/'report_table_data.json').write_text(json.dumps(dict(scope=scope,selected_runs=len(selected),
        full_matrix_complete=not missing,missing_full_matrix=missing,labels=labels,
        allow_mixed_concurrency=allow_mixed_concurrency,rounding=f'decimal ROUND_HALF_UP, {digits} places',
        condition_statistics={'/'.join(k):v for k,v in data.items()},
        predefined_factorial_effects=effects,raw_evaluation_sha256=raw_hashes),indent=2),encoding='utf-8')
    return files


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['configs','results','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--scope',choices=['full','hopper-main-a-preview'],default='full')
    p.add_argument('--digits',type=int,choices=[0,1,2],default=0)
    p.add_argument('--label-prefix',default='tab:results')
    p.add_argument('--allow-mixed-concurrency',action='store_true')
    a=p.parse_args()
    files=export(a.configs,a.results,a.output,a.scope,a.digits,a.label_prefix,a.allow_mixed_concurrency)
    print(f'Exported {len(files)} table(s); scope={a.scope}; destination={a.output}')
