"""Machine-readable tables and evidence links for report/presentation assembly."""
import csv
import json


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_tables(runs, summaries, effects, output):
    seed_rows = []
    for r in runs:
        c = r['config']
        seed_rows.append(dict(group=c['group'], environment=c['env'], condition=c['name'],
                              seed=c['seed'], final_return=r['final'], normalized_auc=r['auc'],
                              training_seconds=r['train_seconds'], execution_workers=r['execution_workers'],
                              actor_parameters=r['parameters']['actor'],
                              online_critic_parameters=r['parameters']['critic'],
                              steps=c['steps'], updates=r['rows'][-1]['updates']))
    write_csv(output/'per_seed.csv', seed_rows)
    write_csv(output/'summary.csv', [
        {k:v for k,v in row.items() if not k.endswith('_by_seed')} for row in summaries])
    effect_rows = []
    for group, environments in effects.items():
        for env, metrics in environments.items():
            for metric, contrasts in metrics.items():
                for name, estimate in contrasts.items():
                    effect_rows.append(dict(group=group, environment=env, metric=metric,
                                            contrast=name, source_group_queue_limits=json.dumps({
                                                r['config']['name']:r['execution_workers'] for r in runs
                                                if r['config']['group']==('main_A' if group=='A' else 'B')
                                                and r['config']['env']==env},sort_keys=True),
                                            mean=estimate['mean'],
                                            sd=estimate['sd'], **{
                                                f'seed_{seed}':value for seed,value in estimate['by_seed'].items()}))
    write_csv(output/'factorial_effects.csv', effect_rows)
