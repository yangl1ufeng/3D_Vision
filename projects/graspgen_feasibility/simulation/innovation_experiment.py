"""Run the four ablations against one immutable, precomputed candidate pool."""
import argparse
import copy
from datetime import datetime
import json
from pathlib import Path

from .automatic_clearing import PROJECT, run, write
from .audit_automatic_clearing import audit


METHODS = {'baseline': (False, False), 'observation': (True, False),
           'lookahead': (False, True), 'combined': (True, True)}


def metrics(directory, summary):
    decisions = [json.loads(Path(path).read_text(encoding='utf-8'))
                 for path in summary.get('decisions', [])]
    attempts = [row for decision in decisions for row in decision.get('attempts', [])]
    goals = set(summary['goal_targets'])
    return dict(status=summary['status'], task_complete=summary['status']=='success',
                successful_clear_moves=sum(bool(s['task_success']) and s['target'] not in goals
                                           for s in summary['steps']),
                executed_actions=len(summary['steps']),
                failed_executions=sum(not bool(s['task_success']) for s in summary['steps']),
                preview_calls=len(attempts), preview_failures=sum(not a['task_success'] for a in attempts),
                elapsed_seconds=summary.get('elapsed_seconds'), output=str(directory))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=PROJECT/'configs/innovation_L2.json')
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    base=json.loads(args.config.read_text(encoding='utf-8-sig'))
    if not base.get('candidate_root') or base.get('prepare_only'):
        parser.error('Ablations require candidate_root and execution enabled; generate the common pool first')
    if len(set(args.methods))!=len(args.methods):
        parser.error('Methods must be unique')
    output=(args.output or PROJECT/'runs/innovation_ablation'/datetime.now().strftime('%Y%m%d_%H%M%S')).resolve()
    output.mkdir(parents=True,exist_ok=False)
    write(output/'base_config.json',base)
    records={}
    for method in args.methods:
        observation,lookahead=METHODS[method]
        config=copy.deepcopy(base)
        config.setdefault('observation_ranking',{})['enabled']=observation
        config.setdefault('lookahead',{})['enabled']=lookahead
        directory=output/method
        print('Ablation:',method,flush=True)
        summary=run(config,directory)
        records[method]=metrics(directory,summary)
        if summary['status'] in ('success','needs_review'):
            records[method]['record_audit']=audit(directory)
        write(output/'comparison.json',dict(methods=records,
            scope='One layout and fixed candidate pool; not a generalization estimate. Previews and full wall time are charged. Different methods may use less than the common preview cap.'))
        lines=['# 创新方法消融实验','',
               '| 方法 | 目标完成 | 成功清障次数 | 执行动作 | 预演次数 | 失败预演 | 总耗时（秒） |',
               '|---|---|---:|---:|---:|---:|---:|']
        for name,row in records.items():
            seconds=row['elapsed_seconds']
            lines.append(f"| {name} | {row['task_complete']} | {row['successful_clear_moves']} | {row['executed_actions']} | {row['preview_calls']} | {row['preview_failures']} | {seconds:.2f} |" if seconds is not None else f'| {name} | 配置或场景未通过 | — | — | — | — | — |')
        lines+=['','同一布局、同一候选池与硬性碰撞标准。未完成任务不能因搬动物品较少而解释为更优；成功次数不等于真实机械臂成功率。',
                '权重必须在其他布局上确定。增加独立物品布局并重复实验后，才能讨论方法收益。','']
        (output/'comparison.md').write_text('\n'.join(lines),encoding='utf-8')
    print(output)


if __name__=='__main__':
    main()
