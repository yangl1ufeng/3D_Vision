"""Bounded beam search over complete contact-physics actions.

The preview callback owns disposable worlds. Only a complete plan to all goals
can authorize its first action. Candidate pools, hard collision checks and the
real execution world are unchanged. Exhaustion is inconclusive, not infeasible.
"""
import copy
import time

import numpy as np


DEFAULTS = dict(beam_width=2, max_clear_moves=2, candidate_limit=12,
                parking_limit=2, max_successors_per_node=3,
                max_trials_per_node=12, motion_weight=.02,
                observation_weight=.25, max_seconds=900.)


def settings(options):
    unknown = set(options) - set(DEFAULTS) - {'enabled'}
    if unknown:
        raise ValueError(f'Unknown lookahead options: {sorted(unknown)}')
    opts = {**DEFAULTS, **{k: v for k, v in options.items() if k != 'enabled'}}
    for key in ('beam_width', 'max_clear_moves', 'candidate_limit', 'parking_limit',
                'max_successors_per_node', 'max_trials_per_node'):
        value = opts[key]
        if type(value) is not int or value < (0 if key == 'max_clear_moves' else 1):
            raise ValueError(f'Invalid lookahead {key}')
    for key in ('motion_weight', 'observation_weight', 'max_seconds'):
        if not np.isfinite(opts[key]) or opts[key] < 0 or (key == 'max_seconds' and opts[key] == 0):
            raise ValueError(f'Invalid lookahead {key}')
    return opts


def conditioned_graph(graph, moved):
    """Cleared blockers make a candidate eligible for preview, never validated."""
    result = {}
    for name, rows in graph.items():
        if name in moved:
            continue
        result[name] = []
        for row in rows:
            new = dict(row)
            if row['status'] == 'blocked':
                new['blockers'] = sorted(set(row['blockers']) - set(moved))
                if not new['blockers']:
                    new['status'] = 'direct'
            result[name].append(new)
    return result


def joint_travel(result):
    """Sum L1 joint travel in radians, including return home (not TCP metres)."""
    paths = [r.get('joint_path', []) for r in result.get('planning_records', [])]
    paths.append(result.get('return_home', {}).get('joint_path_rad', []))
    return sum(float(np.abs(np.diff(np.asarray(path), axis=0)).sum())
               for path in paths if len(path) > 1)


def search(initial_state, graph, goals, moved, options, preview_budget,
           proposals, simulate, blocker_from_result, emit=lambda report: None,
           state_is_valid=lambda state, name: True):
    """Callbacks permit decision tests without faking physics success in runs.

    proposals(graph, moved, state) -> ordered (setting, candidate, action).
    simulate(state, setting, candidate, index, remaining_seconds) -> result,
    with final_state only on a successful complete action. Every call is charged.
    """
    opts = settings(options)
    if type(preview_budget) is not int or preview_budget < 1:
        raise ValueError('Preview budget must be a positive integer')
    began = time.perf_counter()
    goals = set(goals)
    report = dict(method='complete_action_beam_v1', settings=opts, attempts=[],
                  complete_plans=[], expanded_nodes=0, status='searching',
                  budget_previews=preview_budget, beam_pruned_nodes=0)
    root = dict(state=initial_state, moved=set(moved), graph=copy.deepcopy(graph),
                plan=[], clear_count=0, travel=0., uncertainty=0., cost=0.)
    frontier = [root]
    deadline = began + opts['max_seconds']
    max_depth = opts['max_clear_moves'] + len(goals-set(moved))
    for depth in range(max_depth):
        children = []
        for node in frontier:
            if len(report['attempts']) >= preview_budget or time.perf_counter() >= deadline:
                break
            report['expanded_nodes'] += 1
            graph_here = conditioned_graph(node['graph'], node['moved'])
            tried, independent_failures = set(), set()
            successes = 0
            for _ in range(opts['max_trials_per_node']):
                if (len(report['attempts']) >= preview_budget or time.perf_counter() >= deadline
                        or successes >= opts['max_successors_per_node']):
                    break
                selected = None
                for setting, candidate, action in proposals(graph_here, node['moved'], node['state']):
                    name, cid = setting['target'], candidate['candidate_id']
                    key = (name, cid, tuple(setting['drop_xy_robot_m']))
                    if key in tried or (name, cid) in independent_failures:
                        continue
                    if name in node['moved'] or not state_is_valid(node['state'], name):
                        continue
                    if name not in goals and node['clear_count'] >= opts['max_clear_moves']:
                        continue
                    selected = setting, candidate, action, key
                    break
                if selected is None:
                    break
                setting, candidate, action, key = selected
                tried.add(key)
                index = len(report['attempts'])+1
                name, cid = setting['target'], candidate['candidate_id']
                result = simulate(node['state'], setting, candidate, index,
                                  max(.001, deadline-time.perf_counter()))
                attempt = dict(index=index, depth=depth+1, parent=[{'target':a['setting']['target'],
                               'candidate_id':a['candidate']['candidate_id'],
                               'drop_xy_robot_m':a['setting']['drop_xy_robot_m']} for a in node['plan']],
                               target=name, candidate_id=cid, drop_xy_robot_m=setting['drop_xy_robot_m'],
                               task_success=bool(result.get('task_success')),
                               failure_stage=result.get('failure_stage'), error=result.get('error'),
                               result=result.get('preview_result_path'))
                report['attempts'].append(attempt)
                if result.get('task_success'):
                    if 'final_state' not in result:
                        raise ValueError('Successful preview omitted attained final state')
                    successes += 1
                    entry = dict(setting=setting, candidate=candidate, action=action,
                                 preview_result=attempt['result'])
                    clear_count = node['clear_count']+int(name not in goals)
                    travel = node['travel']+joint_travel(result)
                    uncertainty = node['uncertainty']+candidate.get('observation', {}).get('penalty', 0.)
                    child = dict(state=result['final_state'], moved=node['moved']|{name},
                                 graph=copy.deepcopy(graph_here), plan=node['plan']+[entry],
                                 clear_count=clear_count, travel=travel, uncertainty=uncertainty,
                                 cost=clear_count+opts['motion_weight']*travel+opts['observation_weight']*uncertainty)
                    if goals <= child['moved']:
                        report['complete_plans'].append({k: child[k] for k in
                            ('plan', 'clear_count', 'travel', 'uncertainty', 'cost')})
                    else:
                        children.append(child)
                else:
                    blocker = blocker_from_result(result)
                    if blocker and blocker != name and blocker not in node['moved']:
                        # Replace the approach-only witness for this candidate.
                        # Other candidate alternatives remain available.
                        for row in graph_here.get(name, []):
                            if row.get('candidate_id') == cid:
                                row.update(status='blocked', blockers=[blocker],
                                           full_action_preview=attempt['result'])
                    if result.get('failure_stage') in ('pregrasp', 'approach', 'close', 'lift', 'hold'):
                        independent_failures.add((name, cid))
                emit(report)
        children.sort(key=lambda n: (len(goals-n['moved']), n['cost']))
        report['beam_pruned_nodes'] += max(0, len(children)-opts['beam_width'])
        frontier = children[:opts['beam_width']]
        if not frontier or len(report['attempts']) >= preview_budget or time.perf_counter() >= deadline:
            break
    report['complete_plans'].sort(key=lambda item: item['cost'])
    report.update(status='complete_plan_found' if report['complete_plans'] else 'budget_or_search_exhausted',
                  elapsed_seconds=time.perf_counter()-began,
                  deadline_reached=time.perf_counter() >= deadline,
                  selected_plan=report['complete_plans'][0] if report['complete_plans'] else None)
    emit(report)
    return report
