"""Opt-in L2 integration fixture, NOT an unbiased algorithm benchmark.

Uses explicitly historical candidates to exercise real chained previews and
continuous execution quickly. Full ablations use innovation_experiment instead.
"""
import argparse
import json
from pathlib import Path
import time

import pybullet as p

from simulation.automatic_clearing import (PROJECT, prepare_candidates, physical_state,
    install_sync, screen_all, choose_lookahead, write)
from simulation.audit_automatic_clearing import audit_lookahead
from simulation.reconstructed_animation import RecordedDemo, add_measured_bodies, save_gif
from simulation.scene_spec import load_scene, digest
from simulation.sequential_recovery import enable_multistart, step


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter()
    config=json.loads((PROJECT/'configs/innovation_L2.json').read_text())
    config['observation_ranking']['enabled']=True
    config['lookahead'].update(enabled=True,max_successors_per_node=2,max_trials_per_node=6,max_seconds=600)
    write(out/'config.json',config)
    spec=load_scene(PROJECT/config['scene'])
    candidates,root=prepare_candidates(config,spec,out)
    # Historical regression fixture, deliberately disclosed, never used by the
    # production planner or by the four-way ablation runner.
    fixture={'cup':{38},'milk':{33},'VE':{67,190},'lotion':set(),'pill':set()}
    candidates={name:[r for r in rows if r['candidate_id'] in fixture[name]] for name,rows in candidates.items()}
    write(out/'fixture.json',dict(candidate_ids={k:sorted(v) for k,v in fixture.items()},
        scope='Historical known candidates plus a failed alternative; integration regression only, not search success rate.',
        source_sha256={name:digest(PROJECT/name) for name in ('simulation/automatic_clearing.py',
            'simulation/observation_ranking.py','simulation/clearing_lookahead.py','simulation/sequential_recovery.py')}))
    demo=RecordedDemo(out)
    frames=[]
    try:
        add_measured_bodies(demo,spec.geometry,'measured',spec)
        demo.adapter.reset_fingers(0)
        install_sync(demo);enable_multistart(demo.scene,demo.adapter.home)
        graph=screen_all(demo,spec,candidates,set(),out)
        initial=physical_state(demo)
        decision={'attempts':[]}
        selected=choose_lookahead(demo,spec,graph,['VE'],set(),config,out,initial,30,decision)
        assert physical_state(demo)==initial,'Preview changed execution state'
        report=json.loads((out/'lookahead.json').read_text())
        if not selected:
            write(out/'integration_result.json',dict(passed=False,stage='search',previews=len(report['attempts']),
                                                     elapsed_seconds=time.perf_counter()-began))
            return 1
        setting,candidate,action=selected
        decision['selected']={'setting':setting,'candidate_id':candidate['candidate_id'],'reason':action}
        write(out/'decision.json',decision)
        audit_lookahead(decision,['VE'],[],json.loads(json.dumps(initial['poses'])))
        results=[]
        for index,entry in enumerate(report['selected_plan']['plan'],1):
            result=step(demo,spec,entry['setting'],entry['candidate'],out/f'execution_{index:02d}')
            frames.extend(demo.frames)
            results.append({k:result.get(k) for k in ('target','candidate_id','task_success','hold_min_lift_m',
                'hold_both_fingers_contact_fraction','failure_stage','error')})
            if not result['task_success']:
                break
        passed=bool(results and results[-1]['target']=='VE' and all(r['task_success'] for r in results))
        manifest=json.loads((out/'candidate_manifest.json').read_text())
        preserved=all(digest(root/name/'candidates/candidates.npz')==record['sha256']
                      for name,record in manifest['objects'].items())
        assert preserved
        save_gif(frames,out/'sequence.gif')
        result=dict(passed=passed,previews=len(report['attempts']),complete_plans=len(report['complete_plans']),
                    selected_cost=report['selected_plan']['cost'],steps=results,
                    source_candidates_unchanged=preserved,elapsed_seconds=time.perf_counter()-began,
                    scope='Reduced historical candidate fixture; not a full-pool automatic success or comparative benefit.')
        write(out/'integration_result.json',result)
        print(json.dumps(result,indent=2))
        return 0 if passed else 1
    finally:
        demo.scene.close();p.disconnect(demo.client)


if __name__=='__main__':
    raise SystemExit(main())
