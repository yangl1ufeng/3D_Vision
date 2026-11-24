"""Decision-level regressions independent of saved L1 success records."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from simulation.automatic_clearing import (footprint, parking_options, relevant_actions,
    path_blockers, preview_blocker, parking_preserves_goal_paths)
from simulation.automatic_clearing import run
from simulation.planning import PlanningError


def row(status, blockers=(), cid=1, score=.8):
    return dict(status=status,blockers=list(blockers),candidate_id=cid,score=score)


class AutomaticClearingTests(unittest.TestCase):
    def test_invalid_initial_geometry_stops_before_inference_or_execution(self):
        spec=SimpleNamespace(geometry={'objects':{'goal':{}}})
        with TemporaryDirectory() as temp, \
             patch('simulation.automatic_clearing.load_scene',return_value=spec), \
             patch('inspect_reconstructed_scene.inspect',return_value={'initial_modeled_scene_passed':False}), \
             patch('simulation.automatic_clearing.prepare_candidates') as inference, \
             patch('simulation.automatic_clearing.RecordedDemo') as execution:
            result=run({'scene':'test_scene.json'},Path(temp)/'run')
        self.assertEqual(result['status'],'needs_scene_reconstruction')
        self.assertFalse(result['grasp_executed'])
        inference.assert_not_called()
        execution.assert_not_called()

    def test_candidate_only_mode_labels_invalid_geometry_and_never_executes(self):
        spec=SimpleNamespace(geometry={'objects':{'goal':{}}})
        with TemporaryDirectory() as temp, \
             patch('simulation.automatic_clearing.load_scene',return_value=spec), \
             patch('inspect_reconstructed_scene.inspect',return_value={'initial_modeled_scene_passed':False}), \
             patch('simulation.automatic_clearing.prepare_candidates',return_value=({'goal':[{}]},Path(temp))), \
             patch('simulation.automatic_clearing.RecordedDemo') as execution:
            result=run({'scene':'test_scene.json','prepare_only':True},Path(temp)/'run')
        self.assertEqual(result['status'],'prepared_scene_invalid')
        self.assertEqual(result['candidate_counts'],{'goal':1})
        self.assertFalse(result['grasp_executed'])
        execution.assert_not_called()

    def test_parking_rejects_new_path_blockage_and_restores_private_query(self):
        env=[('table',0),('pedestal',1),('move_me',2)]
        position=[]
        scene=SimpleNamespace(environment=env,configure=lambda stage:None,
              sync=lambda:position.clear(),b=SimpleNamespace(
                  resetBasePositionAndOrientation=lambda body,xyz,quat:position.append(xyz)))
        demo=SimpleNamespace(scene=scene,object_bodies={'move_me':20})
        graph={'goal':[{**row('blocked',['move_me']),
                       'path':{'pregrasp_path_rad':[[0]*6,[.1]*6],'approach_path_rad':[[.1]*6,[.2]*6]}}]}
        def validate(*args):
            if position[-1][0]>.5:
                raise PlanningError('parked body blocks goal')
        with patch('simulation.automatic_clearing.configure_query'), \
             patch('simulation.automatic_clearing.p.getBasePositionAndOrientation',return_value=([.5,0,.05],[0,0,0,1])), \
             patch('simulation.automatic_clearing.validate_path',side_effect=validate):
            self.assertFalse(parking_preserves_goal_paths(demo,None,graph,['goal'],set(),'move_me',[.7,.2])[0])
            self.assertTrue(parking_preserves_goal_paths(demo,None,graph,['goal'],set(),'move_me',[.2,.2])[0])
        self.assertEqual(position,[])
        self.assertEqual(scene.environment,env)

    def test_lift_payload_blocker_but_not_table_or_ik_triggers_clearing(self):
        result={'planning_records':[{'status':'rejected','collision':
                {'kind':'payload_collision','object':'neighbor'}}]}
        self.assertEqual(preview_blocker(result,{'goal','neighbor'}),'neighbor')
        result['planning_records'][0]['collision']['object']='table'
        self.assertIsNone(preview_blocker(result,{'goal','neighbor'}))
        self.assertIsNone(preview_blocker({'error':'ik_unreachable'},{'goal','neighbor'}))

    def test_arbitrary_names_and_transitive_blockers(self):
        graph={'goal':[row('blocked',['inner'])], 'inner':[row('blocked',['outer'])],
               'outer':[row('direct')], 'unrelated':[row('direct')]}
        actions=relevant_actions(graph,['goal'],set())
        self.assertEqual([a['target'] for a in actions],['outer'])
        self.assertEqual(actions[0]['unlocks'][0]['target'],'inner')

    def test_alternative_candidate_and_cycle_do_not_deadlock(self):
        graph={'a':[row('blocked',['b']),row('blocked',['c'],2)],
               'b':[row('blocked',['a'])], 'c':[row('direct')]}
        self.assertEqual([a['target'] for a in relevant_actions(graph,['a'],set())],['c'])
        self.assertEqual(relevant_actions(graph,['a'],{'c'}),[])

    def test_direct_goal_precedes_clearing_and_obstacles_stay_retained(self):
        graph={'a':[row('direct')], 'b':[row('blocked',['c'])], 'c':[row('direct')]}
        self.assertEqual([a['target'] for a in relevant_actions(graph,['a','b'],set())],['a','c'])
        self.assertEqual(relevant_actions({'b':[row('rejected')]},['b'],set()),[])

    def test_grid_respects_table_rotated_box_occupied_and_reserved(self):
        objects={'box':{'shape':'box','dimensions_m':[.16,.06,.1]},
                 'parked':{'shape':'solid_cylinder_proxy','radius_m':.06}}
        spec=SimpleNamespace(data={'table':{'center_robot_m':[.55,0,0],'half_extents_m':[.45,.45,.04]}},
                             geometry={'objects':objects},drop_xy=np.array([.5,.31]))
        poses={'box':([.5,0,.05],[0,0,0,1]),'parked':([.3,.35,.05],[0,0,0,1])}
        reserved=[([.5,.31],.07)]
        slots=parking_options(spec,poses,'box',reserved)
        self.assertTrue(slots)
        radius=footprint(objects['box'])
        self.assertGreater(radius,.08)  # box diagonal covers every yaw
        for slot in slots:
            xy=np.array(slot['xy'])
            self.assertTrue(np.all(np.abs(xy-[.55,0])+radius+.05 <= .45+1e-6))
            self.assertGreaterEqual(np.linalg.norm(xy-[.3,.35]),radius+.06+.05-1e-6)
            self.assertGreaterEqual(np.linalg.norm(xy-[.5,.31]),radius+.07+.05-1e-6)

    def test_reports_all_blockers_and_restores_query_environment(self):
        env=[('table',0),('pedestal',1),('first',2),('hidden_behind_first',3),('free',4)]
        scene=SimpleNamespace(environment=env,configure=lambda stage:None,last_reason=None)
        def validate(query,path,resolution):
            name=query.environment[-1][0]
            if name in ('first','hidden_behind_first'):
                query.last_reason={'kind':'environment_collision','object':name}
                raise PlanningError(name)
        with patch('simulation.automatic_clearing.validate_path',side_effect=validate):
            evidence=path_blockers(scene,{'pregrasp_path_rad':[[0]*6,[.1]*6],
                                          'approach_path_rad':[[.1]*6,[.2]*6]},env)
        self.assertEqual(set(evidence),{'first','hidden_behind_first'})
        self.assertIs(scene.environment,env)


if __name__=='__main__':
    unittest.main()
