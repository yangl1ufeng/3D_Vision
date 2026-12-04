"""Decision/evidence regressions; synthetic tests do not claim task success rates."""
import copy
import unittest

import numpy as np

from simulation.observation_ranking import evidence, project_evidence, rank_candidates
from simulation.graspgen_bridge import T_G_TCP
from simulation.clearing_lookahead import conditioned_graph, search, joint_travel


def view(depth=1., availability=1., transform=None):
    return dict(depth=np.full((101, 101), depth), availability=np.full((101, 101), availability),
                intrinsic=dict(fx=100., fy=100., cx=50., cy=50.),
                T_camera_table=np.eye(4) if transform is None else transform)


def candidate(cid=0, score=.8):
    return dict(candidate_id=cid, score=score, tcp_pose_robot_m=np.eye(4).tolist())


class ObservationTests(unittest.TestCase):
    def test_free_occluded_surface_missing_and_camera_direction(self):
        points=np.array([[0,0,1], [0,0,.8], [0,0,1.2], [5,0,1], [0,0,-1]])
        e=project_evidence(points,view(),.008)
        np.testing.assert_array_equal(e['surface'],[1,0,0,0,0])
        np.testing.assert_array_equal(e['free'],[0,1,0,0,0])
        np.testing.assert_array_equal(e['occluded'],[0,0,1,0,0])
        np.testing.assert_array_equal(e['missing'],[0,0,0,1,1])
        transform=np.eye(4);transform[2,3]=1
        self.assertTrue(project_evidence(np.zeros((1,3)),view(transform=transform),.008)['surface'][0])

    def test_occluded_second_view_is_not_a_contradiction(self):
        points=np.array([[0.,0.,1.]])
        single=evidence(points,[view()],.008)
        hidden=evidence(points,[view(),view(.8)],.008)
        contradictory=evidence(points,[view(),view(1.2)],.008)
        self.assertEqual(single['confidence'][0],hidden['confidence'][0])
        self.assertEqual(hidden['contradiction'][0],0)
        self.assertLess(contradictory['confidence'][0],hidden['confidence'][0])
        self.assertFalse(contradictory['known_free'][0])

    def test_missing_depth_cannot_supply_free_space_or_confidence(self):
        points=np.array([[0.,0.,1.]])
        for depth in (0.,np.nan,np.inf):
            result=evidence(points,[view(depth)],.008)
            self.assertFalse(result['known_free'][0])
            self.assertEqual(result['confidence'][0],0.)
        self.assertAlmostEqual(evidence(points,[view(availability=.3)],.008)['confidence'][0],.3)

    def test_worse_observation_changes_rank_without_altering_pose_or_raw_score(self):
        # Two otherwise identical grasps, each has a different measured patch.
        x=np.r_[np.linspace(-.045,-.035,20),np.linspace(.035,.045,20)]
        points=np.column_stack([x,np.zeros(40),np.ones(40)])
        points=np.vstack([points,points+[.25,0,0]])
        grasp=np.eye(4);grasp[2,3]=.8
        a={**candidate(1,.9),'tcp_pose_robot_m':(grasp@T_G_TCP).tolist()}
        grasp[0,3]=.25
        b={**candidate(2,.89),'tcp_pose_robot_m':(grasp@T_G_TCP).tolist()}
        observation=view();observation['availability'][:,:65]=.1
        original=copy.deepcopy([a,b])
        rows=rank_candidates([a,b],points,np.zeros(3),[observation],
                             dict(contact_weight=2.,approach_weight=0.))
        self.assertEqual(rows[0]['candidate_id'],2)
        self.assertEqual([a,b],original)
        for row in rows:
            source=original[row['candidate_id']-1]
            self.assertEqual(row['tcp_pose_robot_m'],source['tcp_pose_robot_m'])
            self.assertEqual(row['score'],source['score'])
            self.assertTrue(all(row['observation']['contact_points_per_side']))


class LookaheadTests(unittest.TestCase):
    def test_conditioning_does_not_mutate_original_graph_or_erase_other_blockers(self):
        graph={'g':[dict(candidate(1),status='blocked',blockers=['a','b'])]}
        self.assertEqual(conditioned_graph(graph,{'a'})['g'][0]['blockers'],['b'])
        self.assertEqual(conditioned_graph(graph,{'a','b'})['g'][0]['status'],'direct')
        self.assertEqual(graph['g'][0]['blockers'],['a','b'])

    def test_selects_cheaper_complete_plan_not_first_locally_successful_move(self):
        initial={'history':[]}
        def proposals(graph,moved,state):
            names=['expensive','cheap'] if not moved else ['goal']
            for name in names:
                yield dict(target=name,drop_xy_robot_m=[0,0]),candidate(),dict(target=name)
        def simulate(state,setting,c,index,seconds):
            history=state['history']+[setting['target']]
            travel=100 if history[0]=='expensive' else 1
            return dict(task_success=True, final_state={'history':history},
                        planning_records=[{'joint_path':[[0]*6,[travel]*6]}])
        report=search(initial,{},['goal'],set(),dict(max_clear_moves=1,beam_width=2),20,
                      proposals,simulate,lambda result:None)
        self.assertEqual(len(report['complete_plans']),2)
        self.assertEqual(report['selected_plan']['plan'][0]['setting']['target'],'cheap')
        self.assertEqual(initial,{'history':[]})

    def test_dead_end_and_exhaustion_never_authorize_first_successful_action(self):
        def proposals(graph,moved,state):
            name='clear' if not moved else 'goal'
            yield dict(target=name,drop_xy_robot_m=[0,0]),candidate(),{}
        def simulate(state,setting,c,index,seconds):
            return dict(task_success=setting['target']=='clear',final_state={},failure_stage='lift')
        for budget in (1,10):
            report=search({}, {}, ['goal'],set(),dict(max_clear_moves=1),budget,
                          proposals,simulate,lambda result:None)
            self.assertIsNone(report['selected_plan'])
            self.assertLessEqual(len(report['attempts']),budget)
        self.assertEqual(report['status'],'budget_or_search_exhausted')

    def test_full_action_failure_discovers_blocker_in_same_node(self):
        graph={'goal':[dict(candidate(),status='direct',blockers=[])],
               'hidden':[dict(candidate(),status='direct',blockers=[])]}
        def proposals(current,moved,state):
            row=current['goal'][0]
            name='hidden' if row['status']=='blocked' and 'hidden' not in moved else 'goal'
            yield dict(target=name,drop_xy_robot_m=[0,0]),candidate(),{}
        def simulate(state,setting,c,index,seconds):
            if setting['target']=='goal' and not state.get('cleared'):
                return dict(task_success=False,failure_stage='lift',blocker='hidden')
            return dict(task_success=True,final_state={'cleared':True})
        report=search({},graph,['goal'],set(),dict(max_clear_moves=1),10,proposals,simulate,
                      lambda result:result.get('blocker'))
        self.assertIsNotNone(report['selected_plan'])
        self.assertEqual([a['target'] for a in report['attempts']],['goal','hidden','goal'])
        self.assertEqual(graph['goal'][0]['status'],'direct')

    def test_changed_unmoved_target_is_not_reused(self):
        def proposals(*args):
            yield dict(target='goal',drop_xy_robot_m=[0,0]),candidate(),{}
        def simulate(*args):
            self.fail('Moved target must not be previewed with old candidates')
        result=search({}, {}, ['goal'],set(),{},10,proposals,simulate,lambda result:None,
                      state_is_valid=lambda state,name:False)
        self.assertIsNone(result['selected_plan'])
        self.assertEqual(result['attempts'],[])

    def test_budget_timeout_and_missing_final_state(self):
        def proposals(*args):
            for i in range(20):
                yield dict(target='goal',drop_xy_robot_m=[0,0]),candidate(i),{}
        result=search({}, {}, ['goal'],set(),{},3,proposals,
                      lambda *args:dict(task_success=False,failure_stage='preview_budget'),lambda result:None)
        self.assertEqual(len(result['attempts']),3)
        with self.assertRaisesRegex(ValueError,'attained final state'):
            search({}, {}, ['goal'],set(),{},3,proposals,
                   lambda *args:dict(task_success=True),lambda result:None)

    def test_joint_cost_includes_home_and_rejects_bad_settings(self):
        self.assertEqual(joint_travel(dict(planning_records=[dict(joint_path=[[0,0],[1,2]])],
                                         return_home=dict(joint_path_rad=[[1,2],[0,0]]))),6.)
        with self.assertRaises(ValueError):
            search({}, {}, ['goal'],set(),dict(beam_width=0),1,None,None,None)


if __name__=='__main__':
    unittest.main()
