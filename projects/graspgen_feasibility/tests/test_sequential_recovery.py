"""Fallback IK retains original continuity and does not change its caller's start."""
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pybullet as p
from simulation.planning import PlanningError
from simulation.sequential_recovery import enable_multistart, activate_target, load_step_candidate


class SequentialRecoveryTests(unittest.TestCase):
    def test_alternate_batch_still_rejects_wrong_scene(self):
        setting={'target':'goal','candidate_id':0,'candidate_root':'alternate'}
        with patch('simulation.sequential_recovery.load_scene',return_value=SimpleNamespace(fingerprint='wrong')), \
             patch('simulation.sequential_recovery.validate_candidate_source') as validate, \
             patch('simulation.sequential_recovery.SceneSpec',return_value=SimpleNamespace(fingerprint='correct')):
            with self.assertRaisesRegex(ValueError,'does not match'):
                load_step_candidate(SimpleNamespace(data={}),setting,'default')
        self.assertIn('alternate',str(validate.call_args.args[0]))

    def test_negative_id_does_not_select_last_grasp(self):
        with TemporaryDirectory() as temp:
            folder=Path(temp)/'goal/candidates';folder.mkdir(parents=True)
            np.savez(folder/'candidates.npz',scores=[.8],poses_world_m=np.eye(4)[None])
            spec=SimpleNamespace(data={},fingerprint='same')
            with patch('simulation.sequential_recovery.load_scene',return_value=spec), \
                 patch('simulation.sequential_recovery.validate_candidate_source'), \
                 patch('simulation.sequential_recovery.SceneSpec',return_value=spec):
                with self.assertRaisesRegex(ValueError,'outside source batch'):
                    load_step_candidate(spec,{'target':'goal','candidate_id':-1,'candidate_root':temp},'default')

    def test_parked_body_keeps_achieved_pose_without_residual_drift(self):
        client=p.connect(p.DIRECT)
        try:
            shape=p.createCollisionShape(p.GEOM_CYLINDER,radius=.03,height=.1)
            parked=p.createMultiBody(.09,shape,basePosition=[.3,.3,.1])
            target=p.createMultiBody(0,shape,basePosition=[.6,0,.1])
            p.resetBaseVelocity(parked,[.001,.002,0],[0,0,.01])
            pose=p.getBasePositionAndOrientation(parked)
            activate_target({'parked':parked,'target':target},'target',.09)
            for _ in range(50):
                p.stepSimulation()
            self.assertEqual(p.getBasePositionAndOrientation(parked),pose)
            self.assertEqual(p.getBaseVelocity(parked),((0.,0.,0.),(0.,0.,0.)))
            self.assertTrue(all(value>0 for value in p.getDynamicsInfo(target,-1)[2]))
        finally:
            p.disconnect(client)

    def test_fallback_retains_real_previous_pose(self):
        calls=[]
        def inverse(position,orientation,seed):
            calls.append(np.asarray(seed).copy())
            if len(calls)==1:
                raise PlanningError('ik_unreachable')
            return np.full(6,.1)
        scene=SimpleNamespace(ik=inverse,limits=np.array([[-2*np.pi,2*np.pi]]*6))
        events=enable_multistart(scene,np.zeros(6))
        previous=np.zeros(6)
        answer=scene.ik([0,0,0],[0,0,0,1],previous)
        np.testing.assert_array_equal(previous,np.zeros(6))
        np.testing.assert_array_equal(calls[0],previous)
        np.testing.assert_array_equal(answer,np.full(6,.1))
        self.assertEqual(events[0]['accepted_seed_index'],1)

    def test_all_alternate_solutions_cannot_bypass_jump_limit(self):
        count=[]
        def inverse(*args):
            count.append(1)
            return np.full(6,3.5)
        scene=SimpleNamespace(ik=inverse,limits=np.array([[-2*np.pi,2*np.pi]]*6))
        enable_multistart(scene,np.zeros(6))
        with self.assertRaisesRegex(PlanningError,'ik_branch_discontinuity'):
            scene.ik([0,0,0],[0,0,0,1],np.zeros(6))
        self.assertEqual(len(count),33)


if __name__=='__main__':
    unittest.main()
