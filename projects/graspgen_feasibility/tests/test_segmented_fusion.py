import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from fuse_segmented_views import fit_cylinder, refine, transform


def side(center=(0.,0.), radius=.03, height=.10):
    angles,z=np.meshgrid(np.linspace(-1.5,1.5,60),np.linspace(.005,height,35))
    return np.column_stack((center[0]+radius*np.cos(angles.ravel()),
                            center[1]+radius*np.sin(angles.ravel()),z.ravel()))


class SegmentedFusionTests(unittest.TestCase):
    def test_partial_cylinder_fit_does_not_use_bounding_box_center(self):
        points=side((.04,-.02))
        fit=fit_cylinder(points,1)
        np.testing.assert_allclose(fit['center_table_m'][:2],[.04,-.02],atol=.0005)
        self.assertAlmostEqual(fit['radius_m'],.03,delta=.0005)
        self.assertGreater(fit['fit']['lateral_support_within_5mm'],.99)
        self.assertFalse(fit['grasp_points_proxy_crop'])

    def test_top_only_observation_cannot_establish_cylinder(self):
        x,y=np.meshgrid(np.linspace(-.02,.02,35),np.linspace(-.02,.02,35))
        points=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.05)))
        with self.assertRaisesRegex(ValueError,'Insufficient lateral'):
            fit_cylinder(points,1)

    def test_one_rigid_correction_recovers_multiple_objects(self):
        error=np.eye(4);error[:3,:3]=Rotation.from_euler('xyz',[.4,-.3,.7],degrees=True).as_matrix()
        error[:3,3]=[.002,-.001,.001]
        clouds={str(i):(p,transform(p,error)) for i,p in enumerate([
            side((0,0)),side((.1,0),.02,.08),side((0,.1),.04,.12)])}
        corrected,report=refine(clouds)
        np.testing.assert_allclose(corrected@error,np.eye(4),atol=.0005)
        self.assertTrue(all(v['withheld_overlap_plane_p95_m']<.001 for v in report['objects'].values()))


if __name__=='__main__':
    unittest.main()
