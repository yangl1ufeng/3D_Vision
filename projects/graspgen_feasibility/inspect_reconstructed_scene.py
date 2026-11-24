"""Load all named proxies in PyBullet, inspect initial contacts, and render.

No grasp is commanded. These checks establish scene-loading compatibility only.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import pybullet as p

from simulation.scene_spec import load_scene, SceneSpec
from simulation.reconstructed_scene import add_box, add_proxy
from simulation.ur5_robotiq import UR5Robotiq140
from simulation.planning import CollisionScene
from simulation.graspgen_bridge import verify_mapping


def inspect(scene_path, output):
    spec = load_scene(scene_path)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    client = p.connect(p.DIRECT)
    try:
        robot = UR5Robotiq140()
        for name in ('table', 'pedestal'):
            item = spec.data[name]
            add_box(item['center_robot_m'], item['half_extents_m'], [.72,.75,.78,1])
        colors = [[.23,.47,.8,1],[.95,.5,.16,1],[.25,.65,.35,1],[.85,.25,.3,1],[.65,.4,.8,1]]
        bodies = {name: add_proxy(item, spec.offset, colors[index % len(colors)])
                  for index,(name,item) in enumerate(spec.geometry['objects'].items())}
        overlaps = []
        names = list(bodies)
        for i,first in enumerate(names):
            for second in names[i+1:]:
                distances = [float(c[8]) for c in p.getClosestPoints(bodies[first],bodies[second],.002)]
                if distances and min(distances) < -.001:
                    overlaps.append({'first':first,'second':second,'penetration_m':-min(distances)})
        checks = {}
        for name in names:
            target_spec = SceneSpec(spec.data, target=name)
            demo = SimpleNamespace(robot=robot.body, arm=robot.arm, tcp=robot.tcp, adapter=robot,
                                   cube=bodies[name], cube_size=.05, client=client, fingers=robot.pads)
            query = CollisionScene(demo, [])
            try:
                query.use_reconstructed_scene(spec.geometry,name,spec.offset,target_spec)
                q = [p.getJointState(robot.body,j)[0] for j in robot.arm]
                collision = query.collision(q)
                checks[name] = {'scene_loaded':True,'start_collision':collision}
            finally:
                query.close()
        views = [('scene_robot.png',[.43,0,.12],1.15,48,-38),
                 ('scene_objects.png',(np.mean([np.asarray(item['center_table_m']) for item in spec.geometry['objects'].values()],axis=0)+spec.offset).tolist(),.65,10,-55)]
        for filename,center,distance,yaw,pitch in views:
            width,height=1000,720
            view=p.computeViewMatrixFromYawPitchRoll(center,distance,yaw,pitch,0,2)
            projection=p.computeProjectionMatrixFOV(50,width/height,.01,5)
            rgba=p.getCameraImage(width,height,view,projection,renderer=p.ER_TINY_RENDERER)[2]
            im=Image.fromarray(np.asarray(rgba,dtype=np.uint8).reshape(height,width,4)[...,:3])
            draw=ImageDraw.Draw(im)
            draw.rectangle((0,0,width,32),fill='white')
            draw.text((10,10),'Collision approximations | virtual robot placement | no grasp executed',fill='black')
            im.save(output/filename)
        result={'scene':str(Path(scene_path).resolve()),'scene_fingerprint':spec.fingerprint,
                'object_count':len(bodies),'targets':checks,'object_proxy_penetrations':overlaps,
                'graspgen_mapping':verify_mapping(robot),'grasp_executed':False,
                'background_collision_modeled':False,
                'scope':'Initial modeled scene checks only; reachability, unmodeled surroundings and grasp dynamics remain unverified.'}
        result['initial_modeled_scene_passed'] = not overlaps and all(c['start_collision'] is None for c in checks.values()) and result['graspgen_mapping']['passed']
        (output/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        return result
    finally:
        p.disconnect(client)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(inspect(args.scene,args.output),ensure_ascii=False,indent=2))
