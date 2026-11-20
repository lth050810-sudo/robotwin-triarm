"""Passive test artifacts; never moves actors or advances simulation time."""
import json
from pathlib import Path
import numpy as np


def capture_frame(task):
    import cv2
    import sapien
    if not hasattr(task, 'diagnostic_camera'):
        eye=np.array([-.40,-.55,1.20]);target=np.array([0.,-.04,.80])
        forward=target-eye;forward/=np.linalg.norm(forward)
        left=np.cross([0.,0.,1.],forward);left/=np.linalg.norm(left)
        up=np.cross(forward,left)
        pose=np.eye(4);pose[:3,:3]=np.column_stack([forward,left,up]);pose[:3,3]=eye
        camera=task.scene.add_camera(name='stack_blocks_triarm_test_oblique',width=640,height=480,
                                     fovy=np.deg2rad(50.),near=.01,far=10.)
        camera.entity.set_pose(sapien.Pose(pose));task.diagnostic_camera=camera
        task.video_metadata=dict(view='oblique',camera_pose=pose.tolist(),fps=10.,
            physics_timestep=float(task.scene.get_timestep()),capture_every_steps=25,
            scope='render-only diagnostic view; policy observations unchanged')
    step=task._sim_step
    task.scene.update_render();task.diagnostic_camera.take_picture()
    rgb=(task.diagnostic_camera.get_picture('Color')[:,:,:3]*255).clip(0,255).astype(np.uint8)
    if task._sim_step!=step:raise RuntimeError('Rendering advanced physics')
    if task.video_writer is None:
        if Path(task.video_path).exists():raise FileExistsError(task.video_path)
        task.video_writer=cv2.VideoWriter(str(task.video_path),cv2.VideoWriter_fourcc(*'mp4v'),10.,(640,480))
        if not task.video_writer.isOpened():raise RuntimeError('Video encoder unavailable')
    task.video_writer.write(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));task.video_frames+=1


def finish_resources(task, report):
    for label, operation in (('video',task.finish_video),('close',task.close_env)):
        try:operation()
        except Exception as error:
            report.setdefault('finalization_errors',[]).append(dict(stage=label,error=str(error)))
            report['passed']=False
    report['video_frames']=getattr(task,'video_frames',0)
