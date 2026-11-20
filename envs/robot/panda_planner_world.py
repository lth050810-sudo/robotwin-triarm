"""Panda planner table geometry in each articulation's actual base frame."""
import numpy as np
import transforms3d as t3d

def _rigid(value):
    value=np.asarray(value,dtype=float)
    if (value.shape!=(4,4) or not np.isfinite(value).all()
            or not np.allclose(value[3],[0,0,0,1],atol=1e-7)
            or not np.allclose(value[:3,:3].T@value[:3,:3],np.eye(3),atol=1e-6)
            or abs(np.linalg.det(value[:3,:3])-1)>1e-6):
        raise ValueError('Invalid planner rigid transform')
    return value

def boxes_in_base(base,boxes):
    inv=np.linalg.inv(_rigid(base));result={}
    for name,dims,pose in boxes:
        dims=np.asarray(dims,dtype=float)
        if not isinstance(name,str) or not name or name in result or dims.shape!=(3,) or not np.isfinite(dims).all() or np.any(dims<=0):
            raise ValueError('Invalid or duplicate planner box')
        local=inv@_rigid(pose)
        result[name]=dict(dims=dims.tolist(),pose=[*local[:3,3].tolist(),*t3d.quaternions.mat2quat(local[:3,:3]).tolist()])
    if not result:raise ValueError('Missing physical table geometry')
    return dict(cuboid=result)

def table_world(scene,base):
    from sapien.physx import PhysxRigidBaseComponent
    tables=[a for a in scene.get_all_actors() if a.name=='table']
    if len(tables)!=1:raise ValueError('Expected one physical table for Panda planner')
    table=tables[0];body=table.find_component_by_type(PhysxRigidBaseComponent)
    if body is None:raise ValueError('Physical table body missing')
    boxes=[]
    for i,shape in enumerate(body.collision_shapes):
        if not hasattr(shape,'half_size'):raise ValueError('Unsupported physical table shape')
        boxes.append(('table_'+str(i),2*np.asarray(shape.half_size),
                      table.pose.to_transformation_matrix()@shape.local_pose.to_transformation_matrix()))
    return boxes_in_base(base,boxes)
