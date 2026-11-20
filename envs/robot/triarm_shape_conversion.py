"""Content-validated native geometry construction reuse, with fresh world poses.

The upstream converter remains authoritative for all shape conventions. No
collision results, permissions, world poses or mutable CollisionObjects survive
a query. Native mesh vertices/topology and exposed FCL geometry are reread on
every reuse; unsupported shape types always use the upstream converter.
"""
import numpy as np


def _array(value):
    a=np.asarray(value)
    if not np.isfinite(a).all():raise ValueError('Nonfinite collision geometry')
    return a.dtype.str,a.shape,a.tobytes()


def _native_key(shapes,remaining):
    fields={
        'PhysxCollisionShapeBox':('half_size',),
        'PhysxCollisionShapeSphere':('radius',),
        'PhysxCollisionShapeCapsule':('radius','half_length'),
        'PhysxCollisionShapeCylinder':('radius','half_length'),
        'PhysxCollisionShapePlane':(),
        'PhysxCollisionShapeConvexMesh':('scale','vertices','triangles'),
    }
    result=[]
    for shape in shapes:
        remaining();kind=type(shape).__name__
        if kind not in fields:return None
        result.append((kind,_array(shape.local_pose.to_transformation_matrix()),
                       tuple((n,_array(getattr(shape,n))) for n in fields[kind])))
    return tuple(result)


def _fcl_key(geometry):
    params=tuple((n,_array(getattr(geometry,n))) for n in ('side','radius','lz','n','d') if hasattr(geometry,n))
    faces=(int(geometry.get_face_count()),tuple(geometry.get_faces())) if hasattr(geometry,'get_faces') else None
    vertices=_array(geometry.get_vertices()) if hasattr(geometry,'get_vertices') else None
    return type(geometry).__name__,params,faces,vertices


class ShapeConverter:
    def __init__(self):
        self._entries={}

    def retain(self,components):
        ids={id(c) for c in components}
        self._entries={k:v for k,v in self._entries.items() if k in ids}

    def convert(self,component,remaining):
        from mplib import Pose
        from mplib.collision_detection.fcl import CollisionObject,FCLObject
        from mplib.sapien_utils import SapienPlanningWorld
        from mplib.sapien_utils.conversion import convert_object_name
        from sapien.physx import PhysxArticulationLinkComponent
        remaining();shapes=list(component.collision_shapes)
        key=_native_key(shapes,remaining)
        if key is None or not shapes:
            self._entries.pop(id(component),None)
            return SapienPlanningWorld.convert_physx_component(component)
        saved=self._entries.get(id(component))
        if (saved is None or saved[0] is not component or saved[1]!=key
                or any(_fcl_key(g)!=fingerprint for g,fingerprint in saved[2])):
            original=SapienPlanningWorld.convert_physx_component(component)
            remaining()
            geometries=tuple((s.get_collision_geometry(),_fcl_key(s.get_collision_geometry())) for s in original.shapes)
            # Store scalar copies; callers cannot mutate the cached local poses.
            poses=tuple((tuple(p.p),tuple(p.q)) for p in original.shape_poses)
            saved=(component,key,geometries,poses)
            if len(self._entries)>=256:self._entries.pop(next(iter(self._entries)))
            self._entries[id(component)]=saved
        remaining()
        name=component.name if isinstance(component,PhysxArticulationLinkComponent) else convert_object_name(component.entity)
        result=FCLObject(name,Pose(component.entity.pose),
                         [CollisionObject(g) for g,_ in saved[2]],
                         [Pose(p=p,q=q) for p,q in saved[3]])
        remaining()
        return result
