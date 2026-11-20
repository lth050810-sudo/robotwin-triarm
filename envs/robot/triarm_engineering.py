"""Sampled geometric acceptance, never continuous proof or execution authority.

All supplied waypoints and bounded joint-space interpolation samples are checked.
5 mm is a proximity/unverified-clearance warning; native collisions reject.
Geometry, world-version and conservative motion coefficients are caller inputs.
The world is frozen and queries must not modify live simulation state.
"""
from fractions import Fraction
import hashlib
import importlib.util
import math
from pathlib import Path
import time
import numpy as np

WARNING_M=.005
SAMPLE_TRAVEL_M=.005
_spec=importlib.util.spec_from_file_location('_engineering_distance',Path(__file__).with_name('triarm_distance.py'))
_db=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_db)


def _pairs(values):
    pairs=[tuple(p) for p in values]
    if (not pairs or len(pairs)>50000 or any(len(p)!=2 or p[0]==p[1]
            or any(not isinstance(n,str) or not n for n in p) for p in pairs)
            or len({frozenset(p) for p in pairs})!=len(pairs)):
        raise ValueError('Invalid or duplicate pair scope')
    return pairs


def _travel_upper(coeff,a,b):
    """Outward bound for the represented endpoints, not ideal interpolants."""
    changed=np.flatnonzero(a!=b)
    if not len(changed):return 0.
    total=np.zeros(len(coeff))
    for j in changed:
        delta=np.nextafter(abs(b[j]-a[j]),np.inf)
        term=np.nextafter(coeff[:,j]*delta,np.inf)
        total=np.nextafter(total+term,np.inf)
    upper=float(np.max(total))
    if not math.isfinite(upper):raise ValueError('Nonfinite interpolation bound')
    return upper


def check_prepared_samples(prepare,*,timeout_s=15.,clock=time.monotonic):
    """Preparation and all checks share 15 s; sampled acceptance is explicit."""
    started=clock();deadline=None
    result=dict(mode='engineering',accepted=False,certified=False,execution_authorized=False,
        reason='INPUT_UNVERIFIED',detail='',samples_checked=0,pair_checks=0,
        warning_m=WARNING_M,sample_travel_m=SAMPLE_TRAVEL_M,warnings=[],collision=None)
    warnings={}
    try:
        if isinstance(timeout_s,bool) or not math.isfinite(timeout_s) or not 0<timeout_s<=15.:
            raise ValueError('Invalid or expanded deadline')
        deadline=started+timeout_s
        def remaining():
            value=deadline-clock()
            if value<=0:raise TimeoutError('Shared engineering deadline exhausted')
            return value
        remaining();data=prepare(remaining);remaining()
        required={'path','pairs','collision_query','motion_coefficients','snapshot_version','expected_version'}
        if not isinstance(data,dict) or set(data)!=required:raise ValueError('Invalid prepared inputs')
        if data['snapshot_version'] is None or data['snapshot_version']!=data['expected_version']:
            result['reason']='STALE_SNAPSHOT';return result
        path=np.array(data['path'],dtype=float,copy=True)
        if path.ndim!=2 or len(path)<2 or not 1<=path.shape[1]<=1024 or path.size>1000000 or not np.isfinite(path).all():
            raise ValueError('Invalid polyline')
        pairs=_pairs(data['pairs']);scope=set(pairs)
        coeff=np.array([data['motion_coefficients'][p] for p in pairs],dtype=float)
        if coeff.shape!=(len(pairs),path.shape[1]) or not np.isfinite(coeff).all() or np.any(coeff<0):
            raise ValueError('Unknown motion bound')
        h=hashlib.sha256(path.astype('<f8').tobytes());h.update(repr(pairs).encode());h.update(coeff.astype('<f8').tobytes())
        result.update(input_sha256=h.hexdigest(),snapshot_version=data['snapshot_version'],
                      waypoints=len(path),pair_count=len(pairs))
        # Identical coefficient rows have identical travel; retain all pair
        # classifications, while sharing this purely numerical bound calculation.
        travel_coeff=np.unique(coeff,axis=0)
        # Outward products and sums bound pair-relative point travel per segment.
        subdivisions=[];required_samples=1
        for a,b in zip(path,path[1:]):
            remaining();upper=_travel_upper(travel_coeff,a,b)
            count=max(1,math.ceil(Fraction(upper)/Fraction(SAMPLE_TRAVEL_M)))
            if count>4096:result['reason']='INTERPOLATION_LIMIT';return result
            required_samples+=count
            if required_samples>50000:raise TimeoutError('Sample count budget exhausted')
            subdivisions.append(count)
        result['samples_required']=required_samples
        result['preparation_elapsed_s']=clock()-started
        def samples():
            yield 0.,path[0].copy()
            for i,count in enumerate(subdivisions):
                a=[Fraction(float(x)) for x in path[i]];b=[Fraction(float(x)) for x in path[i+1]]
                for j in range(1,count+1):
                    if j==count:q=path[i+1].copy()
                    else:
                        alpha=Fraction(j,count);q=np.array([float(x+alpha*(y-x)) for x,y in zip(a,b)])
                    yield i+j/count,q
        previous=None
        for u,q in samples():
            remaining();q.setflags(write=False)
            if previous is not None and _travel_upper(travel_coeff,previous,q)>SAMPLE_TRAVEL_M:
                result.update(reason='INTERPOLATION_UNREPRESENTABLE',detail='Float samples exceed the travel resolution');return result
            observation=data['collision_query'](q,remaining);remaining()
            if (not isinstance(observation,dict) or set(observation)!={'collisions','warnings','checked_pairs'}
                    or type(observation['checked_pairs']) is not int or observation['checked_pairs']!=len(pairs)):
                raise ValueError('Incomplete collision query')
            hits=[tuple(p) for p in observation['collisions']];near=[tuple(p) for p in observation['warnings']]
            if any(p not in scope for p in hits+near):raise ValueError('Query outside pair scope')
            result['samples_checked']+=1;result['pair_checks']+=len(pairs)
            previous=q
            for p in near:
                if p not in warnings:warnings[p]=dict(pair=list(p),first_sample=u,samples=0,kind='CLEARANCE_5MM_NOT_ESTABLISHED')
                warnings[p]['samples']+=1
            if hits:
                result.update(reason='COLLISION',collision=dict(pair=list(hits[0]),sample=u));return result
        remaining();result.update(accepted=True,reason='SAMPLED_COLLISION_CHECK_PASSED')
    except TimeoutError as error:result.update(accepted=False,reason='BUDGET_EXHAUSTED',detail=str(error))
    except Exception as error:result.update(accepted=False,reason='WORLD_UNVERIFIED',detail=str(error))
    finally:
        result['warnings']=list(warnings.values());result['elapsed_s']=max(0.,clock()-started)
        if deadline is not None and clock()>=deadline:
            result.update(accepted=False,reason='BUDGET_EXHAUSTED',detail='Late engineering result discarded')
    return result


def _enclosing_world_bounds(local_lo,local_hi,transforms):
    """IEEE outward interval arithmetic, enclosing all represented hull points."""
    r=transforms[:,:3,:3];t=transforms[:,:3,3]
    with np.errstate(over='ignore',invalid='ignore'):
        first=r*local_lo[:,None,:];second=r*local_hi[:,None,:]
        lower=np.nextafter(np.minimum(first,second),-np.inf)
        upper=np.nextafter(np.maximum(first,second),np.inf)
        lo=lower[:,:,0];hi=upper[:,:,0]
        for j in (1,2):lo=np.nextafter(lo+lower[:,:,j],-np.inf);hi=np.nextafter(hi+upper[:,:,j],np.inf)
        lo=np.nextafter(lo+t,-np.inf);hi=np.nextafter(hi+t,np.inf)
    if not np.isfinite(lo).all() or not np.isfinite(hi).all():raise ValueError('Unbounded numeric transform')
    return lo,hi


class FclSampleWorld:
    """Fixed geometry, changing shadow poses; every supplied pair is classified.

Outward boxes prove separation cheaply. Overlapping boxes use native FCL
collision, never raw native distance. Cached native results require identical
full poses and immutable geometry; the cache lives for this world only.
"""
    def __init__(self,objects,pairs,remaining,*,max_native_queries=50000):
        if type(max_native_queries) is not int or not 0<max_native_queries<=50000:raise ValueError('Invalid native budget')
        self.pairs=_pairs(pairs);self.names=sorted({n for p in self.pairs for n in p})
        self.indices=np.array([[self.names.index(a),self.names.index(b)] for a,b in self.pairs])
        self.max_native_queries=max_native_queries;self.native_queries=0;self.broadphase_pairs=0
        self._cache={};self._plane_cache={};self._signature=None
        self._geometry_cache={};self._plane_validation=set()
        self._read(objects,remaining)

    def _cached_shape(self,shape):
        # Content-keyed, not identity-keyed: fetch all native geometry values
        # including convex topology on EVERY call. Only validation and local
        # bounds are shared; current poses always undergo fresh validation.
        geometry=shape.get_collision_geometry();typename=type(geometry).__name__
        parameters=tuple((field,np.asarray(getattr(geometry,field),dtype='<f8').shape,
                          np.asarray(getattr(geometry,field),dtype='<f8').tobytes())
                         for field in ('side','radius','lz','n','d') if hasattr(geometry,field))
        topology=(int(geometry.get_face_count()),tuple(geometry.get_faces())) if hasattr(geometry,'get_faces') else None
        vertices=np.asarray(geometry.get_vertices(),dtype='<f8') if hasattr(geometry,'get_vertices') else None
        key=(typename,parameters,topology,None if vertices is None else (vertices.shape,vertices.tobytes()))
        t=np.array(shape.get_pose().to_transformation_matrix(),dtype=float,copy=True)
        if t.shape!=(4,4) or not np.isfinite(t).all() or not np.array_equal(t[3],[0.,0.,0.,1.]):
            raise ValueError('Malformed shape transform')
        if key not in self._geometry_cache:
            v,_,kind=_db._fcl_shape_snapshot(shape)
            if kind=='halfspace':
                n,d=v;low=np.array([-np.inf]*3);high=-low;plane=(np.array(n,copy=True),d)
            else:
                v,_=_db._geometry(v,t,4096);low=np.min(v,axis=0);high=np.max(v,axis=0);plane=None
            if len(self._geometry_cache)>=256:self._geometry_cache.pop(next(iter(self._geometry_cache)))
            self._geometry_cache[key]=(low,high,plane)
        low,high,plane=self._geometry_cache[key]
        if plane is not None:
            validation=(key,t.tobytes())
            if validation not in self._plane_validation:
                _db._halfspace_snapshot(*plane,t)
                if len(self._plane_validation)>=256:self._plane_validation.clear()
                self._plane_validation.add(validation)
        return key,t,low,high,plane

    def _read(self,objects,remaining):
        signatures=[];transforms=[];lo=[];hi=[];owners=[];planes={};pose_keys=[b'' for _ in self.names]
        native=[]
        for index,name in enumerate(self.names):
            remaining();obj=objects[name];shapes=list(obj.shapes)
            if not shapes or len(shapes)>256:raise ValueError('Empty or oversized compound')
            native.append(obj);parts=[]
            for shape in shapes:
                remaining()
                signature,t,low,high,plane=self._cached_shape(shape)
                if plane is not None:planes.setdefault(index,[]).append((*plane,t))
                parts.append(signature);pose_keys[index]+=t.astype('<f8').tobytes()
                transforms.append(t);lo.append(low);hi.append(high);owners.append(index)
            signatures.append(tuple(parts))
        signature=tuple(signatures)
        if self._signature is not None and signature!=self._signature:raise ValueError('Geometry changed within snapshot')
        self._signature=signature
        transforms=np.array(transforms);lo=np.array(lo);hi=np.array(hi);owners=np.array(owners)
        finite=np.isfinite(lo).all(axis=1)
        lower=np.full_like(lo,-np.inf);upper=np.full_like(hi,np.inf)
        if finite.any():lower[finite],upper[finite]=_enclosing_world_bounds(lo[finite],hi[finite],transforms[finite])
        # Shapes are appended in owner order; segmented reductions retain all
        # compound parts without rebuilding one boolean mask per object.
        starts=np.r_[0,np.flatnonzero(owners[1:]!=owners[:-1])+1]
        object_lo=np.minimum.reduceat(lower,starts,axis=0)
        object_hi=np.maximum.reduceat(upper,starts,axis=0)
        return native,pose_keys,object_lo,object_hi,planes,signatures

    def _plane_gap(self,plane,low,high):
        if not np.isfinite(low).all() or not np.isfinite(high).all():return 0.
        n,d,t=plane;key=(np.asarray(n).tobytes(),float(d),t.tobytes())
        if key not in self._plane_cache:
            _,_,_,q,offset=_db._halfspace_snapshot(n,d,t)
            def bounds(x):
                f=float(x)
                return (math.nextafter(f,-math.inf) if Fraction(f)>x else f,
                        math.nextafter(f,math.inf) if Fraction(f)<x else f)
            normals=np.array([bounds(x) for x in q]);_,offset_upper=bounds(offset)
            norm2=sum(x*x for x in q);norm_upper=math.sqrt(float(norm2))
            while Fraction(norm_upper)**2<norm2:norm_upper=math.nextafter(norm_upper,math.inf)
            if len(self._plane_cache)>=256:self._plane_cache.pop(next(iter(self._plane_cache)))
            self._plane_cache[key]=(normals,offset_upper,norm_upper)
        normals,offset_upper,norm_upper=self._plane_cache[key]
        products=np.array([normals[:,0]*low,normals[:,0]*high,normals[:,1]*low,normals[:,1]*high])
        terms=np.nextafter(np.min(products,axis=0),-np.inf)
        value=terms[0]
        for term in terms[1:]:value=np.nextafter(value+term,-np.inf)
        gap=np.nextafter(value-offset_upper,-np.inf)
        return max(0.,float(np.nextafter(gap/norm_upper,-np.inf)))

    def check(self,objects,remaining):
        from mplib.collision_detection.fcl import collide
        native,poses,lo,hi,planes,signatures=self._read(objects,remaining)
        a,b=self.indices.T
        plane_mask=np.zeros(len(self.names),dtype=bool)
        plane_mask[list(planes)]=True
        if np.any(plane_mask[a]&plane_mask[b]):raise ValueError('Unsupported halfspace pair')
        gaps=np.maximum(np.nextafter(lo[b]-hi[a],-np.inf),np.nextafter(lo[a]-hi[b],-np.inf))
        lower=np.maximum(0.,np.max(gaps,axis=1))
        for k in np.flatnonzero(plane_mask[a]|plane_mask[b]):
            i,j=self.indices[k]
            if i in planes and len(signatures[i])==1:lower[k]=self._plane_gap(planes[i][0],lo[j],hi[j])
            elif j in planes and len(signatures[j])==1:lower[k]=self._plane_gap(planes[j][0],lo[i],hi[i])
        # The same outward bound still classifies every pair. Only pairs whose
        # boxes may overlap need Python/native collision dispatch.
        self.broadphase_pairs+=int(np.count_nonzero(lower>0))
        hit_mask=np.zeros(len(self.pairs),dtype=bool)
        for k in np.flatnonzero(lower<=0):
            remaining();i,j=self.indices[k];key=(int(k),poses[i],poses[j])
            if key in self._cache:hit=self._cache[key]
            else:
                if self.native_queries>=self.max_native_queries:raise TimeoutError('Native collision call budget exhausted')
                hit=bool(collide(native[i],native[j]).is_collision());self.native_queries+=1;remaining()
                if len(self._cache)>=4096:self._cache.pop(next(iter(self._cache)))
                self._cache[key]=hit
            hit_mask[k]=hit
        collisions=[self.pairs[k] for k in np.flatnonzero(hit_mask)]
        warnings=[self.pairs[k] for k in np.flatnonzero((lower<WARNING_M)&~hit_mask)]
        remaining()
        return dict(collisions=collisions,warnings=warnings,checked_pairs=len(self.pairs))
