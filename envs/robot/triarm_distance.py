"""Conservative distances for supplied geometric snapshots; no execution hooks.

The hull of each finite local vertex array, transformed by the supplied matrix,
defines the certified geometry. Directions are heuristics only. Support values
use exact rational arithmetic on the represented binary inputs; normalization
and the returned bound round outwards. This does not cover pose uncertainty,
future motion, contact permissions, or real-time native-call cancellation.
"""
from fractions import Fraction
import hashlib
import math
import time
import numpy as np

MIN_CLEARANCE_M = .005


class ExactGeometryCache:
    """Bounded exact-data reuse, intended for ONE immutable trajectory query.

No clearance, timeout, unsupported-geometry or execution decision is cached.
Geometry keys compare full binary contents. Monotonic internal tokens prevent
an evicted geometry's support data from being mistaken for a new geometry.
"""
    def __init__(self,max_entries=4096,max_cached_vertices=32768):
        if any(isinstance(x,bool) or not isinstance(x,int) or x<=0 for x in (max_entries,max_cached_vertices)):
            raise ValueError('Invalid exact-cache limits')
        self._max_entries=max_entries;self._max_vertices=max_cached_vertices
        self._vertices={};self._supports={};self._vertex_count=0;self._next_token=0

    def _exact_vertices(self,vertices,check):
        check();key=(vertices.shape,vertices.astype('<f8').tobytes())
        if key in self._vertices:return self._vertices[key]
        rows=[]
        for i,vertex in enumerate(vertices):
            if i%32==0:check()
            rows.append(tuple(Fraction(float(x)) for x in vertex))
        check();self._next_token+=1
        value=(self._next_token,tuple(rows))
        if len(rows)<=self._max_vertices:
            while self._vertices and (len(self._vertices)>=self._max_entries or self._vertex_count+len(rows)>self._max_vertices):
                old=self._vertices.pop(next(iter(self._vertices)));self._vertex_count-=len(old[1])
            self._vertices[key]=value;self._vertex_count+=len(rows)
        return value

    def _store_support(self,key,value,check):
        check()
        if len(self._supports)>=self._max_entries:self._supports.pop(next(iter(self._supports)))
        self._supports[key]=value


def _empty(reason, detail=''):
    return dict(reason=reason, detail=detail, lower_bound_m=0., clearance_certified=False,
                execution_authorized=False, certificate=None)


def _geometry(vertices, transform, max_vertices):
    v=np.array(vertices,dtype=np.float64,copy=True)
    t=np.array(transform,dtype=np.float64,copy=True)
    if (v.ndim!=2 or v.shape[1]!=3 or not 0<len(v)<=max_vertices
            or not np.isfinite(v).all() or t.shape!=(4,4) or not np.isfinite(t).all()
            or not np.array_equal(t[3],[0.,0.,0.,1.])):
        raise ValueError('Malformed, nonfinite, or oversized geometric snapshot')
    return v,t


def _digest(a,ta,b,tb):
    h=hashlib.sha256()
    for x in (a,ta,b,tb):
        h.update(str(x.shape).encode('ascii'));h.update(x.astype('<f8').tobytes())
    return h.hexdigest()


def _support(vertices,transform,direction,check_deadline,cache=None):
    # n . (R v + t), evaluated exactly without first rounding world vertices.
    check_deadline();key=None;exact_vertices=None
    if cache is not None:
        token,exact_vertices=cache._exact_vertices(vertices,check_deadline)
        key=(token,transform.astype('<f8').tobytes(),tuple(direction))
        if key in cache._supports:
            check_deadline();return cache._supports[key]
    rotation=[[Fraction(float(x)) for x in row] for row in transform[:3,:3]]
    offset=sum(direction[i]*Fraction(float(transform[i,3])) for i in range(3))
    local=[sum(direction[i]*rotation[i][j] for i in range(3)) for j in range(3)]
    lo=hi=None;lo_index=hi_index=0
    for index,vertex in enumerate(vertices):
        if index%32==0:check_deadline()
        values=exact_vertices[index] if exact_vertices is not None else tuple(Fraction(float(x)) for x in vertex)
        value=offset+sum(local[j]*values[j] for j in range(3))
        if lo is None or value<lo:lo=value;lo_index=index
        if hi is None or value>hi:hi=value;hi_index=index
    answer=(lo,hi,lo_index,hi_index)
    if key is not None:cache._store_support(key,answer,check_deadline)
    return answer


def _direction_bound(a,ta,b,tb,direction,check_deadline,cache=None):
    n=np.asarray(direction,dtype=float)
    if n.shape!=(3,) or not np.isfinite(n).all() or not np.any(n):return None
    # Rescaling is allowed: we certify this represented direction, not the hint.
    n=n/np.max(np.abs(n));q=[Fraction(float(x)) for x in n]
    norm2=sum(x*x for x in q)
    norm_upper=math.sqrt(float(norm2))
    while Fraction(norm_upper)**2<norm2:norm_upper=math.nextafter(norm_upper,math.inf)
    amin,amax,ai,aj=_support(a,ta,q,check_deadline,cache)
    bmin,bmax,bi,bj=_support(b,tb,q,check_deadline,cache)
    forward=bmin-amax;reverse=amin-bmax
    if reverse>forward:
        n=-n;gap=reverse;support_indices=[ai,bj]
    else:gap=forward;support_indices=[aj,bi]
    if gap<=0:return dict(lower_bound_m=0.,direction=n.tolist(),support_indices=support_indices)
    bound=gap/Fraction(norm_upper)
    rounded=float(bound)
    if not math.isfinite(rounded):raise ValueError('Bound outside finite output range')
    if Fraction(rounded)>bound:rounded=math.nextafter(rounded,-math.inf)
    return dict(lower_bound_m=rounded,direction=n.tolist(),support_indices=support_indices)


def _optimized_direction(a,b,check_deadline):
    from scipy.optimize import minimize,LinearConstraint
    from scipy.spatial import ConvexHull
    check_deadline()
    ha,hb=ConvexHull(a).equations,ConvexHull(b).equations
    check_deadline()
    matrix=np.block([[ha[:,:3],np.zeros((len(ha),3))],[np.zeros((len(hb),3)),hb[:,:3]]])
    bounds=-np.r_[ha[:,3],hb[:,3]]
    def objective(x):check_deadline();return float(np.sum((x[:3]-x[3:])**2))
    def gradient(x):check_deadline();return np.r_[2*(x[:3]-x[3:]),2*(x[3:]-x[:3])]
    solution=minimize(objective,np.r_[a.mean(0),b.mean(0)],jac=gradient,method='SLSQP',
        constraints=[LinearConstraint(matrix,-np.inf,bounds)],
        callback=lambda _:check_deadline(),options={'ftol':1e-14,'maxiter':100})
    check_deadline()
    # No reliance on success, feasibility, objective value, or optimality.
    return solution.x[3:]-solution.x[:3]


def _candidate_directions(a,ta,b,tb,check_deadline):
    with np.errstate(over='ignore',invalid='ignore'):
        wa=a@ta[:3,:3].T+ta[:3,3];wb=b@tb[:3,:3].T+tb[:3,3]
    yield np.array([1.,0.,0.]);yield np.array([0.,1.,0.]);yield np.array([0.,0.,1.])
    if not np.isfinite(wa).all() or not np.isfinite(wb).all():return
    yield wb.mean(0)-wa.mean(0)
    try:
        # Translation reduces cancellation in the heuristic, not in the proof.
        origin=wa[0];yield _optimized_direction(wa-origin,wb-origin,check_deadline)
    except TimeoutError:raise
    except Exception:return  # Unknown direction cannot grant clearance.


def vertices_lower_bound(vertices_a,transform_a,vertices_b,transform_b,*,
                         clearance_m=MIN_CLEARANCE_M,timeout_s=2.,max_vertices=4096,
                         clock=time.monotonic,cache=None):
    """Return a replayable lower bound, or explicitly refuse certification.

Nonnegative zero is a valid but uninformative bound, not a collision diagnosis.
The deadline is cooperative; results after it are discarded. There is no
execution authorization even when the geometric clearance is certified.
"""
    started=clock();deadline=None;result=_empty('DISTANCE_UNVERIFIED')
    try:
        if (not np.isfinite(clearance_m) or clearance_m<MIN_CLEARANCE_M
                or not np.isfinite(timeout_s) or timeout_s<=0
                or isinstance(max_vertices,bool) or not isinstance(max_vertices,int) or max_vertices<=0):
            raise ValueError('Invalid clearance or resource budget')
        if cache is not None and type(cache) is not ExactGeometryCache:raise ValueError('Invalid exact cache')
        deadline=started+timeout_s
        def check():
            if clock()>=deadline:raise TimeoutError('Distance budget exhausted')
        check()
        a,ta=_geometry(vertices_a,transform_a,max_vertices)
        b,tb=_geometry(vertices_b,transform_b,max_vertices)
        digest=_digest(a,ta,b,tb)
        for direction in _candidate_directions(a,ta,b,tb,check):
            check();candidate=_direction_bound(a,ta,b,tb,direction,check,cache)
            if candidate is not None and (result['certificate'] is None or candidate['lower_bound_m']>result['lower_bound_m']):
                result['lower_bound_m']=candidate['lower_bound_m']
                result['certificate']=dict(candidate,geometry_sha256=digest,version=1,
                    arithmetic='exact_binary_input_support_outward_norm_and_bound')
            if result['lower_bound_m']>=clearance_m:break
        check()
        result['clearance_certified']=result['lower_bound_m']>=clearance_m
        result['reason']='CLEARANCE_CERTIFIED' if result['clearance_certified'] else 'DISTANCE_UNVERIFIED'
        result['clearance_m']=float(clearance_m)
    except TimeoutError as error:result=_empty('BUDGET_EXHAUSTED',str(error))
    except Exception as error:result=_empty('WORLD_UNVERIFIED',str(error))
    finished=clock()
    if deadline is not None and finished>=deadline:result=_empty('BUDGET_EXHAUSTED','Late distance result')
    result['elapsed_s']=max(0.,finished-started)
    return result


def verify_vertices_certificate(vertices_a,transform_a,vertices_b,transform_b,result):
    """Recompute a certificate against the supplied snapshot; distrust its bound."""
    try:
        a,ta=_geometry(vertices_a,transform_a,4096);b,tb=_geometry(vertices_b,transform_b,4096)
        certificate=result['certificate']
        if certificate['version']!=1 or certificate['geometry_sha256']!=_digest(a,ta,b,tb):return False
        start=time.monotonic()
        def check():
            if time.monotonic()-start>=2.:raise TimeoutError()
        actual=_direction_bound(a,ta,b,tb,certificate['direction'],check)
        check()
        claimed=float(result['lower_bound_m'])
        clearance=float(result['clearance_m'])
        return (actual is not None and math.isfinite(claimed) and 0<=claimed<=actual['lower_bound_m']
                and certificate['lower_bound_m']==claimed and math.isfinite(clearance)
                and clearance>=MIN_CLEARANCE_M and result['execution_authorized'] is False
                and result['clearance_certified']==(claimed>=clearance)
                and result['reason']==('CLEARANCE_CERTIFIED' if claimed>=clearance else 'DISTANCE_UNVERIFIED'))
    except Exception:return False


def _halfspace_snapshot(normal,offset,transform):
    n=np.array(normal,dtype=np.float64,copy=True)
    d=float(offset)
    _,t=_geometry([[0.,0.,0.]],transform,1)
    if n.shape!=(3,) or not np.isfinite(n).all() or not np.any(n) or not math.isfinite(d):
        raise ValueError('Invalid halfspace normal or offset')
    # Solve R^T world_normal = local_normal exactly. A represented pose matrix
    # is not assumed exactly orthogonal, even when supplied by a pose library.
    rows=[[Fraction(float(t[j,i])) for j in range(3)]+[Fraction(float(n[i]))] for i in range(3)]
    for col in range(3):
        pivot=next((i for i in range(col,3) if rows[i][col]),None)
        if pivot is None:raise ValueError('Singular halfspace transform')
        rows[col],rows[pivot]=rows[pivot],rows[col]
        divisor=rows[col][col];rows[col]=[x/divisor for x in rows[col]]
        for i in range(3):
            if i!=col:
                multiplier=rows[i][col];rows[i]=[x-multiplier*y for x,y in zip(rows[i],rows[col])]
    q=[row[3] for row in rows]
    world_d=Fraction(d)+sum(q[i]*Fraction(float(t[i,3])) for i in range(3))
    scale=max(abs(x) for x in q)
    return n,d,t,[x/scale for x in q],world_d/scale


def vertices_halfspace_lower_bound(vertices,transform,normal,offset,halfspace_transform,*,
                                   clearance_m=MIN_CLEARANCE_M,timeout_s=2.,max_vertices=4096,
                                   clock=time.monotonic,cache=None):
    """Certify finite hull against transformed solid {x: normal . x <= offset}.

Support, inverse transpose, and plane offset use exact represented inputs.
Curved finite shapes may use enclosing hulls through the FCL adapter.
"""
    started=clock();deadline=None;result=_empty('DISTANCE_UNVERIFIED')
    try:
        if (not math.isfinite(clearance_m) or clearance_m<MIN_CLEARANCE_M
                or not math.isfinite(timeout_s) or timeout_s<=0 or isinstance(max_vertices,bool)
                or not isinstance(max_vertices,int) or max_vertices<=0):
            raise ValueError('Invalid clearance or resource budget')
        if cache is not None and type(cache) is not ExactGeometryCache:raise ValueError('Invalid exact cache')
        deadline=started+timeout_s
        def check():
            if clock()>=deadline:raise TimeoutError('Halfspace distance budget exhausted')
        check();v,t=_geometry(vertices,transform,max_vertices)
        n,d,ht,q,world_d=_halfspace_snapshot(normal,offset,halfspace_transform)
        check();minimum,_,index,_=_support(v,t,q,check,cache)
        gap=minimum-world_d;norm2=sum(x*x for x in q)
        norm_upper=math.sqrt(float(norm2))
        while Fraction(norm_upper)**2<norm2:norm_upper=math.nextafter(norm_upper,math.inf)
        bound=max(Fraction(0),gap)/Fraction(norm_upper)
        lower=float(bound)
        if not math.isfinite(lower):raise ValueError('Bound outside finite output range')
        if Fraction(lower)>bound:lower=math.nextafter(lower,-math.inf)
        digest=_digest(v,t,np.r_[n,d],ht)
        result.update(lower_bound_m=lower,clearance_certified=lower>=clearance_m,clearance_m=float(clearance_m),
            reason='CLEARANCE_CERTIFIED' if lower>=clearance_m else 'DISTANCE_UNVERIFIED',
            certificate=dict(version=1,kind='halfspace',geometry_sha256=digest,lower_bound_m=lower,
                support_index=index,arithmetic='exact_binary_input_inverse_transpose_support_outward_norm_and_bound'))
        check()
    except TimeoutError as error:result=_empty('BUDGET_EXHAUSTED',str(error))
    except Exception as error:result=_empty('WORLD_UNVERIFIED',str(error))
    finished=clock()
    if deadline is not None and finished>=deadline:result=_empty('BUDGET_EXHAUSTED','Late halfspace result')
    result['elapsed_s']=max(0.,finished-started)
    return result


def verify_halfspace_certificate(vertices,transform,normal,offset,halfspace_transform,result):
    """Replay without cache; changed geometry, forged bounds or flags reject."""
    try:
        actual=vertices_halfspace_lower_bound(vertices,transform,normal,offset,halfspace_transform,
                                             clearance_m=result['clearance_m'])
        return (actual['certificate'] is not None and actual['certificate']==result['certificate']
                and all(actual[k]==result[k] for k in ('lower_bound_m','clearance_certified',
                        'clearance_m','reason','execution_authorized')))
    except Exception:return False


def _fcl_shape_snapshot(shape):
    import itertools
    from mplib.collision_detection.fcl import Box,Convex,Cylinder,Sphere,Capsule,Halfspace
    geometry=shape.get_collision_geometry()
    if isinstance(geometry,Halfspace):
        t=np.array(shape.get_pose().to_transformation_matrix(),dtype=float,copy=True)
        n,d,_,_,_=_halfspace_snapshot(geometry.n,float(geometry.d),t)
        return (n,d),t,'halfspace'
    representation='convex_vertices'
    if isinstance(geometry,Convex):vertices=np.array(geometry.get_vertices(),dtype=float,copy=True)
    else:
        if isinstance(geometry,Box):
            half=np.array(geometry.side,dtype=float)/2;representation='box_vertices'
        elif isinstance(geometry,(Cylinder,Sphere,Capsule)):
            radius=float(geometry.radius)
            if not math.isfinite(radius) or radius<=0:raise ValueError('Invalid radius')
            height=radius if isinstance(geometry,Sphere) else float(geometry.lz)/2
            if isinstance(geometry,Capsule):height=math.nextafter(height+radius,math.inf)
            half=np.array([radius,radius,height]);representation='enclosing_box'
        else:raise ValueError('Unsupported geometry: '+type(geometry).__name__)
        if half.shape!=(3,) or not np.isfinite(half).all() or np.any(half<=0):raise ValueError('Invalid shape extent')
        vertices=np.array(list(itertools.product((-1.,1.),repeat=3)))*half
    return vertices,np.array(shape.get_pose().to_transformation_matrix(),dtype=float,copy=True),representation


def fcl_object_lower_bound(first,second,*,clearance_m=MIN_CLEARANCE_M,timeout_s=2.,
                           max_vertices=4096,max_shape_pairs=256,clock=time.monotonic,cache=None):
    """Check every pair in two immutable compound snapshots, ignoring no shapes.

Finite curved primitives use enclosing boxes. Finite-to-halfspace pairs use
exact plane support. Other unsupported geometry, including halfspace-to-halfspace,
is explicitly unverified. No ACM/contact filtering occurs.
"""
    started=clock();deadline=None;rows=[]
    try:
        if (not math.isfinite(timeout_s) or timeout_s<=0 or not math.isfinite(clearance_m)
                or clearance_m<MIN_CLEARANCE_M or isinstance(max_shape_pairs,bool)
                or not isinstance(max_shape_pairs,int) or max_shape_pairs<=0):
            raise ValueError('Invalid object-query limits')
        deadline=started+timeout_s
        left=list(first.shapes);right=list(second.shapes)
        if not left or not right or len(left)*len(right)>max_shape_pairs:raise ValueError('Empty or oversized compound')
        # Copy all geometry up front. An unsupported later shape cannot be skipped.
        a=[_fcl_shape_snapshot(s) for s in left];b=[_fcl_shape_snapshot(s) for s in right]
        for i,(va,ta,ra) in enumerate(a):
            for j,(vb,tb,rb) in enumerate(b):
                remaining=timeout_s-(clock()-started)
                if remaining<=0:raise TimeoutError('Compound distance budget exhausted')
                options=dict(clearance_m=clearance_m,timeout_s=remaining,
                             max_vertices=max_vertices,clock=clock,cache=cache)
                if ra=='halfspace' and rb=='halfspace':raise ValueError('Unsupported halfspace pair')
                if ra=='halfspace':result=vertices_halfspace_lower_bound(vb,tb,*va,ta,**options)
                elif rb=='halfspace':result=vertices_halfspace_lower_bound(va,ta,*vb,tb,**options)
                else:result=vertices_lower_bound(va,ta,vb,tb,**options)
                rows.append(dict(indices=[i,j],representations=[ra,rb],**result))
                if result['reason']=='BUDGET_EXHAUSTED':raise TimeoutError(result['detail'])
                if result['reason']=='WORLD_UNVERIFIED':raise ValueError(result['detail'])
        if clock()-started>=timeout_s:raise TimeoutError('Late compound result')
        lower=min(r['lower_bound_m'] for r in rows)
        result=dict(_empty('CLEARANCE_CERTIFIED' if lower>=clearance_m else 'DISTANCE_UNVERIFIED'),
                    lower_bound_m=lower,clearance_certified=lower>=clearance_m,clearance_m=clearance_m)
    except TimeoutError as error:result=_empty('BUDGET_EXHAUSTED',str(error))
    except Exception as error:result=_empty('WORLD_UNVERIFIED',str(error))
    finished=clock()
    if deadline is not None and finished>=deadline:result=_empty('BUDGET_EXHAUSTED','Late compound result')
    return dict(result,shape_pairs=rows,checked_shape_pairs=len(rows),elapsed_s=max(0.,finished-started))
