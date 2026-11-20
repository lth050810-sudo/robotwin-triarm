"""Certify a supplied joint-space polyline against explicitly listed pairs.

This is an offline geometric building block, NOT an execution safety gate.
Callers must supply genuine distance lower bounds and global per-coordinate
motion Lipschitz upper bounds for each pair. Unknown world coverage, physical
tracking and residual motion are not made safe by this conditional certificate.
No ACM is consulted. No pair is skipped. No native call is hard-cancelled here.
"""
from fractions import Fraction
import hashlib
import math
import time
import numpy as np


def certify_prepared_polyline(prepare,*,timeout_s=15.,clock=time.monotonic):
    """Include input preparation/cache construction in ONE validation deadline.

prepare(remaining_seconds) returns the six required certify_polyline inputs.
It must create only independent query state, never modify the live scene. The
deadline is cooperative; late preparation/results are rejected, not hard-killed.
"""
    started=clock();deadline=None
    result=dict(certified=False,execution_authorized=False,reason='INPUT_UNVERIFIED',detail='',
        evaluations=0,unverified_interval=None,pair=None,certified_intervals=[],min_certified_clearance_m=None)
    try:
        if isinstance(timeout_s,bool) or not math.isfinite(timeout_s) or not 0<timeout_s<=15.:
            raise ValueError('Invalid shared validation budget')
        deadline=started+timeout_s
        def remaining():
            value=deadline-clock()
            if value<=0:raise TimeoutError('Preparation/validation budget exhausted')
            return value
        remaining();data=prepare(remaining);left=remaining()
        required={'path','pairs','distance_query','motion_coefficients','snapshot_version','expected_version'}
        if not isinstance(data,dict) or set(data)!=required:raise ValueError('Invalid prepared validation inputs')
        preparation_elapsed=clock()-started
        result=certify_polyline(**data,timeout_s=left,clock=clock,_absolute_deadline=deadline)
        result['validation_elapsed_s']=result['elapsed_s']
        result['preparation_elapsed_s']=preparation_elapsed
        remaining()
    except TimeoutError as error:result.update(certified=False,reason='BUDGET_EXHAUSTED',detail=str(error))
    except Exception as error:result.update(certified=False,reason='INPUT_UNVERIFIED',detail=str(error))
    finally:
        result['elapsed_s']=max(0.,clock()-started)
        if deadline is not None and clock()>=deadline:
            result.update(certified=False,reason='BUDGET_EXHAUSTED',detail='Late prepared verification result discarded')
    return result


def chain_motion_coefficients(chain,shape_radius,dimension):
    """Point displacement bound for a fixed-root serial chain, leaf to root.

shape_radius encloses EVERY collision point about its link origin (metres).
Each joint describes parent/child joint-frame translation, scalar coordinate
index and kind. Prismatic extent bounds abs(q) throughout the submitted path.
Rotations preserve length; L1 translation norms conservatively bound L2.
The sum of downstream offsets/radius bounds distance from each rotation axis.
This excludes floating roots, unknown joints and unspecified prismatic travel.
"""
    if (isinstance(dimension,bool) or not isinstance(dimension,int) or not 0<dimension<=1024
        or not math.isfinite(shape_radius) or shape_radius<0):raise ValueError('Invalid geometry radius/dimension')
    radius=Fraction(float(shape_radius));coeff=[Fraction(0)]*dimension;seen=set()
    def translation(value):
        a=np.asarray(value,dtype=float)
        if a.shape!=(3,) or not np.isfinite(a).all():raise ValueError('Unknown joint offset')
        return sum(abs(Fraction(float(x))) for x in a)
    for joint in chain:
        kind=joint['kind']
        if kind not in ('fixed','revolute','prismatic'):raise ValueError('Unsupported joint motion')
        radius+=translation(joint['child'])
        if kind!='fixed':
            index=joint['index']
            if isinstance(index,bool) or not isinstance(index,int) or not 0<=index<dimension or index in seen:
                raise ValueError('Invalid/duplicate joint coordinate')
            seen.add(index)
            if kind=='revolute':coeff[index]=radius
            else:
                extent=joint['extent']
                if not math.isfinite(extent) or extent<0:raise ValueError('Unknown prismatic travel bound')
                coeff[index]=Fraction(1);radius+=Fraction(float(extent))
        radius+=translation(joint['parent'])
    return np.array([_up(x) for x in coeff])


def _up(value):
    result=float(value)
    if not math.isfinite(result):raise ValueError('Nonfinite upper bound')
    return math.nextafter(result,math.inf) if Fraction(result)<value else result


def _down(value):
    result=float(value)
    if not math.isfinite(result):raise ValueError('Nonfinite lower bound')
    return math.nextafter(result,-math.inf) if Fraction(result)>value else result


def certify_polyline(path,pairs,distance_query,motion_coefficients,*,snapshot_version,
                     expected_version,clearance_m=.005,max_depth=12,
                     max_evaluations=50000,timeout_s=15.,clock=time.monotonic,_absolute_deadline=None):
    """Cover every segment, including path[0] (the caller's actual state).

Parameter u is a waypoint index, NOT time. Between vertices, interpolation is
linear in joint coordinates. A query receives (pair, readonly_q, seconds_left)
and must return a finite nonnegative geometric lower bound for that state.
For pair p, sum(coeff[p][j]*abs(dq[j])) bounds BOTH bodies' displacement.
Each recursive interval uses the entire enclosed polyline's coordinate extrema,
not just its endpoints. Support distances minus that bound certify all points.
Exact arithmetic includes reference-state interpolation rounding in the extent.
Returned intervals are diagnostic certificates conditional on the supplied
geometry/bounds/version; they never grant execution permission.
"""
    started=clock();deadline=None
    result=dict(certified=False,execution_authorized=False,reason='INPUT_UNVERIFIED',
        detail='',evaluations=0,unverified_interval=None,pair=None,
        min_certified_clearance_m=None,certified_intervals=[],clearance_m=clearance_m)
    try:
        if snapshot_version is None or snapshot_version!=expected_version:
            result['reason']='STALE_SNAPSHOT';return result
        if (isinstance(clearance_m,bool) or not math.isfinite(clearance_m) or clearance_m<.005
            or isinstance(timeout_s,bool) or not math.isfinite(timeout_s) or not 0<timeout_s<=15.
            or isinstance(max_depth,bool) or not isinstance(max_depth,int) or not 1<=max_depth<=12
            or isinstance(max_evaluations,bool) or not isinstance(max_evaluations,int) or not 1<=max_evaluations<=50000):
            raise ValueError('Invalid or expanded safety/resource limits')
        deadline=started+timeout_s
        if _absolute_deadline is not None:
            if not math.isfinite(_absolute_deadline):raise ValueError('Invalid absolute deadline')
            deadline=min(deadline,_absolute_deadline)
        def check():
            if clock()>=deadline:raise TimeoutError('Shared validation deadline exhausted')
        check()
        points=np.array(path,dtype=np.float64,copy=True)
        if (points.ndim!=2 or len(points)<2 or points.shape[1]<1 or points.size>1000000
            or not np.isfinite(points).all()):raise ValueError('Invalid polyline')
        points.setflags(write=False)
        pair_list=[tuple(p) for p in pairs]
        if (not pair_list or len(pair_list)>50000 or len(set(pair_list))!=len(pair_list)
            or any(len(p)!=2 or p[0]==p[1] or any(not isinstance(x,str) or not x for x in p) for p in pair_list)):
            raise ValueError('Empty, duplicate or malformed pair scope')
        coeff={}
        digest=hashlib.sha256(points.astype('<f8').tobytes())
        for p in pair_list:
            row=np.array(motion_coefficients[p],dtype=float,copy=True)
            if row.shape!=(points.shape[1],) or not np.isfinite(row).all() or np.any(row<0):
                raise ValueError('Missing/unknown motion upper bound')
            coeff[p]=[Fraction(float(x)) for x in row]
            digest.update(repr(p).encode());digest.update(row.astype('<f8').tobytes())
        result['input_sha256']=digest.hexdigest()
        result['snapshot_version']=snapshot_version
        result['waypoints']=len(points);result['pair_count']=len(pair_list)
        # Caches live only within this invocation and contain exact data, never
        # a reusable safety decision. Bound retained scalars for large inputs.
        cache_limit=max(2,100000//points.shape[1])
        point_cache={};at_cache={};extent_cache={}
        def remember(cache,key,value):
            if len(cache)>=cache_limit:cache.pop(next(iter(cache)))
            cache[key]=value
            return value
        def exact_point(index):
            check()
            if index not in point_cache:
                remember(point_cache,index,tuple(Fraction(float(x)) for x in points[index]))
            return point_cache[index]
        def at(u):
            check()
            if u in at_cache:return at_cache[u]
            i=min(int(u),len(points)-2);alpha=u-i
            value=tuple(a+alpha*(b-a) for a,b in zip(exact_point(i),exact_point(i+1)))
            return remember(at_cache,u,value)
        def interval_extent(lo,hi,q):
            check();key=(lo,hi)
            if key in extent_cache:return extent_cache[key]
            left,right=at(lo),at(hi)
            inner=points[math.ceil(lo):math.floor(hi)+1]
            extent=[]
            for j in range(points.shape[1]):
                if j%128==0:check()
                minimum=min(left[j],right[j]);maximum=max(left[j],right[j])
                if len(inner):
                    minimum=min(minimum,Fraction(float(np.min(inner[:,j]))))
                    maximum=max(maximum,Fraction(float(np.max(inner[:,j]))))
                ref=Fraction(float(q[j]))
                extent.append(max(abs(minimum-ref),abs(maximum-ref)))
            return remember(extent_cache,key,tuple(extent))
        for pair in pair_list:
            stack=[(Fraction(0),Fraction(len(points)-1),0)]
            while stack:
                check()
                lo,hi,depth=stack.pop()
                result['pair']=list(pair);result['unverified_interval']=[float(lo),float(hi)]
                if result['evaluations']>=max_evaluations:
                    raise TimeoutError('Interval evaluation budget exhausted')
                middle=(lo+hi)/2
                exact_middle=at(middle)
                q=np.array([float(x) for x in exact_middle]);q.setflags(write=False)
                lower=distance_query(pair,q,deadline-clock())
                result['evaluations']+=1;check()
                if isinstance(lower,(bool,np.bool_)) or not isinstance(lower,(float,int,np.floating,np.integer)) or not math.isfinite(lower) or lower<0:
                    raise ValueError('Unverified geometric distance')
                if lower<clearance_m:
                    result['reason']='CLEARANCE_UNVERIFIED'
                    result['unverified_interval']=[float(middle),float(middle)]
                    result['sample_lower_bound_m']=float(lower)
                    return result
                # Include every interior waypoint; neither short-path holds nor
                # a detour can disappear behind an endpoint-only envelope.
                extent=interval_extent(lo,hi,q)
                motion=sum(a*b for a,b in zip(coeff[pair],extent) if a)
                margin=Fraction(float(lower))-motion
                if margin>=Fraction(float(clearance_m)):
                    margin_float=_down(margin)
                    result['certified_intervals'].append(dict(pair=list(pair),interval=[float(lo),float(hi)],
                        reference=float(middle),distance_lower_m=float(lower),motion_upper_m=_up(motion),
                        clearance_lower_m=margin_float,depth=depth))
                    previous=result['min_certified_clearance_m']
                    result['min_certified_clearance_m']=margin_float if previous is None else min(previous,margin_float)
                elif depth>=max_depth:
                    result['reason']='SUBDIVISION_EXHAUSTED';return result
                else:
                    stack.append((middle,hi,depth+1));stack.append((lo,middle,depth+1))
        check();result.update(certified=True,reason='POLYLINE_CERTIFIED',pair=None,unverified_interval=None)
    except TimeoutError as error:result.update(certified=False,reason='BUDGET_EXHAUSTED',detail=str(error))
    except Exception as error:result.update(certified=False,reason='INPUT_UNVERIFIED',detail=str(error))
    finally:
        result['elapsed_s']=max(0.,clock()-started)
        if deadline is not None and clock()>=deadline:
            result.update(certified=False,reason='BUDGET_EXHAUSTED',detail='Late verification result discarded')
    return result
