"""Identity-bound expert contact lifecycle, independent of physics backends.

This module alone grants no collision permission. The physics adapter must
validate each sample before supplying the booleans below. Time advances only
on consecutive simulation steps; repeated reads never establish stability.
"""
import math


class ContactRecord:
    def __init__(self,actor,arm,generation,step):
        self.actor=actor;self.arm=arm;self.generation=generation
        self.state='CLOSING';self.last_step=step;self.stable_count=0
        self.reason=None


class ContactBook:
    def __init__(self,scene,episode,version,bindings,*,hold_seconds=.08,release_seconds=.04):
        if not isinstance(version,str) or not version:
            raise ValueError('A calibrated profile version is required')
        if any(not math.isfinite(t) or t<=0 for t in (hold_seconds,release_seconds)):
            raise ValueError('Invalid stability duration')
        self.scene=scene;self.episode=episode;self.version=version
        self.bindings=tuple(bindings);self.hold_seconds=hold_seconds;self.release_seconds=release_seconds
        if (len({id(a) for a,_ in self.bindings})!=len(self.bindings)
                or any(arm not in ('arm_0','arm_1','arm_2') for _,arm in self.bindings)):
            raise ValueError('Ambiguous contact registration')
        self._tokens={};self._records={};self.generation=0;self.failure=None

    def _context(self,scene,episode):
        if self.failure is not None:raise ValueError('Contact fault is latched: '+self.failure)
        if scene is not self.scene or episode!=self.episode:raise ValueError('Stale scene/episode')

    def issue(self,actor,arm,*,scene,episode):
        self._context(scene,episode)
        if not any(actor is a and arm==b for a,b in self.bindings):raise ValueError('Unregistered actor/arm identity')
        token=object();self._tokens[token]=(actor,arm,self.version)
        return token

    def begin(self,token,*,actor,arm,scene,episode,step):
        self._context(scene,episode)
        entry=self._tokens.get(token)
        if entry is None or entry[0] is not actor or entry[1:]!=(arm,self.version):raise ValueError('Invalid or consumed contact token')
        if type(step) is not int or step<0:raise ValueError('Invalid physics step')
        if id(actor) in self._records or any(r.arm==arm for r in self._records.values()):raise ValueError('Already owned actor or occupied arm')
        del self._tokens[token];self.generation+=1
        record=ContactRecord(actor,arm,self.generation,step);self._records[id(actor)]=record
        return record

    def record(self,actor):
        r=self._records.get(id(actor))
        return r if r is not None and r.actor is actor else None

    def observe(self,actor,*,step,dt,bilateral,separated,stable):
        self._context(self.scene,self.episode)
        r=self.record(actor)
        if r is None:raise ValueError('Missing active contact record')
        if type(step) is not int or step<r.last_step or not math.isfinite(dt) or dt<=0:
            raise ValueError('Invalid physics clock')
        if any(type(x) is not bool for x in (bilateral,separated,stable)):raise ValueError('Invalid contact evidence')
        if step==r.last_step:return r.state
        if step!=r.last_step+1:r.stable_count=0
        r.last_step=step
        if r.state=='CLOSING':
            r.stable_count=r.stable_count+1 if bilateral and stable else 0
            if r.stable_count>=math.ceil(self.hold_seconds/dt):r.state='HELD';r.stable_count=0
        elif r.state=='RELEASING':
            r.stable_count=r.stable_count+1 if separated and stable else 0
            if r.stable_count>=math.ceil(self.release_seconds/dt):
                del self._records[id(actor)];return 'FREE'
        return r.state

    def finish_close(self,actor):
        self._context(self.scene,self.episode);r=self.record(actor)
        if r is None or r.state!='HELD':
            self.fault('Closure ended without verified hold');raise ValueError(self.failure)
        return r

    def release(self,actor):
        self._context(self.scene,self.episode);r=self.record(actor)
        if r is None or r.state!='HELD':raise ValueError('Release requires a held record')
        r.state='RELEASING';r.stable_count=0

    def fault(self,reason):
        self.failure=str(reason);self._tokens.clear()
        for r in self._records.values():r.state='FAULT';r.reason=self.failure

    def reset(self,scene,episode):
        self.scene=scene;self.episode=episode;self.bindings=()
        self._tokens.clear();self._records.clear();self.failure=None;self.generation+=1


class SupportLease:
    """Finite authority for an exact support surface, never for arm contact."""
    def __init__(self,surface,kind,*,height,center,half,depth_limit,speed_limit):
        values=(height,*center,*half,depth_limit,speed_limit)
        if (kind not in ('pickup','placement') or len(center)!=2 or len(half)!=2
                or not all(math.isfinite(x) for x in values)
                or min(*half,depth_limit,speed_limit)<=0):
            raise ValueError('Invalid support profile')
        self.surface=surface;self.kind=kind;self.height=height
        self.center=tuple(center);self.half=tuple(half)
        self.depth_limit=depth_limit;self.speed_limit=speed_limit;self.revoked=False

    def observe(self,*,surface,contact,bottom,xy_bounds,vertical_speed,actual_contact=None):
        if (actual_contact is not None and (type(actual_contact) is not bool or (actual_contact and not contact))):
            raise ValueError('Invalid actual support evidence')
        actual=contact if actual_contact is None else actual_contact
        if (type(contact) is not bool or len(xy_bounds)!=2
                or any(len(v)!=2 for v in xy_bounds)
                or not all(math.isfinite(x) for x in (bottom,vertical_speed,*xy_bounds[0],*xy_bounds[1]))
                or any(a>b for a,b in zip(*xy_bounds))):
            raise ValueError('Invalid support evidence')
        if not contact:
            if self.kind=='pickup' and bottom>self.height+self.depth_limit:self.revoked=True
            return False
        if self.revoked or surface is not self.surface:raise ValueError('Expired or incorrect support surface')
        if bottom<self.height-self.depth_limit:raise ValueError('Support penetration')
        # A held object already above its pickup plane and moving upward is
        # departing, not approaching. Speculative near-contact points can
        # persist during this departure; force/depth checks remain in force.
        departing=self.kind=='pickup' and bottom>self.height and vertical_speed>0
        if abs(vertical_speed)>self.speed_limit and not departing:
            raise ValueError('Support approach too fast')
        if self.kind=='pickup' and actual and vertical_speed<-.005:raise ValueError('Pickup support allows lift, not downward push')
        if any(xy_bounds[0][i]<self.center[i]-self.half[i] or
               xy_bounds[1][i]>self.center[i]+self.half[i] for i in range(2)):
            raise ValueError('Object outside registered support region')
        # Near evidence still validates the original approach envelope, but
        # cannot authorize a collision when actual evidence was requested.
        return actual
