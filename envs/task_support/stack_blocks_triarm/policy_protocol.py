"""Strict task-local wire format. Parsing never grants contact authority."""
import copy
import math

PROTOCOL = 'policy_contact_v2'
EMBODIMENT = 'franka_panda_triarm'
JOINT_DIMS = [7,7,7]
SIDES = ('left', 'right', 'third')
OPS = {'begin_close', 'continue_close', 'begin_release', 'continue_release', 'hold', 'continue_hold'}
HEADER = {'protocol', 'embodiment', 'arm_joint_dims', 'episode_generation', 'sequence', 'kind'}


def _identity(item, *, operation):
    required = {'arm', 'object'} | ({'op'} if operation else set())
    if type(item) is not dict or not required <= item.keys() or set(item)-required-{'support'}:
        raise ValueError('Invalid request fields')
    arm=item['arm']
    if arm not in ('arm_0','arm_1','arm_2') or item['object'] != 'block_'+arm[-1]:
        raise ValueError('Object/arm is not registered')
    support='table' if arm=='arm_0' else 'block_'+str(int(arm[-1])-1)
    if 'support' in item and item['support'] != support:
        raise ValueError('Incorrect support identity')
    if operation:
        if item['op'] not in OPS:
            raise ValueError('Unknown contact operation')
        if item['op']=='begin_release' and 'support' not in item:
            raise ValueError('Release requires explicit support')
        if 'support' in item and item['op'] not in ('begin_release','continue_release'):
            raise ValueError('Support is not a closing or holding request')


def parse_packet(packet, *, generation, sequence):
    if type(packet) is not dict or not HEADER <= packet.keys():
        raise ValueError('Missing protocol header')
    if (packet['protocol'] != PROTOCOL or packet['embodiment'] != EMBODIMENT
            or type(packet['arm_joint_dims']) is not list or packet['arm_joint_dims'] != JOINT_DIMS
            or any(type(v) is not int for v in packet['arm_joint_dims'])
            or packet['episode_generation'] != generation
            or type(packet['sequence']) is not int or packet['sequence'] != sequence):
        raise ValueError('Wrong protocol, episode or sequence')
    kind=packet['kind']
    if kind=='move':
        if set(packet)!=HEADER|{'action_type','action','holding'}:
            raise ValueError('Move cannot contain contact operations or duration')
        action=packet['action'];mode=packet['action_type']
        if mode not in ('qpos','ee') or type(action) is not list or len(action)!=24:
            raise ValueError('Invalid fixed-task move layout')
        if any(type(v) not in (int,float) or not math.isfinite(v) for v in action):
            raise ValueError('Invalid move value')
        requests=packet['holding']
        if type(requests) is not list or len(requests)>3:
            raise ValueError('Invalid holding list')
        for item in requests:_identity(item,operation=False)
    elif kind=='contact':
        if set(packet)!=HEADER|{'duration_steps','requests'}:
            raise ValueError('Contact cannot contain arm goals')
        n=packet['duration_steps'];requests=packet['requests']
        if type(n) is not int or not 1<=n<=300:
            raise ValueError('Invalid explicit physical-step allowance')
        if type(requests) is not list or not 1<=len(requests)<=3:
            raise ValueError('Invalid contact request list')
        for item in requests:_identity(item,operation=True)
        ops={item['op'] for item in requests}
        if len(ops)!=1 or ('release' in next(iter(ops)) and len(requests)!=1):
            raise ValueError('Incompatible simultaneous contact requests')
    else:
        raise ValueError('Unknown packet kind')
    if len({r['arm'] for r in requests})!=len(requests):
        raise ValueError('Repeated arm')
    return copy.deepcopy(packet)
