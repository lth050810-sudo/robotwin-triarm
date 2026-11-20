"""RoboFactory U-Net/visual encoder with learned public-request fields."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from .free_qpos import FreeQposHead, eligible, reference_joints
from .observation import CAMERAS,LOW_DIM,low_dimension

class PandaRequestPolicy(nn.Module):
    def __init__(self,image_shape=(3,240,320),widths=(64,128,256),prediction_type='epsilon',include_time=False,membership_mode='binary',rotation_representation='quaternion',copy_lag_feedback=False,free_qpos=False,opening_targets=False):
        super().__init__()
        if prediction_type not in ('epsilon','sample'):raise ValueError('Unsupported diffusion prediction type')
        if membership_mode not in ('binary','categorical'):raise ValueError('Unsupported membership representation')
        self.config=dict(image_shape=list(image_shape),widths=list(widths),prediction_type=prediction_type,include_time=include_time,membership_mode=membership_mode,rotation_representation=rotation_representation)
        self.member_width=8 if membership_mode=='categorical' else 3
        low_dim=low_dimension(rotation_representation)+int(include_time)
        shape={'obs':{k:dict(shape=list(image_shape),type='rgb') for k in CAMERAS}}
        shape['obs']['low']=dict(shape=[low_dim],type='low_dim')
        rgb=resnet18(weights=None);rgb.fc=nn.Identity()
        self.encoder=MultiImageObsEncoder(shape,rgb,use_group_norm=True,imagenet_norm=True)
        self.context=nn.Sequential(nn.Linear((512*4+low_dim)*3,256),nn.Mish(),nn.Linear(256,256))
        self.discrete=nn.Linear(256,8*(8+self.member_width+3+300+3+3))
        self.unet=ConditionalUnet1D(48,global_cond_dim=256+8*8,down_dims=widths,diffusion_step_embed_dim=128,cond_predict_scale=True)
        self.scheduler=DDPMScheduler(num_train_timesteps=100,beta_schedule='squaredcos_cap_v2',prediction_type=prediction_type,clip_sample=True)
        self.register_buffer('action_center',torch.zeros(48));self.register_buffer('action_scale',torch.ones(48))
        self.register_buffer('low_center',torch.zeros(low_dim));self.register_buffer('low_scale',torch.ones(low_dim))
        if copy_lag_feedback:
            self.config['copy_lag_feedback'] = True
            self.copy_residual = nn.Sequential(nn.Linear(256, 64), nn.SiLU(), nn.Linear(64, 3))
            self.copy_feedback = nn.Linear(5, 3, bias=False)
            nn.init.zeros_(self.copy_residual[-1].weight)
            nn.init.zeros_(self.copy_residual[-1].bias)
            nn.init.zeros_(self.copy_feedback.weight)

        if free_qpos:
            self.config['free_qpos'] = True
            self.free_qpos = FreeQposHead(low_dim)

        if opening_targets:
            from .opening_model import OpeningTargets
            self.config['opening_targets'] = True
            self.opening_targets = OpeningTargets()

    def current_copy_logits(self, context, base_logits, feedback):
        return base_logits + self.copy_residual(F.layer_norm(context, (context.shape[-1],))) + self.copy_feedback(feedback)

    def features(self,obs):
        b=obs['low'].shape[0]
        flattened={k:v.reshape(b*3,*v.shape[2:]) for k,v in obs.items() if k not in ('copy_lag_feedback','opening_view')}
        flattened['low']=(flattened['low']-self.low_center)/self.low_scale
        return self.context(self.encoder(flattened).reshape(b,-1))
    def heads(self,context):
        start=8+self.member_width
        x=self.discrete(context).reshape(-1,8,317+self.member_width)
        return x[...,:8],x[...,8:start],x[...,start:start+3],x[...,start+3:start+303],x[...,start+303:start+306],x[...,start+306:start+309]
    def decode_members(self,logits,kind):
        if self.config['membership_mode']=='binary':return logits>0
        scores=logits.clone()
        # Grammar constraint only: a contact request cannot name zero arms.
        # The model chooses the most probable permitted joint member set.
        if kind>=2:scores[0]=-torch.inf
        mask=int(scores.argmax())
        return torch.tensor([bool(mask&(1<<i)) for i in range(3)],device=logits.device)
    def diffusion_condition(self,context,kind_logits):
        # Same observable, predicted condition during training and deployment.
        # Refusal/padding validity is supervision metadata, never a model input.
        return torch.cat([context,kind_logits.softmax(-1).detach().flatten(1)],dim=-1)
    def compute_loss(self,batch):
        context=self.features(batch['obs']);kind,members,support,duration,copy_pose,copy_grip=self.heads(context)
        valid=batch['valid'].float();denom=valid.sum().clamp(min=1)
        categorical=(F.cross_entropy(kind.transpose(1,2),batch['kind'],reduction='none')*valid).sum()/denom
        if self.config['membership_mode']=='categorical':
            target=(batch['members'].long()*torch.tensor([1,2,4],device=members.device)).sum(-1)
            member_loss=F.cross_entropy(members.transpose(1,2),target,reduction='none')
        else:member_loss=F.binary_cross_entropy_with_logits(members,batch['members'].float(),reduction='none').mean(-1)
        binary=((member_loss+F.binary_cross_entropy_with_logits(support,batch['support'].float(),reduction='none').mean(-1))*valid).sum()/denom
        contact=valid*(batch['kind']>=2)
        move=valid*(batch['kind']<2)
        reuse=sum((F.binary_cross_entropy_with_logits(logits,batch.get(key,torch.zeros_like(logits)).float(),reduction='none').mean(-1)*move).sum()/move.sum().clamp(min=1) for key,logits in [('copy_pose',copy_pose),('copy_grip',copy_grip)])
        timed=(F.cross_entropy(duration.transpose(1,2),(batch['duration']-1).clamp(0,299),reduction='none')*contact).sum()/contact.sum().clamp(min=1)
        clean=(batch['continuous'].float()-self.action_center)/self.action_scale
        mask=batch['continuous_valid'].bool() & batch['valid'][...,None]
        clean=torch.where(mask,clean,0.)
        noise=torch.randn_like(clean);t=torch.randint(0,100,(len(clean),),device=clean.device)
        noisy=self.scheduler.add_noise(clean,noise,t)
        cond=self.diffusion_condition(context,kind)
        predicted=self.unet(noisy,t,global_cond=cond)
        target=noise if self.scheduler.config.prediction_type=='epsilon' else clean
        diffusion=((predicted-target).square()*mask).sum()/mask.sum().clamp(min=1)
        return dict(total=categorical+binary+timed+diffusion+reuse,kind=categorical,membership=binary,duration=timed,diffusion=diffusion,reuse=reuse)
    @torch.no_grad()
    def predict_request(self,obs,generator=None,release_contact=None,audit=None):
        context=self.features(obs);kind,members,support,duration,copy_pose,copy_grip=self.heads(context)
        types=kind.argmax(-1);cond=self.diffusion_condition(context,kind)
        a=torch.randn((len(types),8,48),device=context.device,generator=generator)
        self.scheduler.set_timesteps(100)
        for t in self.scheduler.timesteps:
            pred=self.unet(a,t,global_cond=cond)
            a=self.scheduler.step(pred,t,a,generator=generator).prev_sample
        continuous=a*self.action_scale+self.action_center
        current=int(types[0,2])
        mask = None
        ticks = int(duration[0,2].argmax()) + 1
        if release_contact is not None or audit is not None:
            k, m, s = [v[0,2].detach().cpu().numpy() for v in (kind, members, support)]
            if audit is not None:
                audit.update(kind_logits=k.tolist(),member_logits=m.tolist(),support_logits=s.tolist())
            if release_contact is not None:
                from .release import select_release
                current, mask, ticks = select_release(k, m, s, ticks, release_contact)
        if self.config.get('copy_lag_feedback'):
            copy_pose[:, 2] = self.current_copy_logits(context, copy_pose[:, 2], obs['copy_lag_feedback'])
        if current == 0 and self.config.get('free_qpos'):
            low = obs['low'][:, -1]
            if eligible(low, self.config['rotation_representation']).item():
                delta = self.free_qpos(context, (low-self.low_center)/self.low_scale)
                targets = reference_joints(low) + delta
                if self.config.get('opening_targets') and obs['opening_view'][0,-1] > 0:
                    targets = self.opening_targets(obs['opening_view'][:,:-1],obs['low'],targets)
                arm_joints = continuous[:, 2, :24].reshape(-1, 3, 8)[:, :, :7]
                arm_joints.copy_(torch.where((copy_pose[:, 2] <= 0).unsqueeze(-1), targets, arm_joints))
        current_members = self.decode_members(members[0, 2], current)
        if mask is not None:
            current_members = torch.tensor([bool(mask & (1 << i)) for i in range(3)],device=context.device)
        current_support = (support[0, 2] > 0) & current_members
        if mask is not None and current == 6:
            current_support = current_members.clone()
        return dict(kind=current,continuous=continuous[0,2].cpu().numpy(),members=current_members.cpu().numpy(),support=current_support.cpu().numpy(),copy_pose=(copy_pose[0,2]>0).cpu().numpy(),copy_grip=(copy_grip[0,2]>0).cpu().numpy(),duration=ticks)
