"""Skid-steer preview dynamics. Nominal settings are estimates. Only an explicit
field profile enables the mat-relative fitted response for replay.

No connection to hardware. Input signs match Robot: positive is forward.
"""
import math


def motor_target(command,gain,config,side=None):
    command=max(-1.0,min(1.0,float(command)))
    dead=config.get(str(side)+'_deadband',config['motor_deadband'])
    if abs(command)<=dead: return 0.0
    return math.copysign((abs(command)-dead)/(1-dead),command)*gain*config['max_track_speed_m_s']


def integrate(pose,velocities,left,right,seconds,config):
    if seconds<=0 or seconds>10: raise ValueError('Preview duration must be (0,10] seconds')
    if config['effective_track_separation_m']<=0 or config['time_constant_s']<0:
        raise ValueError('Invalid drive calibration')
    pose=dict(pose);vl,vr=velocities
    n=math.ceil(seconds/.01);dt=seconds/n
    field=config.get('field')
    separation=config['effective_track_separation_m']
    pivot_offset = 0.
    if field:
        # Both package imports and the standalone Blender scripts are supported.
        if __package__:
            from .field_drive import high_weight, targets
        else:
            from field_drive import high_weight, targets
        desired,rotation,turn_tau=targets(left,right,config)
        speed=(vl+vr)/2;omega=(vr-vl)/separation
        reverse=min(left,right)<-config['motor_deadband']
        slow=abs(desired)<abs(speed) or desired*speed<0
        tau=field['brake_tau_s'] if slow else field['accel_tau_s']
        if reverse:
            tau=config['time_constant_s']
        linear=-math.expm1(-dt/tau) if tau>0 else 1
        angular=-math.expm1(-dt/turn_tau) if turn_tau>0 else 1
        high = field.get('high_forward')
        if high:
            pivot_offset = high_weight(left, right, high)*high['pivot_offset_W']*config['map_side_m']
    else:
        tl=motor_target(left,config['left_gain'],config,'left')
        tr=motor_target(right,config['right_gain'],config,'right')
        tau=config.get('coast_time_s',config['time_constant_s']) if left==right==0 else config['time_constant_s']
        alpha=1-math.exp(-dt/tau) if tau>0 else 1
    for _ in range(n):
        if field:
            speed+=(desired-speed)*linear;omega+=(rotation-omega)*angular
            vl=speed-omega*separation/2;vr=speed+omega*separation/2
        else:
            vl+=(tl-vl)*alpha;vr+=(tr-vr)*alpha
            speed=(vl+vr)/2;omega=(vr-vl)/separation
        theta=pose['yaw'];dtheta=omega*dt
        if abs(omega)>1e-10:
            pose['x']+=speed/omega*(math.sin(theta+dtheta)-math.sin(theta))
            pose['y']-=speed/omega*(math.cos(theta+dtheta)-math.cos(theta))
            # The observed belt midpoint can be displaced along the body from the turning axis.
            if pivot_offset:
                pose['x'] += pivot_offset*(math.cos(theta+dtheta)-math.cos(theta))
                pose['y'] += pivot_offset*(math.sin(theta+dtheta)-math.sin(theta))
        else:
            pose['x']+=speed*dt*math.cos(theta);pose['y']+=speed*dt*math.sin(theta)
        pose['yaw']=(theta+dtheta+math.pi)%(2*math.pi)-math.pi
    return pose,(vl,vr)


KEY_ACTIONS={'W':'forward','UP_ARROW':'forward','S':'back','DOWN_ARROW':'back',
             'A':'left','LEFT_ARROW':'left','D':'right','RIGHT_ARROW':'right'}


def velocity_commands(speed,turn,config):
    """Desired body m/s and rad/s -> PWM, with common saturation preserving curvature."""
    half=config['effective_track_separation_m']/2
    vl,vr=speed-turn*half,speed+turn*half
    limits=[config['max_track_speed_m_s']*config[k] for k in ('left_gain','right_gain')]
    if min(limits)<=0:raise ValueError('Preview motor gains/speed must be positive')
    ratio=max(1,abs(vl)/limits[0],abs(vr)/limits[1])
    def inverse(v,limit,side):
        dead=config.get(side+'_deadband',config['motor_deadband'])
        return math.copysign(dead+(1-dead)*abs(v)/limit,v) if abs(v)>1e-12 else 0.0
    return inverse(vl/ratio,limits[0],'left'),inverse(vr/ratio,limits[1],'right')


class KeyboardDrive:
    """Pure input/time state, testable without Blender or real key injection."""
    def __init__(self,max_dt=.05):
        self.keys=set();self.blocked=set();self.velocities=(0.,0.);self.last_time=None;self.max_dt=max_dt
        self.discarded_time_s=0.0

    def clear(self,block_held=False):
        if block_held:self.blocked.update(self.keys)
        else:self.blocked.clear()
        self.keys.clear();self.velocities=(0.,0.);self.last_time=None

    def event(self,key,value):
        if key not in KEY_ACTIONS and key not in ('LEFT_SHIFT','RIGHT_SHIFT'):return False
        if value=='RELEASE':
            self.keys.discard(key);self.blocked.discard(key)
            if not any(k in KEY_ACTIONS for k in self.keys):self.velocities=(0.,0.)
        elif value=='PRESS' and key not in self.blocked:self.keys.add(key)
        return True

    def commands(self,speed,turn,config,slow=.25):
        actions={KEY_ACTIONS[k] for k in self.keys if k in KEY_ACTIONS}
        v=speed*(int('forward' in actions)-int('back' in actions))
        omega=turn*(int('left' in actions)-int('right' in actions))
        if {'LEFT_SHIFT','RIGHT_SHIFT'}&self.keys:v*=slow;omega*=slow
        return velocity_commands(v,omega,config)

    def step(self,pose,now,speed,turn,config):
        elapsed=0 if self.last_time is None else max(0,now-self.last_time)
        self.last_time=now
        dt=min(elapsed,self.max_dt);self.discarded_time_s+=max(0,elapsed-dt)
        if dt<=0:return dict(pose)
        left,right=self.commands(speed,turn,config)
        if not any(k in KEY_ACTIONS for k in self.keys):self.velocities=(0.,0.);return dict(pose)
        candidate,self.velocities=integrate(pose,self.velocities,left,right,dt,config)
        return candidate
