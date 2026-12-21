"""Hourly microgrid physics and exact five-action MPC. Runs with NumPy only.

Power is measured on the AC side. Positive battery power charges the battery.
Each step lasts one hour, so a power of 1 kW transfers 1 kWh before losses.
"""
from dataclasses import dataclass, asdict, replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import numpy as np

nominal_day = np.load(Path(__file__).parent / 'assets' / 'nominal_day.npy')


@dataclass(frozen=True)
class Settings:
    capacity: float = 20.0
    power: float = 4.0
    efficiency: float = .95
    initial_soc: float = .10
    wear: float = .003
    noise: float = .05
    seed: int = 2_000_000
    load_scale: float = 1.0
    wind_scale: float = 1.0
    solar_scale: float = 1.0
    price_scale: float = 1.0

    @classmethod
    def parse(cls, values=None):
        values = values or {}
        if set(values) - set(cls.__dataclass_fields__):
            raise ValueError('Unknown scenario setting.')
        obj = cls(**values)
        bounds = dict(capacity=(5,80), power=(.5,10), efficiency=(.75,1),
                      initial_soc=(.1,.9), wear=(0,.05), noise=(0,.2),
                      load_scale=(.25,2), wind_scale=(.25,2),
                      solar_scale=(0,3), price_scale=(.25,3))
        for key, (low, high) in bounds.items():
            value = getattr(obj,key)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or not low <= value <= high:
                raise ValueError(f'{key} must be in [{low}, {high}].')
        if type(obj.seed) is not int or not 0 <= obj.seed < 2**32:
            raise ValueError('Scenario seed must be an unsigned integer.')
        return obj

    @property
    def emin(self): return .1*self.capacity
    @property
    def emax(self): return .9*self.capacity
    @property
    def e0(self): return self.initial_soc*self.capacity
    @property
    def actions(self): return np.array([-1,-.5,0,.5,1])*self.power


def profiles(cfg, nominal=False):
    day = nominal_day.copy()
    if not nominal:
        day *= np.random.default_rng(cfg.seed).uniform(1-cfg.noise,1+cfg.noise,(24,4))
    return day*np.array([cfg.price_scale,cfg.load_scale,cfg.wind_scale,cfg.solar_scale])


def bess_step(energy_kwh, requested_kw, cfg):
    """Apply battery energy/power limits; return (next energy, actual AC power)."""
    if requested_kw >= 0:
        actual = min(requested_kw,cfg.power,max(0.,cfg.emax-energy_kwh)/cfg.efficiency)
        next_energy = energy_kwh+actual*cfg.efficiency
    else:
        actual = -min(-requested_kw,cfg.power,max(0.,energy_kwh-cfg.emin)*cfg.efficiency)
        next_energy = energy_kwh+actual/cfg.efficiency
    return float(next_energy),float(actual)


def transition(hour, energy, request, profile, cfg):
    energy_after,power = bess_step(energy,float(request),cfg)
    price,load,wind,solar = map(float,profile)
    net = load-wind-solar
    grid = max(net+power,0.)
    curtailed = max(-net-power,0.)
    idle_cost = max(net,0.)*price
    grid_cost = grid*price
    wear_cost = cfg.wear*abs(power)
    cost = grid_cost+wear_cost
    return dict(hour=int(hour),price_eur_kwh=price,load_kw=load,wind_kw=wind,solar_kw=solar,
                requested_kw=float(request),battery_kw=power,grid_kw=grid,
                curtailment_kw=curtailed,energy_before_kwh=float(energy),
                energy_kwh=energy_after,soc=energy_after/cfg.capacity,
                grid_cost_eur=grid_cost,wear_cost_eur=wear_cost,cost_eur=cost,
                idle_cost_eur=idle_cost,reward=100*(idle_cost-cost))


def state(hour, energy, profile, cfg):
    """Six dimensionless inputs: hour, SOC, price, load, wind and solar."""
    return np.array([hour/23,energy/cfg.capacity,*(np.asarray(profile)/[.06,8,8,2])],np.float32)


def optimal_plan(day, cfg, initial_energy):
    """Exact reachable-state dynamic program, including saturated battery actions.

No SOC grid approximation is used. Values are rounded only for cache keys.
The objective is the undiscounted sum of electricity and battery wear costs.
There is no terminal inventory value or imposed end-of-day SOC target.
"""
    actions = cfg.actions
    @lru_cache(maxsize=None)
    def value(t, energy):
        if t == len(day): return 0.,2
        choices = []
        for request in actions:
            row = transition(t,energy,request,day[t],cfg)
            future,_ = value(t+1,round(row['energy_kwh'],9))
            choices.append(row['cost_eur']+future)
        best = min(range(5),key=lambda a:(round(choices[a],12),abs(actions[a])))
        return choices[best],best
    energy = float(initial_energy)
    objective,_ = value(0,round(energy,9))
    plan = []
    for t in range(len(day)):
        _,action = value(t,round(energy,9))
        plan.append(float(actions[action]))
        energy,_ = bess_step(energy,actions[action],cfg)
    return plan,float(objective),value.cache_info().currsize


def simulate(method, cfg, network=None, horizon=6, day=None):
    if method not in ['idle','mpc','dqn','sac','full']: raise ValueError('Unknown dispatch method.')
    if type(horizon) is not int or not 1 <= horizon <= 8:
        raise ValueError('MPC horizon must be an integer from 1 to 8 hours.')
    if method in ['dqn','sac'] and network is None: raise ValueError('Train or import the policy first.')
    day = profiles(cfg) if day is None else day
    expected_day = profiles(cfg,nominal=True)
    energy,rows,nodes = cfg.e0,[],0
    started = perf_counter()
    if method == 'full':
        plan,_,nodes = optimal_plan(day,cfg,cfg.e0)
    for hour in range(24):
        if method == 'idle': request = 0.
        elif method == 'full': request = plan[hour]
        elif method == 'dqn':
            q = network.forward(state(hour,energy,day[hour],cfg))
            request = cfg.actions[int(np.argmax(q))]
        elif method == 'sac':
            request = cfg.power * network.deterministic(state(hour,energy,day[hour],cfg))
        else:
            # Only the CURRENT realized value is revealed. Future slots use the
            # unperturbed profile; the optimizer never sees future realized noise.
            outlook = expected_day[hour:min(24,hour+horizon)].copy()
            outlook[0] = day[hour]
            plan,_,count = optimal_plan(outlook,cfg,energy)
            request,nodes = plan[0],nodes+count
        row = transition(hour,energy,request,day[hour],cfg)
        row['state'] = state(hour,energy,day[hour],cfg).tolist()
        if method == 'dqn': row['q_values'] = q.tolist()
        rows.append(row)
        energy = row['energy_kwh']
    cost = sum(r['cost_eur'] for r in rows)
    baseline = sum(r['idle_cost_eur'] for r in rows)
    return dict(method=method,label=f'MPC · {horizon} h' if method=='mpc' else 'DQN · trained in browser' if method=='dqn' else 'SAC · continuous power' if method=='sac' else 'Full day · five actions' if method=='full' else 'No battery',
                horizon=horizon if method=='mpc' else None,rows=rows,cost=cost,idle=baseline,
                saving=100*(1-cost/baseline) if baseline>1e-12 else 0.,
                runtime_ms=1000*(perf_counter()-started),nodes=nodes,
                total_reward=sum(r['reward'] for r in rows),final_energy=energy)


def manual_dispatch(cfg, actions, network=None):
    """Replay a student's decisions and preview all five next physical actions."""
    if not isinstance(actions,list) or len(actions)>24:
        raise ValueError('Choose at most 24 hourly actions.')
    if any(not ((type(a) is int and 0<=a<5) or
                (isinstance(a,dict) and set(a)=={'power_kw'} and type(a['power_kw']) in [int,float]
                 and np.isfinite(a['power_kw']) and abs(a['power_kw'])<=cfg.power+1e-6)) for a in actions):
        raise ValueError('Manual actions must be indices 0..4 or finite continuous power requests.')
    day=profiles(cfg);energy=cfg.e0;rows=[]
    for hour,action in enumerate(actions):
        request=action['power_kw'] if isinstance(action,dict) else cfg.actions[action]
        row=transition(hour,energy,request,day[hour],cfg)
        rows.append(row);energy=row['energy_kwh']
    hour=len(actions);done=hour==24
    s=[] if done else state(hour,energy,day[hour],cfg).tolist()
    return dict(hour=hour,energy=energy,soc=energy/cfg.capacity,rows=rows,
                state=s,complete=done,cost=sum(r['cost_eur'] for r in rows),
                baseline=sum(r['idle_cost_eur'] for r in rows),
                previews=[] if done else [transition(hour,energy,p,day[hour],cfg) for p in cfg.actions],
                q_values=None if done or network is None else network.forward(s).tolist())
