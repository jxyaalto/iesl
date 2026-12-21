"""A real DQN trainer using only NumPy, including backpropagation and Adam.

Replay memory, a frozen target network, epsilon-greedy exploration, Huber loss
and gradient clipping follow the original teaching implementation. Every run
starts from random weights. No pretrained policy or stored learning curve is used.
"""
from dataclasses import replace,asdict
from time import perf_counter
import platform
import numpy as np
from plant import profiles,state,transition,simulate


class Network:
    def __init__(self,width=64,rng=None):
        rng = np.random.default_rng(7) if rng is None else rng
        self.width = width
        self.params = []
        for ins,outs in [(6,width),(width,width),(width,5)]:
            bound = 1/np.sqrt(ins)
            self.params.extend([rng.uniform(-bound,bound,(ins,outs)).astype(np.float32),
                                rng.uniform(-bound,bound,outs).astype(np.float32)])
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.adam_step = 0

    def forward(self,x):
        w1,b1,w2,b2,w3,b3 = self.params
        h1 = np.maximum(np.asarray(x,np.float32)@w1+b1,0)
        h2 = np.maximum(h1@w2+b2,0)
        return h2@w3+b3

    def clone(self):
        other = Network(self.width)
        other.params = [p.copy() for p in self.params]
        return other

    def loss_and_gradients(self,x,actions,targets):
        """Differentiate mean smooth-L1 loss for the chosen action of each sample."""
        w1,b1,w2,b2,w3,b3 = self.params
        h1 = np.maximum(x@w1+b1,0)
        h2 = np.maximum(h1@w2+b2,0)
        q = h2@w3+b3
        indices = np.arange(len(x))
        error = q[indices,actions]-targets
        loss = np.mean(np.where(np.abs(error)<1,.5*error**2,np.abs(error)-.5))
        dq = np.zeros_like(q)
        dq[indices,actions] = np.clip(error,-1,1)/len(x)
        dh2 = (dq@w3.T)*(h2>0)
        dh1 = (dh2@w2.T)*(h1>0)
        grads = [x.T@dh1,dh1.sum(0),h1.T@dh2,dh2.sum(0),h2.T@dq,dq.sum(0)]
        return float(loss),grads

    def update(self,x,actions,targets,learning_rate):
        loss,grads = self.loss_and_gradients(x,actions,targets)
        norm = np.sqrt(sum(float(np.sum(g*g)) for g in grads))
        scale = min(1.,5/(norm+1e-6))
        self.adam_step += 1
        t = self.adam_step
        for p,m,v,g in zip(self.params,self.m,self.v,grads):
            g = g*scale
            m *= .9; m += .1*g
            v *= .999; v += .001*g*g
            p -= learning_rate*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        return loss

    def serialize(self):
        return dict(width=self.width,parameters=[p.tolist() for p in self.params])

    @classmethod
    def deserialize(cls,data):
        width = data.get('width')
        if type(width) is not int or width not in [32,64,128]:
            raise ValueError('Imported network width must be 32, 64 or 128.')
        obj = cls(width)
        arrays = data.get('parameters',[])
        if not isinstance(arrays,list) or len(arrays)!=6:
            raise ValueError('A network must have six parameter arrays.')
        for target,values in zip(obj.params,arrays):
            a = np.asarray(values,np.float32)
            if a.shape != target.shape or not np.all(np.isfinite(a)):
                raise ValueError('Invalid network parameter values or shapes.')
            target[:] = a
        return obj


def parse_options(values=None):
    defaults = dict(episodes=1500,gamma=1.,seed=7,learning_rate=.0005,
                    batch_size=64,width=64,update_every=4)
    values = values or {}
    if set(values)-set(defaults): raise ValueError('Unknown training option.')
    defaults.update(values)
    o = defaults
    for name,low,high in [('episodes',50,3000),('seed',0,2**31-1),('update_every',1,8)]:
        if type(o[name]) is not int or not low<=o[name]<=high:
            raise ValueError(f'{name} must be an integer from {low} to {high}.')
    if o['width'] not in [32,64,128] or type(o['width']) is not int: raise ValueError('Invalid width.')
    if o['batch_size'] not in [32,64,128] or type(o['batch_size']) is not int: raise ValueError('Invalid batch size.')
    for name,low,high in [('gamma',0,1),('learning_rate',1e-5,.01)]:
        v=o[name]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or not low<=v<=high:
            raise ValueError(f'{name} must be in [{low}, {high}].')
    return o


class Trainer:
    def __init__(self,cfg,options=None,evaluate_test=True):
        self.evaluate_test=evaluate_test
        self.cfg,self.options = cfg,parse_options(options)
        o = self.options
        # Separate generators keep neural initialization independent of scenarios.
        self.rng = np.random.default_rng(o['seed'])
        self.q = Network(o['width'],np.random.default_rng(o['seed']+10_000))
        self.initial_q = self.q.clone()
        self.target = self.q.clone()
        self.capacity = 12_000
        self.states = np.empty((self.capacity,6),np.float32)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty(self.capacity,np.int64)
        self.rewards = np.empty(self.capacity,np.float32)
        self.dones = np.empty(self.capacity,np.float32)
        self.index=self.size=self.steps=self.updates=self.episode=0
        self.history=[]; self.episode_rewards=[]; self.episode_times=[]
        self.best_cost=float('inf'); self.best=None; self.best_episode=0
        self.status='running'; self.loss=0.; self.started=perf_counter()
        self.initial_validation=self.validate(self.q)
        self.initial_result=simulate('dqn',cfg,network=self.q) if evaluate_test else None
        self.final_report=None

    def validate(self,network):
        return float(np.mean([simulate('dqn',replace(self.cfg,seed=k),network=network)['cost']
                              for k in range(1_000_000,1_000_008)]))

    def advance(self,episodes=5):
        """Bounded work chunks let the browser show progress and accept Stop."""
        if self.status!='running': return self.public()
        o=self.options
        for _ in range(min(episodes,o['episodes']-self.episode)):
            self.episode+=1
            case=replace(self.cfg,seed=int(self.rng.integers(0,900_000)))
            day=profiles(case); energy=self.cfg.e0; reward_sum=0.
            epsilon=max(.03,1-self.episode/(.7*o['episodes']))
            for hour in range(24):
                s=state(hour,energy,day[hour],self.cfg)
                a=int(self.rng.integers(5)) if self.rng.random()<epsilon else int(np.argmax(self.q.forward(s)))
                row=transition(hour,energy,self.cfg.actions[a],day[hour],self.cfg)
                energy=row['energy_kwh']; reward_sum+=row['reward']
                ns=np.zeros(6,np.float32) if hour==23 else state(hour+1,energy,day[hour+1],self.cfg)
                i=self.index
                self.states[i],self.actions[i],self.rewards[i],self.next_states[i],self.dones[i]=s,a,row['reward'],ns,hour==23
                self.index=(i+1)%self.capacity; self.size=min(self.size+1,self.capacity); self.steps+=1
                if self.size>=512 and self.steps%o['update_every']==0:
                    ids=self.rng.choice(self.size,o['batch_size'],replace=False)
                    future=self.target.forward(self.next_states[ids]).max(1)
                    y=self.rewards[ids]+o['gamma']*(1-self.dones[ids])*future
                    self.loss=self.q.update(self.states[ids],self.actions[ids],y,o['learning_rate'])
                    self.updates+=1
                    if self.updates%200==0: self.target=self.q.clone()
            self.episode_rewards.append(reward_sum/100)
            self.episode_times.append(perf_counter()-self.started)
            if self.episode%25==0 or self.episode==o['episodes']:
                validation=self.validate(self.q)
                if validation<self.best_cost:
                    self.best_cost=validation; self.best=self.q.clone(); self.best_episode=self.episode
                self.history.append(dict(episode=self.episode,validation_cost=validation,
                                         exploratory_saving=reward_sum/100,epsilon=epsilon,
                                         loss=self.loss,updates=self.updates,
                                         seconds=perf_counter()-self.started))
        if self.episode>=o['episodes']: self.finish()
        return self.public()

    def finish(self,stopped=False):
        if self.status!='running': return
        if self.best is None:
            self.best=self.q.clone(); self.best_cost=self.validate(self.best); self.best_episode=self.episode
        self.status='stopped' if stopped else 'complete'
        self.final_report=simulate('dqn',self.cfg,network=self.best) if self.evaluate_test else None
        self.final_seconds=perf_counter()-self.started

    def public(self):
        changed=float(np.sqrt(sum(float(np.sum((p-q)**2)) for p,q in zip(self.q.params,self.initial_q.params))))
        return dict(status=self.status,episode=self.episode,episodes=self.options['episodes'],
                    runtime=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.system()),
                    options=self.options,settings=asdict(self.cfg),history=self.history,
                    episode_rewards=self.episode_rewards,episode_times=self.episode_times,
                    updates=self.updates,transitions=self.steps,replay_size=self.size,
                    seconds=getattr(self,'final_seconds',perf_counter()-self.started),
                    best_episode=self.best_episode,best_validation=None if self.best is None else self.best_cost,
                    initial_validation=self.initial_validation,initial_result=self.initial_result,
                    parameter_change_l2=changed,loss=self.loss,result=self.final_report)

    def export(self):
        if self.status=='running': raise ValueError('Finish or stop training before exporting.')
        return dict(format='esl-browser-dqn-v1',network=self.best.serialize(),
                    training=self.public(),description='Fresh NumPy DQN trained on real microgrid transitions.')
