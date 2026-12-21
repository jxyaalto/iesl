"""Continuous Soft Actor-Critic in NumPy, for actual browser training.

Tanh-Gaussian reparameterized actor, two independent Q critics, Polyak targets,
and automatic entropy tuning follow modern SAC (Haarnoja et al.; see README).
The actor outputs a continuous normalized AC-power request in [-1, 1].
Only the environment's physical battery limits can reduce the requested kW.
No pretrained weights, discrete rounding, rule policy or optimal plan is used.
"""
from dataclasses import replace, asdict
from time import perf_counter
import platform
import numpy as np
from plant import profiles, state, transition, simulate


class MLP:
    """Two ReLU hidden layers, with explicit reverse-mode derivatives and Adam."""
    def __init__(self, inputs, outputs, width=64, rng=None):
        rng = np.random.default_rng(7) if rng is None else rng
        self.inputs, self.outputs, self.width = inputs, outputs, width
        self.params = []
        for ins, outs in [(inputs, width), (width, width), (width, outputs)]:
            bound = 1 / np.sqrt(ins)
            self.params += [rng.uniform(-bound, bound, (ins, outs)).astype(np.float32),
                            rng.uniform(-bound, bound, outs).astype(np.float32)]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.adam_step = 0

    def forward(self, x, cache=False):
        x = np.asarray(x, np.float32)
        w1, b1, w2, b2, w3, b3 = self.params
        h1 = np.maximum(x @ w1 + b1, 0)
        h2 = np.maximum(h1 @ w2 + b2, 0)
        y = h2 @ w3 + b3
        return (y, (x, h1, h2)) if cache else y

    def backward(self, cache, dy):
        x, h1, h2 = cache
        w1, _, w2, _, w3, _ = self.params
        dh2 = (dy @ w3.T) * (h2 > 0)
        dh1 = (dh2 @ w2.T) * (h1 > 0)
        gradients = [x.T @ dh1, dh1.sum(0), h1.T @ dh2, dh2.sum(0),
                     h2.T @ dy, dy.sum(0)]
        return dh1 @ w1.T, gradients

    def apply(self, gradients, lr, max_norm=20.):
        norm = np.sqrt(sum(float(np.sum(g * g)) for g in gradients))
        scale = min(1., max_norm / (norm + 1e-8))
        self.adam_step += 1
        t = self.adam_step
        for p, m, v, g in zip(self.params, self.m, self.v, gradients):
            g = g * scale
            m *= .9; m += .1 * g
            v *= .999; v += .001 * g * g
            p -= lr * (m / (1 - .9**t)) / (np.sqrt(v / (1 - .999**t)) + 1e-8)

    def clone(self):
        obj = MLP(self.inputs, self.outputs, self.width)
        obj.params = [p.copy() for p in self.params]
        return obj


class Actor(MLP):
    """Outputs Gaussian mean and log standard deviation, then squashes with tanh."""
    def __init__(self, width=64, rng=None):
        super().__init__(6, 2, width, rng)

    def sample(self, states, rng=None, epsilon=None, cache=False):
        outputs, activations = self.forward(states, cache=True)
        mu, raw_log_std = outputs[:, :1], outputs[:, 1:]
        log_std = np.clip(raw_log_std, -5., 2.)
        std = np.exp(log_std)
        if epsilon is None:
            epsilon = rng.standard_normal(mu.shape).astype(np.float32)
        u = mu + std * epsilon
        action = np.tanh(u)
        # Stable log(1 - tanh(u)^2), including strongly saturated samples.
        log_jacobian = 2 * (np.log(2.) - u - np.logaddexp(0., -2 * u))
        logp = -.5 * epsilon**2 - log_std - .5 * np.log(2 * np.pi) - log_jacobian
        if cache:
            return action, logp, (activations, raw_log_std, std, epsilon, action)
        return action, logp

    def deterministic(self, observation):
        return float(np.tanh(self.forward(np.asarray(observation)[None])[0, 0]))

    def clone(self):
        obj = Actor(self.width)
        obj.params = [p.copy() for p in self.params]
        return obj

    def serialize(self):
        return dict(width=self.width, parameters=[p.tolist() for p in self.params])

    @classmethod
    def deserialize(cls, data):
        width = data.get('width')
        if type(width) is not int or width not in [32, 64, 128]:
            raise ValueError('Imported SAC actor width must be 32, 64 or 128.')
        obj = cls(width)
        arrays = data.get('parameters', [])
        if not isinstance(arrays, list) or len(arrays) != 6:
            raise ValueError('An SAC actor must have six parameter arrays.')
        for target, values in zip(obj.params, arrays):
            a = np.asarray(values, np.float32)
            if a.shape != target.shape or not np.all(np.isfinite(a)):
                raise ValueError('Invalid SAC actor parameters or shapes.')
            target[:] = a
        return obj


def critic_loss_gradients(critic, states, actions, targets):
    x = np.concatenate([states, actions], axis=1)
    q, cache = critic.forward(x, cache=True)
    error = q - targets
    _, gradients = critic.backward(cache, 2 * error / len(states))
    return float(np.mean(error**2)), gradients


def actor_loss_gradients(actor, critics, states, alpha, epsilon):
    """Differentiate E[alpha log pi(a|s) - min(Q1,Q2)] through the sampled action."""
    actions, logp, cache = actor.sample(states, epsilon=epsilon, cache=True)
    qs, da = [], []
    for critic in critics:
        q, cc = critic.forward(np.concatenate([states, actions], 1), cache=True)
        dx, _ = critic.backward(cc, np.ones_like(q))
        qs.append(q); da.append(dx[:, -1:])
    dq_da = np.where(qs[0] <= qs[1], da[0], da[1])
    activations, raw_log_std, std, eps, a = cache
    n = len(states)
    # log pi has explicit derivative -1 w.r.t. log std and 2*tanh(u) w.r.t. u.
    du = (2 * alpha * a - dq_da * (1 - a * a)) / n
    d_log_std = (du * std * eps - alpha / n) * ((raw_log_std > -5) & (raw_log_std < 2))
    _, gradients = actor.backward(activations, np.concatenate([du, d_log_std], 1))
    loss = np.mean(alpha * logp - np.minimum(*qs))
    return float(loss), gradients, logp


def parse_options(values=None):
    options = dict(episodes=3000, gamma=1., seed=7, learning_rate=.0003,
                   batch_size=64, width=64, update_every=4, alpha=.2, tau=.005,
                   adaptive_alpha=True, target_entropy=-1.)
    values = values or {}
    if set(values) - set(options):
        raise ValueError('Unknown SAC training option.')
    options.update(values)
    for name, low, high in [('episodes', 50, 5000), ('seed', 0, 2**31-1), ('update_every', 1, 8)]:
        v = options[name]
        if type(v) is not int or not low <= v <= high:
            raise ValueError(f'{name} must be an integer from {low} to {high}.')
    for name in ['width', 'batch_size']:
        if type(options[name]) is not int or options[name] not in [32, 64, 128]:
            raise ValueError(f'Invalid SAC {name}.')
    for name, low, high in [('gamma', 0, 1), ('learning_rate', 1e-5, .01),
                            ('alpha', .001, 2), ('tau', .001, .1), ('target_entropy', -3, 0)]:
        v = options[name]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or not low <= v <= high:
            raise ValueError(f'SAC {name} must be in [{low}, {high}].')
    if type(options['adaptive_alpha']) is not bool:
        raise ValueError('adaptive_alpha must be true or false.')
    return options


class SACTrainer:
    def __init__(self, cfg, options=None, evaluate_test=True):
        self.evaluate_test = evaluate_test
        self.cfg, self.options = cfg, parse_options(options)
        o = self.options
        self.rng = np.random.default_rng(o['seed'])
        # Independent streams keep scenarios separate from neural initialization.
        self.case_rng = np.random.default_rng(o['seed'] + 20_000)
        self.actor = Actor(o['width'], np.random.default_rng(o['seed'] + 10_000))
        self.initial_actor = self.actor.clone()
        self.critics = [MLP(7, 1, o['width'], np.random.default_rng(o['seed'] + k)) for k in [11_000, 12_000]]
        self.targets = [q.clone() for q in self.critics]
        self.log_alpha = float(np.log(o['alpha']))
        self.alpha_m = self.alpha_v = 0.
        self.alpha_steps = 0
        self.capacity = 30_000
        self.states = np.empty((self.capacity, 6), np.float32)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty((self.capacity, 1), np.float32)
        self.rewards = np.empty((self.capacity, 1), np.float32)
        self.dones = np.empty_like(self.rewards)
        self.index = self.size = self.steps = self.updates = self.episode = 0
        self.history = []; self.episode_rewards = []; self.episode_times = []
        self.status = 'running'; self.loss = self.actor_loss = 0.
        self.best_cost = float('inf'); self.best = None; self.best_episode = 0
        self.started = perf_counter(); self.final_report = None
        self.initial_validation = self.validate(self.actor)
        self.initial_result = simulate('sac', cfg, network=self.actor) if evaluate_test else None

    @property
    def alpha(self):
        return float(np.exp(self.log_alpha))

    def validate(self, actor):
        return float(np.mean([simulate('sac', replace(self.cfg, seed=k), network=actor)['cost']
                              for k in range(1_000_000, 1_000_008)]))

    def update(self):
        o = self.options
        ids = self.rng.choice(self.size, o['batch_size'], replace=False)
        s, ns, a, r, done = [x[ids] for x in [self.states, self.next_states, self.actions, self.rewards, self.dones]]
        next_a, next_logp = self.actor.sample(ns, self.rng)
        target_x = np.concatenate([ns, next_a], 1)
        next_q = np.minimum(*[q.forward(target_x) for q in self.targets])
        y = r + o['gamma'] * (1 - done) * (next_q - self.alpha * next_logp)
        self.loss = 0.
        for q in self.critics:
            loss, gradients = critic_loss_gradients(q, s, a, y)
            q.apply(gradients, o['learning_rate'])
            self.loss += loss
        eps = self.rng.standard_normal(a.shape).astype(np.float32)
        self.actor_loss, gradients, logp = actor_loss_gradients(self.actor, self.critics, s, self.alpha, eps)
        self.actor.apply(gradients, o['learning_rate'], max_norm=5.)
        if o['adaptive_alpha']:
            # d[-log_alpha*(log_pi + target_entropy)] / d[log_alpha].
            gradient = -float(np.mean(logp + o['target_entropy']))
            self.alpha_steps += 1
            t = self.alpha_steps
            self.alpha_m = .9 * self.alpha_m + .1 * gradient
            self.alpha_v = .999 * self.alpha_v + .001 * gradient**2
            self.log_alpha -= o['learning_rate'] * (self.alpha_m / (1 - .9**t)) / (np.sqrt(self.alpha_v / (1 - .999**t)) + 1e-8)
        for q, target in zip(self.critics, self.targets):
            for online, slow in zip(q.params, target.params):
                slow *= 1 - o['tau']; slow += o['tau'] * online
        self.updates += 1

    def advance(self, episodes=2):
        if self.status != 'running':
            return self.public()
        o = self.options
        for _ in range(min(episodes, o['episodes'] - self.episode)):
            self.episode += 1
            day = profiles(replace(self.cfg, seed=int(self.case_rng.integers(0, 900_000))))
            energy = self.cfg.e0; reward_sum = 0.
            for hour in range(24):
                s = state(hour, energy, day[hour], self.cfg)
                action = float(self.rng.uniform(-1, 1)) if self.steps < 512 else float(self.actor.sample(s[None], self.rng)[0][0, 0])
                row = transition(hour, energy, action * self.cfg.power, day[hour], self.cfg)
                energy = row['energy_kwh']; reward_sum += row['reward']
                ns = np.zeros(6, np.float32) if hour == 23 else state(hour + 1, energy, day[hour + 1], self.cfg)
                i = self.index
                self.states[i], self.next_states[i], self.actions[i], self.rewards[i], self.dones[i] = s, ns, action, row['reward'], hour == 23
                self.index = (i + 1) % self.capacity; self.size = min(self.size + 1, self.capacity); self.steps += 1
                if self.size >= 512 and self.steps % o['update_every'] == 0:
                    self.update()
            self.episode_rewards.append(reward_sum / 100)
            self.episode_times.append(perf_counter() - self.started)
            if self.episode % 25 == 0 or self.episode == o['episodes']:
                validation = self.validate(self.actor)
                if validation < self.best_cost:
                    self.best_cost = validation; self.best = self.actor.clone(); self.best_episode = self.episode
                self.history.append(dict(episode=self.episode, validation_cost=validation,
                                         exploratory_saving=reward_sum / 100, alpha=self.alpha,
                                         actor_loss=self.actor_loss, loss=self.loss, updates=self.updates,
                                         seconds=perf_counter() - self.started))
        if self.episode >= o['episodes']:
            self.finish()
        return self.public()

    def finish(self, stopped=False):
        if self.status != 'running': return
        if self.best is None:
            self.best = self.actor.clone(); self.best_cost = self.validate(self.best); self.best_episode = self.episode
        self.status = 'stopped' if stopped else 'complete'
        self.final_report = simulate('sac', self.cfg, network=self.best) if self.evaluate_test else None
        self.final_seconds = perf_counter() - self.started

    def public(self):
        changed = np.sqrt(sum(float(np.sum((p - q)**2)) for p, q in zip(self.actor.params, self.initial_actor.params)))
        return dict(algorithm='sac', status=self.status, episode=self.episode, episodes=self.options['episodes'],
                    runtime=dict(python=platform.python_version(), numpy=np.__version__, platform=platform.system()),
                    options=self.options, settings=asdict(self.cfg), history=self.history, updates=self.updates,
                    episode_rewards=self.episode_rewards, episode_times=self.episode_times,
                    transitions=self.steps, replay_size=self.size, alpha=self.alpha, actor_loss=self.actor_loss,
                    seconds=getattr(self, 'final_seconds', perf_counter() - self.started),
                    best_episode=self.best_episode, best_validation=None if self.best is None else self.best_cost,
                    initial_validation=self.initial_validation, initial_result=self.initial_result,
                    parameter_change_l2=float(changed), loss=self.loss, result=self.final_report)

    def export(self):
        if self.status == 'running': raise ValueError('Finish or stop SAC training before exporting.')
        return dict(format='iesl-browser-sac-v1', network=self.best.serialize(), training=self.public(),
                    description='Continuous tanh-Gaussian SAC actor; deterministic testing uses tanh(mean).')
