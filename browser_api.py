"""Validated JSON commands for both neural policies and the teaching modules."""
import json, platform, time
from dataclasses import asdict, replace
from plant import Settings, profiles, simulate, manual_dispatch, transition, state
from dqn_numpy import Trainer, Network, parse_options as dqn_options
from sac_numpy import SACTrainer, Actor, parse_options as sac_options
import numpy as np

trainer = None
active_algorithm = 'dqn'
policies = {}
saved_models = {}
model_registry = {}
session_id = str(time.time_ns())
model_counter = 0


def register_model(algorithm, network, exported):
    global model_counter
    model_counter += 1
    model_id = f'{session_id}-{model_counter}'
    model_registry[model_id] = dict(algorithm=algorithm, network=network, exported=exported)
    return model_id


def training_report():
    report = trainer.public()
    report['algorithm'] = active_algorithm
    report['model_id'] = getattr(trainer, 'model_id', None)
    return report


def keep_completed_policy():
    if trainer is not None and trainer.status != 'running':
        policies[active_algorithm] = trainer.best
        saved_models[active_algorithm] = trainer.export()
        if not hasattr(trainer, 'model_id'):
            trainer.model_id = register_model(active_algorithm, trainer.best, trainer.export())


def learned_results(cfg):
    return [simulate(method, cfg, network=policies[method]) for method in ['dqn', 'sac'] if method in policies]


def call(payload):
    global trainer, active_algorithm
    try:
        data = json.loads(payload)
        if not isinstance(data, dict): raise ValueError('Request must be an object.')
        cmd = data.get('command')
        if cmd == 'init':
            result = dict(settings=asdict(Settings()), profiles=profiles(Settings()).tolist(),
                          engine=f'CPython {platform.python_version()} · NumPy {np.__version__}',
                          browser=platform.system() == 'Emscripten', session_id=session_id)
        elif cmd == 'scenario':
            cfg = Settings.parse(data.get('settings'))
            result = dict(settings=asdict(cfg), profiles=profiles(cfg).tolist())
        elif cmd == 'validate_training':
            algorithm = data.get('algorithm')
            if algorithm not in ['dqn','sac']: raise ValueError('Choose DQN or SAC.')
            values = data.get('options')
            if not isinstance(values,list) or not 1<=len(values)<=8: raise ValueError('Choose 1 to 8 training configurations.')
            result = [(dqn_options if algorithm=='dqn' else sac_options)(o) for o in values]
        elif cmd in ['run_optimization', 'test_model']:
            cfg = Settings.parse(data.get('settings'))
            count = data.get('count', 1)
            if type(count) is not int or not 1 <= count <= 20: raise ValueError('Choose 1 to 20 test days.')
            if not 2_000_000 <= cfg.seed <= 2**32-count:
                raise ValueError('Independent test seeds must start at 2000000 or above.')
            method = data.get('method')
            network = None; model_id = None
            if cmd == 'test_model':
                model_id = data.get('model_id')
                if model_id not in model_registry: raise ValueError('Train or import this model before testing.')
                entry = model_registry[model_id]; method = entry['algorithm']; network = entry['network']
            elif method not in ['hourly', 'full', 'mpc']:
                raise ValueError('Choose hourly, full-day optimization or MPC.')
            horizon = 1 if method == 'hourly' else data.get('horizon', 6)
            actual_method = 'mpc' if method == 'hourly' else method
            schedules = [simulate(actual_method, replace(cfg, seed=cfg.seed+k), network=network, horizon=horizon) for k in range(count)]
            first = schedules[0]
            if method == 'hourly': first['label'] = 'Hourly optimization'
            result = dict(result=first, settings=asdict(cfg), model_id=model_id, count=count,
                          seeds=list(range(cfg.seed,cfg.seed+count)),
                          costs=[r['cost'] for r in schedules],
                          mean_cost=float(np.mean([r['cost'] for r in schedules])),
                          std_cost=float(np.std([r['cost'] for r in schedules])),
                          mean_idle=float(np.mean([r['idle'] for r in schedules])),
                          mean_online_ms=float(np.mean([r['runtime_ms'] for r in schedules])))
        elif cmd == 'compare':
            cfg = Settings.parse(data.get('settings')); horizon = data.get('horizon', 6)
            results = [simulate('idle', cfg), simulate('mpc', cfg, horizon=horizon)] + learned_results(cfg)
            transferred = []
            for method, model in saved_models.items():
                original = Settings.parse(model.get('training', {}).get('settings'))
                if any(getattr(original, k) != getattr(cfg, k) for k in asdict(cfg) if k != 'seed'):
                    transferred.append(method)
            result = dict(settings=asdict(cfg), profiles=profiles(cfg).tolist(), results=results,
                          policy_transfer=bool(transferred), transferred_methods=transferred,
                          available_models=list(policies))
        elif cmd == 'train_start':
            if trainer is not None and trainer.status == 'running': raise ValueError('A training run is already active.')
            algorithm = data.get('algorithm', 'dqn')
            if algorithm not in ['dqn', 'sac']: raise ValueError('Choose DQN or continuous SAC.')
            cfg = Settings.parse(data.get('settings'))
            # Construct successfully before replacing a previous active trainer.
            defer_test = data.get('defer_test', False)
            if type(defer_test) is not bool: raise ValueError('defer_test must be true or false.')
            new_trainer = (Trainer if algorithm == 'dqn' else SACTrainer)(cfg, data.get('options'), evaluate_test=not defer_test)
            trainer, active_algorithm = new_trainer, algorithm
            result = training_report()
        elif cmd == 'train_chunk':
            if trainer is None: raise ValueError('Start training first.')
            count = data.get('episodes', 5)
            if type(count) is not int or not 1 <= count <= 10: raise ValueError('Invalid chunk size.')
            trainer.advance(count); keep_completed_policy(); result = training_report()
        elif cmd == 'train_stop':
            if trainer is None: raise ValueError('No training run is active.')
            trainer.finish(stopped=True); keep_completed_policy(); result = training_report()
        elif cmd == 'manual':
            cfg = Settings.parse(data.get('settings'))
            result = manual_dispatch(cfg, data.get('actions', []), network=policies.get('dqn'))
            result['sac_request_kw'] = None
            if not result['complete'] and 'sac' in policies:
                result['sac_request_kw'] = cfg.power * policies['sac'].deterministic(result['state'])
        elif cmd == 'inspect':
            cfg = Settings.parse(data.get('settings')); hour = data.get('hour', 0)
            soc = data.get('soc', cfg.initial_soc); request = data.get('power', cfg.power)
            if type(hour) is not int or not 0 <= hour <= 23: raise ValueError('Hour must be 0..23.')
            if isinstance(soc, bool) or not isinstance(soc, (float, int)) or not np.isfinite(soc) or not .1 <= soc <= .9:
                raise ValueError('SOC must be between 0.1 and 0.9.')
            if isinstance(request, bool) or not isinstance(request, (float, int)) or not np.isfinite(request) or abs(request) > 100:
                raise ValueError('Requested power must be finite and between -100 and 100 kW.')
            day = profiles(cfg)
            result = transition(hour, soc * cfg.capacity, request, day[hour], cfg)
            result['state'] = state(hour, soc * cfg.capacity, day[hour], cfg).tolist()
        elif cmd == 'benchmarks':
            cfg = Settings.parse(data.get('settings')); results = [simulate('idle', cfg)]
            for h in [1, 3, 6, 8]:
                r = simulate('mpc', cfg, horizon=h); r['id'] = f'mpc{h}'
                if h == 1: r['label'] = 'Hourly optimization'
                results.append(r)
            results += [simulate('full', cfg)] + learned_results(cfg)
            for r in results: r.setdefault('id', r['method'])
            result = dict(settings=asdict(cfg), results=results, profiles=profiles(cfg).tolist(),
                          available_models=list(policies))
        elif cmd == 'export':
            if data.get('model_id') is not None:
                if data['model_id'] not in model_registry: raise ValueError('This model is not loaded in this session.')
                return json.dumps(dict(ok=True,result=model_registry[data['model_id']]['exported']),allow_nan=False)
            algorithm = data.get('algorithm', active_algorithm)
            if algorithm not in saved_models: raise ValueError('Train or import this algorithm before saving its model.')
            result = saved_models[algorithm]
        elif cmd == 'import':
            if trainer is not None and trainer.status == 'running': raise ValueError('Stop training before importing.')
            saved = data.get('model', {})
            formats = {'esl-browser-dqn-v1': ('dqn', Network), 'iesl-browser-sac-v1': ('sac', Actor)}
            if saved.get('format') not in formats: raise ValueError('Choose an IESL browser DQN or continuous SAC JSON model.')
            algorithm, model_class = formats[saved['format']]
            network = model_class.deserialize(saved['network'])
            cfg = Settings.parse(saved.get('training', {}).get('settings'))
            policies[algorithm] = network; saved_models[algorithm] = saved; active_algorithm = algorithm
            trainer = None
            model_id = register_model(algorithm, network, saved)
            result = dict(algorithm=algorithm, settings=asdict(cfg), available_models=list(policies), model_id=model_id,
                          message='Imported policy is ready for new scenario evaluation.')
        elif cmd == 'test_batch':
            cfg = Settings.parse(data.get('settings')); count = data.get('count', 5)
            if type(count) is not int or not 1 <= count <= 20: raise ValueError('Test count must be 1..20.')
            if not policies: raise ValueError('Finish training or import a model before testing.')
            costs = []
            for seed in range(3_000_000, 3_000_000 + count):
                case = replace(cfg, seed=seed)
                rows = [simulate('idle', case), simulate('mpc', case, horizon=data.get('horizon', 6))] + learned_results(case)
                costs.append({r['method']: r['cost'] for r in rows})
            result = dict(count=count, seeds=[3_000_000, 3_000_000 + count - 1], costs=costs,
                          means={k: float(np.mean([r[k] for r in costs])) for k in costs[0]})
        else:
            raise ValueError('Unknown browser command.')
        return json.dumps(dict(ok=True, result=result), allow_nan=False)
    except Exception as exc:
        return json.dumps(dict(ok=False, error=str(exc)))
