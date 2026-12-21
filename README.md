# Intelligent Energy System Lab (IESL)

Website: https://jxyaalto.github.io/iesl/

An English teaching platform by **Xueyong Jia**. Mathematical optimization,
DQN and continuous SAC run inside the visitor's browser using PyScript,
Pyodide and NumPy. No computation server or cloud GPU is required.
The original course code and earlier local teaching platform remain unchanged.

## Five modules

- **Overview:** the energy-management question, learning goals and learning path.
- **System & Environment:** structure, units, daily inputs, battery dynamics,
  operating cost, reward and the six state observations.
- **Methods:** hourly optimization, full-day optimization, MPC, DQN and SAC.
- **Interactive Lab:** the sole practical workspace for shared scenarios,
  method settings, training, explicit testing and selected-run comparisons.
- **Resources:** guided tasks, concept explanations, code reading and sources.

There is no manual-control module. Old dispatch, training and comparison URL
fragments lead to the unified lab. Top-bar algorithm shortcuts are removed.

## Work through an experiment

1. Open Interactive Lab. Set the shared scenario and select **Apply scenario**.
2. Select one of the five methods. Its relevant settings appear in the same form.
3. For an optimizer, choose the evaluation count and **Run optimization**.
4. For DQN/SAC, choose **Single experiment** or **Parameter study**, then train.
   A parameter study starts independent models in sequence. Example: gamma
   values `0, 0.7, 1`, with other settings and the validation set fixed.
5. Training produces a best-validation policy, not a test result. Choose a
   saved model and **Test model**, or check multiple records and choose
   **Test selected models**. All selected models use the applied plant and
   the same test-seed sequence.
6. Select experiment records and choose **Compare selected**. Switch between
   Training Process, Dispatch, Cost & Performance and Computation Time.
7. Export comparison JSON, a dispatch CSV or each trained model.

Training Process compares validation daily costs or actual exploratory savings.
The horizontal axis switches between episode and measured training time;
an optional moving mean smooths the selected samples. Optimization methods do
not have training curves. Validation is measured every 25 episodes on eight
fixed scenarios. Exploratory savings are recorded for every training episode.

Dispatch plots and the energy-flow illustration progress through the 24-hour
test day. Requested power, SOC, grid import and cumulative cost can be compared.
Multi-scenario costs are averaged across the selected seed sequence; dispatch
shows its first day. Online timing measures a complete 24-hour rollout, including
planning when applicable. It is separate from training time, which includes validation.

Each completed training run retains its own immutable policy snapshot, even
when another run of the same algorithm starts. Comparisons therefore use the
correct gamma/seed model. Incompatible plant settings or test-seed sets trigger
a warning and suppress overlaid dispatch/cost plots until tests match.

## Training, validation and test separation

| Purpose | Seeds |
|---|---|
| Training, drawn anew each episode | 0–899999 |
| Fixed validation and checkpoint selection | 1000000–1000007 |
| Default independent test | 2000000 |
| Multiple test scenarios | the applied test seed, then successive seeds |

The unified UI passes `defer_test=True`. Neither initial nor final test rollouts
are executed by its training stage. Testing is an explicit subsequent command.
Repeated tuning on any test set makes it development data; reserve a new seed
range for the final evaluation. All perturbations still surround one measured
daily shape and do not establish seasonal generalization.

## Algorithms and physical model

Each step is one hour. Requested battery power is positive for charging and
negative for discharging. Physical power/energy limits determine actual power;
price and net demand never gate actions. SOC resets to the chosen initial value
each episode. Default capacity is 20 kWh, AC power 4 kW, efficiency 0.95 each
way and SOC bounds 10–90%. There is no terminal inventory credit or final SOC target.

The daily objective sums grid import expense and linear battery-throughput wear.
Reward equals 100 times the savings relative to no battery in the same hour.
Surplus renewables are curtailed and export earns no revenue. Voltage/frequency
dynamics, line losses, temperature and detailed battery aging are omitted.

- Hourly: immediate five-action optimization (MPC with H=1).
- Full day: exact reachable-state DP over five powers, with perfect foresight.
  No coarse SOC grid; floating-point cache keys are rounded to nine decimal places.
- MPC: exact five-action planning with current measured input and nominal future
  profiles, replanned every hour; selectable horizon 1/3/6/8 hours.
- DQN: six inputs, two ReLU layers, five Q outputs, replay, target network,
  epsilon-greedy exploration, Huber loss and Adam. Defaults: 1500 episodes,
  gamma 1, LR 0.0005, width/batch 64, one update per four transitions.
- Continuous SAC: tanh-Gaussian reparameterized actor, independent twin critics,
  Polyak targets, replay, Adam and optional automatic entropy tuning. Defaults:
  3000 episodes, gamma 1, LR 0.0003, width/batch 64, one update per four transitions,
  alpha 0.2, tau 0.005, normalized target entropy -1. Uniform warm-up: 512 transitions.
  Test power is Pmax*tanh(mean), with no discrete rounding. Tanh log-density
  correction and entropy are computed in normalized action units.

All neural runs start from fresh weights. No prerecorded learning curves,
pretrained model or optimal plan is used by training. Continuous actions allow
finer decisions but do not guarantee better finite-training performance.
The five-action full-day DP is not a continuous-action lower bound for SAC.

## Save, restore and host

Experiment histories and tested summaries are stored in this browser using
`iesl-unified-experiments-v1` (latest 40 records). Model weights stay in worker
memory until explicitly downloaded. Refreshing stops training and clears the
worker's model registry. Old summaries can still be compared; import a downloaded
model before testing it again. Files save inference policies and evidence, not
Adam/replay state for resuming a run. Browser DQN and SAC model formats are supported.

GitHub Pages serves this static application independently of the instructor's PC.
First-time visits need internet access for the pinned Python runtime downloads.
For a local copy, open a terminal in this repository and run:

```powershell
python -m http.server 8768
```

Open http://127.0.0.1:8768/. This server serves static files only. Direct file://
opening is unsupported. An ordinary HTTPS static host can serve the same app.
PyScript uses standard asynchronous JSON Worker messages; synchronous proxy
RPC, SharedArrayBuffer and custom COOP/COEP headers are not required.

Pinned PyScript: https://pyscript.net/releases/2026.7.3/core.js
Pinned Pyodide: https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs

## Code and verification

| File | Purpose |
|---|---|
| app.js, modules.js, experiments.mjs | Unified controller, teaching content, comparisons |
| charts.js | Progressive SVG charts and animated bidirectional flows |
| plant.py | Hourly battery physics and mathematical planning |
| dqn_numpy.py, sac_numpy.py | Actual NumPy neural training and gradients |
| browser_api.py | Independent model snapshots, scenario/solver/training/test commands |
| worker.py, runtime.mjs, pyscript.json | Background interpreter and reliable JSON transport |
| assets, vendor/katex | Profiles, attribution, illustration and local equation rendering |
| verification | Local exported test evidence; excluded from the hosted application |

The earlier browser edition was checked with Python physics, neural-gradient, model round-trip, training/test separation and JavaScript transport tests. This publishing copy preserves the executable application files.

## Data and method sources

Finnish local hours on 21 May 2024. The nominal daily shapes were scaled to
8/8/2 kW peaks for load/wind/PV. Hourly values average the quarter-hour powers.
Price: Elering/Nord Pool FI; other profiles: Fingrid datasets 124/75/247, CC BY 4.0.
The solar dataset originally supplied a forecast profile, used here as a given input.

- DQN: https://www.nature.com/articles/nature14236
- SAC: https://arxiv.org/abs/1812.05905
- SAC guide: https://spinningup.openai.com/en/latest/algorithms/sac.html
- Requested continuous reference: https://github.com/XinJingHao/DRL-Pytorch/tree/main/5.2%20SAC-Continuous
- Data: https://dashboard.elering.ee/en/nps/price and https://data.fingrid.fi/en/

The browser SAC code adapts the method to NumPy and this teaching case; it is
not the unmodified PyTorch repository. KaTeX includes its MIT license under vendor.

## Publish with GitHub Pages

In repository Settings > Pages, select Deploy from a branch, branch main, folder / (root), then Save. The .nojekyll file keeps the application assets unchanged. All app URLs are relative, including the Python worker and its data files, so the /iesl/ project path is supported.

Python is executed in the visitor's browser, not on GitHub's servers. The first visit downloads the pinned PyScript/Pyodide runtime. Keep this tab open during training and export model weights before reloading.
