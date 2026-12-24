# YDLee-Robot_Trade_Game

**Robot Trade Game: MAPPO for variable-size teams of mobile manipulators**

Code, simulator and data for the paper
**"Evaluating MAPPO for Variable-Size Teams of Mobile Manipulators in a Competitive Trading Game"**
(G. W. Kang and Y. D. Lee, submitted to *IEEE Access*).

Repository: https://github.com/omydragon/YDLee-Robot_Trade_Game

## Contents

| Path | Description |
|---|---|
| `simulator/robot_trade_3d_en.html` | Browser 3D simulator (game rules v7.16.5). Open it in a web browser; each team can be driven by the rule-based strategy, MAPPO, IPPO or the CLONALG (immune-algorithm) policy, with live voice commentary. |
| `index.html` | Same simulator, served by GitHub Pages. |
| `robot_trade_3d_en_voicefix.zip` | The same simulator file as a zip archive. |
| `experiments/` | Headless experiment code: `extract_sim.py` builds a Node.js module from the simulator; `worker.js` and `evalpol.js` run games; `train.py` (behaviour cloning, MAPPO, IPPO), `clonalg.py`, `nets.py` (NumPy networks with manual back-propagation), `gradcheck.py`, `analysis.py` (statistics), `tables.py` and `figs_new.py`. |
| `results/weights/` | Trained policies (JSON, loadable by the simulator): BC, MAPPO and IPPO seeds 0–4, CLONALG seeds 1–3. |
| `results/training_logs/` | Per-iteration training logs and CLONALG generation logs. |
| `results/eval_games/` | Per-game results of all evaluations (one JSON line per game). |
| `results/reproduction/` | Re-evaluation of the pilot-study policies embedded in the simulator, and re-runs of the pilot factorial and offering-reward cells. |
| `results/gradcheck.json` | Finite-difference check of the manually derived gradients. |
| `results/results.json` | All statistics reported in the paper. |
| `results/wdl.json` | Win/draw/loss counts and two-level bootstrap 95% intervals (training runs, then evaluation games), produced by `experiments/wdl.py` from the stored per-game results. |
| `results/figures/` | Figures 3–5 of the paper, generated from the data above. |

## Reproducing the experiments

Requirements: Node.js ≥ 18, Python ≥ 3.10, NumPy, SciPy, Matplotlib.

```bash
cd experiments
python3 extract_sim.py ../simulator/robot_trade_3d_en.html   # writes sim.js
python3 train.py bc 0 runs                                     # behaviour cloning, seed 0
python3 train.py ppo mappo 0 runs/bc_seed0.json runs           # MAPPO, seed 0 (use "ippo" for IPPO)
python3 clonalg.py 1 runs                                      # CLONALG, seed 1
node evalpol.js rule 0 repro/rule_g0.jsonl - 4 20                               # rule-vs-rule reference
node evalpol.js mappo_s0 0 ev/mappo_s0.jsonl runs/mappo_seed0_it150.json 4 20   # 120 evaluation games
python3 analysis.py all                                        # statistics -> results.json
cd .. && python3 experiments/wdl.py                            # W/D/L and bootstrap intervals -> results/wdl.json
```

Evaluation uses the 120 fixed game seeds `70000 + 100N + k` (N = 1…6, k = 0…19), sides alternated, offering reward 4.
One training run takes about 50 min on two CPU cores.

## Notes

- The simulator's default offering reward is 3.25; all experiments set it to 4.
- All results are from simulation; no real-robot experiments are included.

To recompute the statistics from the released data, copy `results/eval_games/*.jsonl` to `experiments/ev/` and
`results/reproduction/*.jsonl` to `experiments/repro/`, then run `python3 analysis.py all` in `experiments/`.
