<div align="center">

# Manipulator × FuriosaAI NPU

**A vision-language model inspects items on a conveyor, and a robot arm picks, sweeps or lets them pass.<br>
We served Qwen3-VL on FuriosaAI RNGD and ran the same requests on an NVIDIA GPU, asking two questions:<br>
when is the NPU faster, and does it change what the robot gets done?**

**English** · [한국어](README.ko.md)

![NPU](https://img.shields.io/badge/NPU-FuriosaAI%20RNGD%20%C3%974-1f5fbf)
![GPU](https://img.shields.io/badge/GPU-RTX%20PRO%206000%20%C3%971-e07b26)
![Model](https://img.shields.io/badge/VLM-Qwen3--VL%202B%20%C2%B7%204B%20%C2%B7%2032B-6a4cc2)
![Sim](https://img.shields.io/badge/sim-MuJoCo%20%2B%20Franka%20Panda-444)
![Python](https://img.shields.io/badge/python-3.12-3776AB)

<img src="docs/figures/demo_npu_vs_gpu.gif" width="920" alt="Side-by-side simulation: the same conveyor and robot arm, with NPU verdicts at 0.63 s on the left and GPU verdicts at 1.04 s on the right. The NPU line handles 3 of 6 items to act on; the GPU line handles 0 of 6.">

<sub>Same belt, same items, same arm; only the verdict latency differs. This is a replay of recorded Qwen3-VL-32B answers:<br>
RNGD ×4 at 0.63 s, RTX PRO 6000 at 1.04 s, belt at 0.30 m/s with an item every 0.83 s.</sub>

</div>

## TL;DR

> **1. The GPU starts first, and the NPU finishes first.**
> - On Qwen3-VL-32B, one RTX PRO 6000 returns the first token in **0.11 s**. Four RNGD cards take **0.25 s**.
> - After that, RNGD generates each token in **18 ms**, against **47 ms** on the GPU.
> - Above about **5 output tokens**, the NPU's answer arrives first.
>
> **2. That matters only once the answer exceeds the line's latency budget.**
> - The arm and belt tolerate about **0.6 s** per verdict.
> - A 20-token 32B answer takes **0.63 s on RNGD** and **1.04 s on the GPU**. At 0.30 m/s the NPU line correctly handles **50%** of the items it must pick or sweep, and the GPU line **12%** (**+38 pp**).
> - A 7-token 4B answer stays under budget on both devices (0.15 s and 0.11 s), and the two lines tie.
>
> **3. On RNGD, prompt length works as a staircase.**
> - Prefill runs in compiled buckets.
> - Shrinking the reference image to 256 px moved our request from 632 to 440 tokens, one bucket lower, and cut input processing time by **46%**.

**Contents:** [System](#system) · [Crossover](#1-the-crossover-gpu-starts-first-npu-finishes-first) · [Latency budget](#2-the-line-tolerates-about-06-s) · [Closed loop](#3-closed-loop-the-device-matters-only-past-the-budget) · [Buckets](#4-rngd-prefill-is-a-staircase) · [Recipe](#a-five-step-recipe-for-vlms-on-rngd) · [Repository](#repository) · [Reproduce](#reproduce) · [Limitations](#limitations)

---

## System

```mermaid
flowchart LR
    cam["Inspection camera<br/>(MuJoCo render)"] -->|"item photo<br/>+ reference photo"| vlm["Qwen3-VL<br/>furiosa-llm on RNGD<br/>(or vLLM on GPU)"]
    vlm -->|"item · defect · action"| ctrl["Rule-based controller<br/>runtime/action_loop.py"]
    belt["Belt speed<br/>capture time"] --> ctrl
    ctrl -->|"pick · sweep · pass"| arm["Franka Emika Panda<br/>mink differential IK"]
```

- **The line.**
  - Ten object classes from MVTec 3D-AD travel on a belt in MuJoCo: bagel, cable gland, carrot, cookie, wooden dowel, foam, peach, potato, rope and tire.
  - Each item is either good or defective.
- **The rule.**
  - A plain-language rule maps (item, defect) to an action: pick it into the parts bin, sweep it into the reject bin, or let it pass.
  - Rule R2, for example: *pick defective cable glands and dowels, sweep every bagel and cookie, let the rest pass.*
  - The rules are defined in [`bench/e7_rules.py`](bench/e7_rules.py).
- **The VLM.**
  - The VLM sees the inspection photo and a reference photo of a good item.
  - It answers either with the action only (`act`, about 7 tokens) or with item + defect + action (`full`, about 20 tokens).
- **The controller.**
  - The controller learns nothing.
  - It predicts where the item is now from its capture position, the belt speed and the time elapsed, then plans the pick or the sweep with differential IK.
  - A verdict that arrives after the item has left the arm's workspace counts as a miss.
- **Devices.**
  - **NPU:** FuriosaAI RNGD running SDK 2026.4. The 32B model is tensor-parallel over 4 cards; 2B and 4B fit on one card.
  - **GPU:** one NVIDIA RTX PRO 6000 running vLLM.
  - Both devices received byte-identical requests.

## 1. The crossover: GPU starts first, NPU finishes first

<p align="center"><img src="docs/figures/crossover.png" width="760" alt="Response time vs answer length for Qwen3-VL-32B: GPU line starts lower (0.11 s) but rises at 47 ms/token; NPU line starts at 0.25 s and rises at 18 ms/token; they cross at about 5 tokens."></p>

Response time is roughly *time to first token + n × time per output token*. This is the same 32B model on the same 442-token request, with the cache cold. Each value is the median of 467 requests.

| answer format | output tokens | RNGD ×4 | RTX PRO 6000 ×1 | faster |
|---|:-:|:-:|:-:|:-:|
| true / false | 2 | 0.30 s | **0.19 s** | GPU 1.60× |
| verdict only | 7 | **0.39 s** | 0.42 s | NPU 1.09× |
| full answer (item, defect, reason) | 17 | **0.57 s** | 0.90 s | NPU 1.57× |

- **Prefill** (first token): GPU **0.108 s**, NPU **0.254 s**.
- **Decode** (each further token): NPU **18.1 ms**, GPU **47.1 ms**.
- The two lines meet at (0.254 − 0.108) / (0.0471 − 0.0181) ≈ **5.0 tokens**.
- At batch size 1, decoding a 32B model is limited by memory bandwidth, and four cards bring four memory systems. This is part of why the comparison is 4 cards against 1; see [Limitations](#limitations).

## 2. The line tolerates about 0.6 s

<p align="center"><img src="docs/figures/latency_budget.png" width="700" alt="Closed-loop success with ground-truth verdicts delayed by 0.16, 0.40, 0.64 and 1.0 s: the first three curves stay close, the 1.0 s curve collapses above 0.25 m/s."></p>

Before comparing devices, we measured how much latency the line itself can absorb.

- **Method.**
  - We replaced the VLM with ground-truth verdicts delivered after a fixed delay.
  - Then we ran the closed loop: 20 episodes of 8 items at each belt speed.
- **Result at 0.30 m/s.**
  - Delays of **0.16, 0.40 and 0.64 s** handle 74%, 68% and 62% of the items to act on.
  - A delay of **1.0 s** handles 16%.
- **Why the knee sits there.**
  - The limit comes from the arm (a pick takes about 5 s, a sweep about 2 s), the belt speed and the item spacing.
  - We use **0.6 s** as the line's latency budget.

## 3. Closed loop: the device matters only past the budget

<p align="center"><img src="docs/figures/closed_loop.png" width="920" alt="Two panels. Left, 32B full answer: NPU (0.63 s) stays above GPU (1.04 s) from 0.25 m/s, +38 pp at 0.30 m/s. Right, 4B action-only answer: NPU (0.15 s) and GPU (0.11 s) overlap at every speed."></p>

This time the verdicts and latencies come from the real recordings: 600 inspection photos per configuration, replayed through the same simulator.

| model · answer | latency, RNGD | latency, GPU | handled at 0.30 m/s, NPU / GPU | handled at 0.35 m/s, NPU / GPU |
|---|:-:|:-:|:-:|:-:|
| 32B · full (~20 tokens) | **0.63 s** | 1.04 s | **0.50** / 0.12 (**+38 pp**) | **0.44** / 0.00 |
| 4B · act (~7 tokens) | 0.15 s | 0.11 s | 0.54 / 0.56 (−2 pp) | 0.44 / 0.46 |

- **Accuracy is the same.** Both devices produce the same answers to within noise (32B R2 full: 0.887 vs 0.892 action accuracy). The gap in the table comes from timing alone.
- **One long belt.**
  - The demo above runs 24 items on one continuous belt.
  - The GPU's verdict queue never drains: items arrive every 0.83 s and each verdict takes 1.04 s.
  - Over three such belts the NPU handled **9 of 20** items to act on and the GPU **0 of 20**. Ground truth delivered at 0.16 s handled 15 of 20.

## 4. RNGD prefill is a staircase

<p align="center"><img src="docs/figures/staircase.png" width="760" alt="Time to first token vs prompt length: RNGD (SDK 2026.3 and 2026.4) shows flat steps with jumps at bucket boundaries; the GPU rises smoothly. Markers at 440 and 632 tokens."></p>

RNGD runs prefill in compiled buckets: the time to first token stays flat inside a bucket and jumps at its edge.

- **Where the steps are.**
  - SDK 2026.3: at 128, 256, 512 and 1024 tokens.
  - SDK 2026.4: in the ranges 136–192, 264–320 and 520–576 tokens.
- **Bucket alignment.**
  - The original request had 632 tokens: a 512 px query image plus a 512 px reference image.
  - Shrinking only the reference image to 256 px brought it to 440 tokens, below the step.
  - Input processing time fell by **46%** and accuracy did not drop.
- **Prefix caching** helped only when the uncached remainder of the prompt fell into a lower bucket.
- **The GPU** shows no staircase.

## A five-step recipe for VLMs on RNGD

These steps are drawn from our measurements:

1. **Measure the budget.** Feed the line ground-truth verdicts and increase the delay until the robot starts to miss items. This gives the target latency: about 0.6 s here.
2. **Align to a bucket.** Measure the SDK's prefill staircase and shrink the request to just below a step. Input time fell by 46% with no loss in accuracy.
3. **Shorten the output.** Ask only for what the controller needs. Together with step 2, response time roughly halves.
4. **Split the query.**
   - Ask the VLM only for item and defect, and let rule code choose the action.
   - Rule R1 action accuracy rises from **0.75 to 0.84** on 4B. Both stages take 0.24 s, which is faster than the single-stage full answer (0.34 s).
   - On 32B, accuracy rises from 0.75 to 0.86.
5. **Replicate small models for many cameras.**
   - The 4B model fits one card, so run one copy per card.
   - Four replicas serve **41.5 req/s** with p95 under 0.6 s, enough for about 35 inspection cameras at 0.30 m/s.

**Where the NPU wins:** past the budget, with long answers that need a large model, RNGD's faster decode is worth +25 to +44 pp of items handled at 0.30–0.35 m/s. **Where it does not:** under the budget (true/false answers, or a small model), the two devices are equivalent, and the GPU's faster prefill wins on very short answers.

## Repository

```
agent/       prompts (agent/prompt.py) and the OpenAI-compatible VLM client
sim/         MuJoCo scene, conveyor, Franka Panda (mink IK), MVTec 3D-AD objects, mixed 10-class line
runtime/     closed loops: inspection pipeline, action loop, replay of recorded verdicts
env/         conveyor environment wrapper
bench/       experiments
  e6_buckets.py      prefill staircase sweep (text / image prompts)
  e6_record.py       per-item recordings for the crossover (true/false, verdict, full answer)
  e6_throughput.py   concurrency sweep, data-parallel replicas
  e7_record.py       mixed-line recordings (R1 / R2, act / full), e7_twostage.py split query
  e7_loop.py         closed loop with oracle or recorded verdicts, e7_grid.sh runs the grid
  npu_monitor.py     RNGD power / utilisation sampler
serve/       furiosa-llm serve launcher for each model build
gpu/         the same benchmarks on a GPU with vLLM (bundle + runner)
analysis/    tables and figures; readme_figures.py draws every plot in this README
results/     raw records (JSONL) and summaries from RNGD and GPU sessions
tools/       checkpoint helper for SDK 2026.3, cold-request filter
```

The `results/` folder holds every record behind the figures: per-request latency, tokens and answers (`e6_*`, `e7_*`), RNGD power traces (`*_npu.jsonl`), GPU power (`*_gpu_power.csv`), and summary tables (`results/*_summary.txt`).

## Reproduce

**Figures and tables from the included records (CPU only, no dataset needed):**

```bash
pip install numpy matplotlib
python -m analysis.readme_figures            # -> docs/figures/{crossover,staircase,latency_budget,closed_loop}.png
python -m analysis.e7_summary                # E7 recordings and closed-loop tables
python -m analysis.e6_session4 --gpu results/gpu_g4_night
```

**Closed loop on CPU (replaying the recorded verdicts):**

1. Set up the environment and the inputs:

   ```bash
   pip install -r requirements.txt               # furiosa-llm only on an RNGD host; skip it elsewhere
   git clone https://github.com/google-deepmind/mujoco_menagerie third_party/mujoco_menagerie   # or MENAGERIE_DIR=...
   export MVTEC3D_ROOT=/path/to/mvtec_3d_anomaly_detection    # MVTec 3D-AD, obtained under its own license
   export MUJOCO_GL=egl                          # headless; or osmesa (OSMESA_LIB_DIR=... for a private sysroot)
   ```

2. Replay the recorded verdicts through the simulator:

   ```bash
   python -m bench.e7_loop --tag 32b4 --policy replay --record "results/e7/e7_record_32b4_clean_*.jsonl" \
       --config R2_full --speeds 0.25 0.3 0.35 --episodes 20
   ```

**On an RNGD host:**

```bash
serve/serve.sh 32b4 8000                       # Qwen3-VL-32B, SDK 2026.4 build, 4 cards
python -m bench.e6_buckets --tag 32b4 --sweeps text image
python -m bench.e7_record --render-only        # render the inspection crops once
python -m bench.e7_record --tag 32b4 --configs R1_act R1_full R2_act R2_full
serve/stop.sh
```

**On a GPU:** `gpu/make_bundle.sh` packs the same requests, and `gpu/run_gpu.sh` serves them with vLLM and records GPU power with nvidia-smi.

## Limitations

- **4 NPU cards against 1 GPU card.**
  - The 32B build for RNGD needs four cards, and one RTX PRO 6000 holds the model.
  - Under load, the four RNGD cards drew about 370–480 W in total in our logs; the GPU drew about 434 W (median while busy).
  - The two were measured in different sessions, so we make no energy-per-request claim.
  - Cost per card is not compared.
- **Simulation only.** The camera, belt and arm are simulated, and the items are MVTec 3D-AD scans rendered in MuJoCo. Nothing ran on a real robot.
- **Single-stream latency.** The crossover and the closed loop use one request at a time. Throughput was measured only for the data-parallel small models.
- **Generic serving settings.** The NPU used furiosa-llm hub builds with the SDK's compiled buckets, and the GPU used vLLM defaults with prefix caching off. Neither side was tuned further.

## Acknowledgments

- This project was done by Team 6 (김범수, 박종선) for the course *인공지능반도체연구 (Edge-NPU-based AI Inference and Applications)*, fall 2026.
- Thanks to the course staff for access to the FuriosaAI RNGD server and the GPU machine.
- Thanks to FuriosaAI for furiosa-llm and the Qwen3-VL builds on Hugging Face.
- Objects come from **MVTec 3D-AD**: P. Bergmann, X. Jin, D. Sattlegger, C. Steger, *The MVTec 3D-AD Dataset for Unsupervised 3D Anomaly Detection and Localization*, VISAPP 2022. The dataset is licensed CC BY-NC-SA 4.0. No dataset files are included here.
- The robot model is the Franka Emika Panda from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). It is fetched separately.

## License

- **Code and measurement records:** [MIT](LICENSE).
- **Demo GIF:** `docs/figures/demo_npu_vs_gpu.gif` shows renders and photo crops of MVTec 3D-AD objects. It is shared under **CC BY-NC-SA 4.0**, following the dataset's license.
