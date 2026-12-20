<div align="center">

# Manipulator × FuriosaAI NPU

**컨베이어 위 물건을 비전-언어 모델(VLM)이 판정하고, 로봇 팔이 집기·밀기·통과를 수행하는 시스템.<br>
Qwen3-VL을 FuriosaAI RNGD에 올리고, 같은 요청을 NVIDIA GPU에서도 실행해 두 질문을 검증함:<br>
NPU는 언제 더 빠른가, 그리고 그 차이가 로봇의 작업 결과를 바꾸는가.**

[English](README.md) · **한국어**

<img src="docs/figures/demo_npu_vs_gpu.gif" width="920" alt="같은 벨트와 로봇 팔에서 왼쪽은 NPU 판정 0.63초, 오른쪽은 GPU 판정 1.04초. NPU는 처리할 물건 6개 중 3개를 처리하고 GPU는 0개를 처리함.">

<sub>같은 벨트, 같은 물건 순서, 같은 로봇이며, 다른 것은 판정 시간뿐임. Qwen3-VL-32B 판정 기록의 재생이며,<br>
조건은 RNGD ×4 0.63초, RTX PRO 6000 1.04초, 벨트 0.30 m/s(0.83초마다 물건 1개 도착).</sub>

</div>

## 요약

> **1. 첫 토큰은 GPU가 빠르고, 답의 완성은 NPU가 빠름**
> - Qwen3-VL-32B 기준 첫 토큰까지 GPU(RTX PRO 6000 1장)는 **0.11초**, RNGD 4장은 **0.25초**가 걸림.
> - 이후 토큰 하나당 생성 시간은 RNGD **18 ms**, GPU **47 ms**임.
> - 따라서 출력이 **약 5토큰**을 넘으면 NPU의 답이 먼저 도착함.
>
> **2. 그 차이는 라인의 지연 한계를 넘는 경우에만 결과를 바꿈**
> - 로봇 팔과 벨트가 허용하는 판정 지연은 약 **0.6초**임.
> - 32B의 20토큰 답은 **RNGD 0.63초, GPU 1.04초**가 걸림. 벨트 0.30 m/s에서 처리 대상 물건을 바르게 처리한 비율은 NPU **50%**, GPU **12%**임(**+38%p**).
> - 4B의 7토큰 답은 두 장치 모두 한계 안에 들어오며(0.15초, 0.11초), 결과가 같음.
>
> **3. RNGD의 입력 처리 시간은 프롬프트 길이에 따라 계단형으로 변함**
> - prefill이 컴파일된 버킷 단위로 실행됨.
> - 기준 사진을 256 px로 줄이자 요청이 632토큰에서 440토큰으로 한 버킷 내려갔고, 입력 처리 시간이 **46%** 감소함.

## 시스템 구성

```mermaid
flowchart LR
    cam["검사 카메라<br/>(MuJoCo 렌더)"] -->|"물건 사진<br/>+ 기준 사진"| vlm["Qwen3-VL<br/>RNGD의 furiosa-llm<br/>(GPU는 vLLM)"]
    vlm -->|"품목 · 불량 · 행동"| ctrl["규칙 기반 제어기<br/>runtime/action_loop.py"]
    belt["벨트 속도<br/>촬영 시각"] --> ctrl
    ctrl -->|"집기 · 밀기 · 통과"| arm["Franka Emika Panda<br/>mink 미분 IK"]
```

- **라인**
  - MVTec 3D-AD의 10개 품목이 MuJoCo 벨트 위를 이동함: 베이글, 케이블 글랜드, 당근, 쿠키, 나무 다월, 폼, 복숭아, 감자, 로프, 타이어.
  - 각 물건은 정상 또는 불량임.
- **규칙**
  - 자연어 규칙이 (품목, 불량 여부)를 행동으로 대응시킴: 부품 상자로 집기, 불량품 상자로 밀기, 통과.
  - 예: R2는 *불량 케이블 글랜드·다월은 집고, 베이글·쿠키는 모두 밀고, 나머지는 통과*임.
  - 규칙 정의: [`bench/e7_rules.py`](bench/e7_rules.py).
- **VLM**
  - 검사 사진과 정상품 기준 사진을 함께 받음.
  - 행동만 답하는 형식(`act`, 약 7토큰)과 품목·불량·행동을 모두 답하는 형식(`full`, 약 20토큰)을 사용함.
- **제어기**
  - 학습 없이 규칙으로 동작함.
  - 촬영 위치, 벨트 속도, 경과 시간으로 물건의 현재 위치를 예측하고, 미분 IK로 집기 또는 밀기 동작을 계획함.
  - 물건이 작업 영역을 벗어난 뒤 도착한 판정은 놓침으로 처리함.
- **장치**
  - **NPU:** FuriosaAI RNGD, SDK 2026.4. 32B는 4장 텐서 병렬이며, 2B와 4B는 1장에 탑재됨.
  - **GPU:** NVIDIA RTX PRO 6000 1장, vLLM.
  - 두 장치에 바이트 단위로 같은 요청을 보냄.

## 1. 교차점: 첫 토큰은 GPU, 답의 완성은 NPU

<p align="center"><img src="docs/figures/crossover.png" width="760" alt="Qwen3-VL-32B의 출력 길이별 응답 시간. GPU는 0.11초에서 시작해 토큰당 47 ms, NPU는 0.25초에서 시작해 토큰당 18 ms로 증가하며 약 5토큰에서 교차함."></p>

응답 시간은 대략 *첫 토큰 시간 + 출력 토큰 수 × 토큰당 시간*으로 정해짐. 같은 32B 모델과 같은 442토큰 요청을 캐시 없는 상태(cold)로 보냈으며, 값은 요청 467건의 중앙값임.

| 답 형식 | 출력 토큰 | RNGD ×4 | RTX PRO 6000 ×1 | 더 빠른 쪽 |
|---|:-:|:-:|:-:|:-:|
| 참 / 거짓 | 2 | 0.30초 | **0.19초** | GPU 1.60배 |
| 판정만 | 7 | **0.39초** | 0.42초 | NPU 1.09배 |
| 전체 답(품목, 불량, 근거) | 17 | **0.57초** | 0.90초 | NPU 1.57배 |

- **입력 처리(prefill, 첫 토큰까지):** GPU **0.108초**, NPU **0.254초**.
- **토큰 생성(decode, 이후 토큰마다):** NPU **18.1 ms**, GPU **47.1 ms**.
- **교차점:** (0.254 − 0.108) / (0.0471 − 0.0181) ≈ **5.0토큰**.
- 배치 크기 1에서 32B의 토큰 생성은 메모리 대역폭에 묶이며, 카드 4장은 메모리 시스템도 4개임. 이 비교가 4장 대 1장인 이유이기도 하며, [한계](#한계)에서 다룸.

## 2. 라인의 지연 한계는 약 0.6초

<p align="center"><img src="docs/figures/latency_budget.png" width="700" alt="정답 판정을 0.16, 0.40, 0.64, 1.0초 지연시킨 폐루프 결과. 앞의 세 곡선은 가깝고, 1.0초 곡선은 0.25 m/s 이상에서 급락함."></p>

장치를 비교하기 전에, 라인 자체가 허용하는 지연을 먼저 측정함.

- **방법**
  - VLM 대신 정답 판정을 고정된 지연 후에 전달함.
  - 벨트 속도별로 8개 물건 에피소드 20회의 폐루프를 실행함.
- **0.30 m/s 결과**
  - 지연 **0.16, 0.40, 0.64초**에서 처리 대상 물건 처리율은 각각 74%, 68%, 62%임.
  - 지연 **1.0초**에서는 16%로 떨어짐.
- **한계의 원인**
  - 로봇 팔의 동작 시간(집기 약 5초, 밀기 약 2초), 벨트 속도, 물건 간격에서 정해짐.
  - 이후 비교에서는 **0.6초**를 라인의 지연 한계로 둠.

## 3. 폐루프 비교: 장치 차이는 한계를 넘을 때만 나타남

<p align="center"><img src="docs/figures/closed_loop.png" width="920" alt="왼쪽 32B 전체 답에서는 NPU(0.63초)가 0.25 m/s부터 GPU(1.04초)보다 높고 0.30 m/s에서 +38%p. 오른쪽 4B 행동 답에서는 NPU(0.15초)와 GPU(0.11초)가 모든 속도에서 겹침."></p>

이번에는 실제 기록의 판정과 지연을 사용함. 구성마다 검사 사진 600장의 기록을 같은 시뮬레이터에 재생함.

| 모델 · 답 형식 | RNGD 지연 | GPU 지연 | 0.30 m/s 처리율 (NPU / GPU) | 0.35 m/s 처리율 (NPU / GPU) |
|---|:-:|:-:|:-:|:-:|
| 32B · full (약 20토큰) | **0.63초** | 1.04초 | **0.50** / 0.12 (**+38%p**) | **0.44** / 0.00 |
| 4B · act (약 7토큰) | 0.15초 | 0.11초 | 0.54 / 0.56 (−2%p) | 0.44 / 0.46 |

- **정확도는 같음.** 두 장치의 답은 오차 범위에서 같음(32B R2 full 행동 정확도 0.887 대 0.892). 표의 차이는 시간에서만 생김.
- **긴 벨트 시연**
  - 위 시연은 24개 물건이 이어지는 벨트 하나임.
  - 물건은 0.83초마다 오는데 GPU 판정은 1.04초가 걸려, GPU의 판정 대기열이 해소되지 않음.
  - 이런 벨트 3개에서 처리 대상 20개 중 NPU는 **9개**, GPU는 **0개**를 처리함. 정답을 0.16초에 준 경우는 15개임.

## 4. RNGD의 입력 처리 시간은 계단형

<p align="center"><img src="docs/figures/staircase.png" width="760" alt="프롬프트 길이별 첫 토큰 시간. RNGD(SDK 2026.3, 2026.4)는 버킷 경계에서 뛰는 계단 형태이고 GPU는 매끄럽게 증가함. 440과 632토큰 표시."></p>

RNGD는 prefill을 컴파일된 버킷 단위로 실행함. 첫 토큰 시간이 버킷 안에서는 평평하고, 버킷 경계에서 뜀.

- **계단 위치**
  - SDK 2026.3: 128, 256, 512, 1024토큰.
  - SDK 2026.4: 136–192, 264–320, 520–576토큰 구간.
- **버킷 정렬**
  - 원래 요청은 632토큰이었음(검사 사진 512 px + 기준 사진 512 px).
  - 기준 사진만 256 px로 줄이자 440토큰으로 계단 아래에 들어감.
  - 입력 처리 시간이 **46%** 줄었고, 정확도 손실은 없었음.
- **prefix 캐시**는 캐시되지 않은 나머지 길이가 한 버킷 내려갈 때만 효과가 있었음.
- **GPU**에서는 계단이 나타나지 않음.

## NPU에서 산업용 VLM을 구성하는 순서

실험 결과를 바탕으로 정리한 다섯 단계임.

1. **한계 측정:** 정답 판정에 지연만 늘려 라인이 허용하는 지연을 측정함. 요청이 맞춰야 할 목표 지연이 정해짐. 이 라인에서는 0.6초였음.
2. **버킷 정렬:** SDK의 버킷 계단을 측정하고, 요청을 계단 바로 아래로 맞춤. 정확도 손실 없이 입력 처리 시간이 46% 줄었음.
3. **출력 축소:** 제어에 필요한 판정만 답하게 함. 버킷 정렬과 함께 응답 시간이 약 절반으로 줄었음.
4. **쿼리 분리 설계**
   - VLM에는 품목과 불량만 묻고, 행동은 규칙 코드가 정함.
   - 4B에서 R1 행동 정확도가 **0.75에서 0.84**로 올랐음. 두 단계 합계 0.24초로, 한 번에 전체 답을 받는 경우(0.34초)보다 빠름.
   - 32B에서는 0.75에서 0.86으로 올랐음.
5. **소형 모델 복제**
   - 카메라가 많으면 카드 1장에 들어가는 소형 모델을 카드마다 복제함.
   - 4B 4개로 p95 0.6초 이내에서 **초당 41.5건**을 처리함. 0.30 m/s 기준 검사 카메라 약 35대 분량임.

**NPU가 유리한 경우:** 지연 한계를 넘는 긴 답을 큰 모델로 받아야 할 때이며, 0.30–0.35 m/s에서 처리율이 +25~+44%p 높음. **차이가 없는 경우:** 한계 안(참/거짓 답, 소형 모델)에서는 두 장치가 같고, 아주 짧은 답에서는 GPU의 빠른 prefill이 유리함.

## 저장소 구성

```
agent/       프롬프트(agent/prompt.py)와 OpenAI 호환 VLM 클라이언트
sim/         MuJoCo 장면, 컨베이어, Franka Panda(mink IK), MVTec 3D-AD 물체, 10종 혼합 라인
runtime/     폐루프: 검사 파이프라인, 행동 루프, 기록된 판정의 재생
env/         컨베이어 환경 래퍼
bench/       실험
  e6_buckets.py      prefill 계단 측정(텍스트/이미지 프롬프트)
  e6_record.py       교차점용 물건별 기록(참/거짓, 판정, 전체 답)
  e6_throughput.py   동시 요청 측정, 데이터 병렬 복제
  e7_record.py       혼합 라인 기록(R1/R2, act/full), e7_twostage.py 쿼리 분리
  e7_loop.py         정답 또는 기록된 판정으로 폐루프 실행, e7_grid.sh는 전체 조건 실행
  npu_monitor.py     RNGD 전력·사용률 기록
serve/       모델별 furiosa-llm serve 실행 스크립트
gpu/         같은 측정을 GPU에서 vLLM으로 실행(번들 + 실행기)
analysis/    표와 그림; readme_figures.py가 이 README의 그림을 모두 그림
results/     RNGD와 GPU 세션의 원본 기록(JSONL)과 요약
tools/       SDK 2026.3용 체크포인트 도구, cold 요청 필터
```

`results/`에는 그림의 근거가 되는 기록이 모두 들어 있음: 요청별 지연·토큰·답(`e6_*`, `e7_*`), RNGD 전력 기록(`*_npu.jsonl`), GPU 전력(`*_gpu_power.csv`), 요약 표(`results/*_summary.txt`).

## 재현 방법

**포함된 기록에서 그림과 표 만들기 (CPU만 사용, 데이터셋 불필요):**

```bash
pip install numpy matplotlib
python -m analysis.readme_figures            # -> docs/figures/{crossover,staircase,latency_budget,closed_loop}.png
python -m analysis.e7_summary                # E7 기록 및 폐루프 표
python -m analysis.e6_session4 --gpu results/gpu_g4_night
```

**CPU에서 폐루프 실행 (기록된 판정 재생):**

1. 환경과 입력 데이터를 준비함.

   ```bash
   pip install -r requirements.txt               # furiosa-llm은 RNGD 서버에서만 필요
   git clone https://github.com/google-deepmind/mujoco_menagerie third_party/mujoco_menagerie   # 또는 MENAGERIE_DIR=...
   export MVTEC3D_ROOT=/path/to/mvtec_3d_anomaly_detection    # MVTec 3D-AD, 해당 라이선스에 따라 별도 다운로드
   export MUJOCO_GL=egl                          # 화면 없는 렌더링; 또는 osmesa (별도 sysroot는 OSMESA_LIB_DIR=...)
   ```

2. 기록된 판정을 시뮬레이터에 재생함.

   ```bash
   python -m bench.e7_loop --tag 32b4 --policy replay --record "results/e7/e7_record_32b4_clean_*.jsonl" \
       --config R2_full --speeds 0.25 0.3 0.35 --episodes 20
   ```

**RNGD 서버에서:**

```bash
serve/serve.sh 32b4 8000                       # Qwen3-VL-32B, SDK 2026.4 빌드, 카드 4장
python -m bench.e6_buckets --tag 32b4 --sweeps text image
python -m bench.e7_record --render-only        # 검사 사진 한 번 렌더링
python -m bench.e7_record --tag 32b4 --configs R1_act R1_full R2_act R2_full
serve/stop.sh
```

**GPU에서:** `gpu/make_bundle.sh`로 같은 요청을 묶고, `gpu/run_gpu.sh`로 vLLM 서빙과 nvidia-smi 전력 기록을 실행함.

## 한계

- **NPU 4장 대 GPU 1장**
  - RNGD용 32B 빌드는 카드 4장이 필요하고, RTX PRO 6000은 1장에 모델이 들어감.
  - 부하 상태에서 RNGD 4장의 합계 전력은 기록상 약 370–480 W, GPU는 약 434 W(동작 중 중앙값)임.
  - 서로 다른 세션에서 측정했으므로 요청당 에너지는 주장하지 않음.
  - 카드당 비용도 비교하지 않음.
- **시뮬레이션만 사용함.** 카메라, 벨트, 로봇 팔은 모두 시뮬레이션이며, 물건은 MuJoCo로 렌더링한 MVTec 3D-AD 스캔임. 실제 로봇에서는 실행하지 않음.
- **단일 요청 지연 기준임.** 교차점과 폐루프는 한 번에 요청 하나를 기준으로 함. 처리량은 데이터 병렬 소형 모델에서만 측정함.
- **기본 서빙 설정을 사용함.** NPU는 furiosa-llm 허브 빌드와 SDK가 컴파일한 버킷을 그대로 썼고, GPU는 vLLM 기본 설정(prefix 캐시 끔)을 썼음. 양쪽 모두 별도 튜닝은 하지 않음.

## 감사의 글

- 2026년 2학기 *인공지능반도체연구(엣지 NPU 기반 AI 추론 및 응용)* 수업의 6팀(김범수, 박종선) 프로젝트임.
- FuriosaAI RNGD 서버와 GPU 장비를 제공해 주신 수업 운영진께 감사드림.
- furiosa-llm과 Hugging Face의 Qwen3-VL 빌드를 제공한 FuriosaAI에 감사드림.
- 물체 데이터는 **MVTec 3D-AD**를 사용함: P. Bergmann, X. Jin, D. Sattlegger, C. Steger, *The MVTec 3D-AD Dataset for Unsupervised 3D Anomaly Detection and Localization*, VISAPP 2022. 데이터셋 라이선스는 CC BY-NC-SA 4.0이며, 이 저장소에는 데이터셋 파일이 포함되지 않음.
- 로봇 모델은 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)의 Franka Emika Panda이며, 별도로 받아야 함.

## 라이선스

- **코드와 측정 기록:** [MIT](LICENSE).
- **시연 GIF:** `docs/figures/demo_npu_vs_gpu.gif`에는 MVTec 3D-AD 물체의 렌더링과 사진 일부가 포함되어 있음. 데이터셋 라이선스에 따라 **CC BY-NC-SA 4.0**으로 공유함.
