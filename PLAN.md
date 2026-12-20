# Plan

Goal: measure how far common load-test shortcuts misjudge an LLM server's capacity, and why.

| Phase | Where | Command | Done when |
|---|---|---|---|
| 1. Workloads | Mac | `benchgap build` | Checks pass; same seed gives identical files |
| 2. Capacity search | Mac, then Colab | `pytest`, `benchgap mock-check` | Known limit found within 5% |
| 3. Pilot | Colab L4 | `benchgap floor`, then `search --workload baseline` and `C` | Repeats agree within about 10%, no client warnings, target is reachable |
| 4. Full runs | Colab L4 | `search --workload A`, `B`, `D`, `E`, then the extra windows | Every workload has a capacity and a spread |
| 5. Explain | Colab L4, then Mac | `benchgap explain`, `benchgap report` | Each gap has a cause backed by data, or is marked unexplained |
| 6. Publish | Mac | Fill in docs/findings.md and the README result | Someone else can reproduce one result |

Phases 1 and 2 are built. Phases 3 to 6 need GPU time.

## Decisions and why

- **Spread comes from different trace windows, not only repeats.** Replaying one trace three
  times measures server noise. With 2,000 requests, p99 rests on about 20 of them, so another
  stretch of traffic can give another answer. The `windows` stage repeats everything on two more windows.
- **Short runs only locate the limit.** Every reported number comes from 2,000-request runs.
- **Prefix sharing is an assumption.** BurstGPT does not record it, so D and E depend on the
  level we chose. `sensitivity` shows how the baseline moves with less and more sharing.
- **Cache block size is pinned to 64,** the vLLM 0.35 default. The workload files use 16-token
  prefix ids; these are separate settings.
- **Run C reports the request rate achieved,** not the number of users, so it can be compared
  with the others. Its first two rounds are dropped because all users start together.
- **One search per command,** so GPU time can be split across sessions. Colab speed may drift
  between sessions; repeat the baseline if results look inconsistent.
- **Causes are compared at the same request rate.** The `explain` stage runs the baseline at
  the rate each of A, B and C said was fine.

## Optional follow-ups

1. Parasail dedicated instance: baseline and C only, using `configs/external.yaml`.
2. SGLang: baseline, C and D, using `configs/external.yaml`.
3. Custom traffic logs with only timestamps, token counts and prefix hashes.
4. A pass/fail check for CI, and tests with several GPUs.
