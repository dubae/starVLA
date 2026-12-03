# Experiment branches

One branch per experiment (`exp/<name>`), branched from `starVLA_dev`. This file on `starVLA_dev`
is the index: add a row when a branch is created and update it when results come in.
Common baseline unless stated: SmolVLA (`lerobot/smolvla_base`) full fine-tuning on RoboCasa
Human-50 (`starvla_smolvla_full_robocasa_human50.yaml`: chunk 50, 32 obs/step, AdamW 1e-4,
cosine to 2.5e-6, 50k steps). Eval: 24 tasks x 50 episodes, official split, `N_ACT=50`, seed 0.
Baseline **A = 30.4%** (flow matching, Beta time sampling, 10 Euler steps, EGL); OSMesa gives 30.3%
(measured 2026-11-25, per-task r = 0.992; W&B `starVLA_dev_human50_smolvla_full_50k`).
W&B: https://forge.coreweave.com/wandb/duhoe/starvla_poc, runs named `{branch}_{run_id}` (see `AGENTS.md`).

| branch | question | change vs. baseline | status (date) | RoboCasa Human-50 |
|---|---|---|---|---|
| `exp/smolvla-kv-stopgrad` | Does cutting upper-layer gradients at the VLM -> expert K/V hand-off help? | `framework.smolvla.vlm_kv_stopgrad: true` (VLM q_proj frozen; forward unchanged) | done (2026-11-23) | 27.0% (vs 30.4%) |
| `exp/bench-forget` | Does continuing on LIBERO-object erase RoboCasa skills? | stage 2 from A on LIBERO-object, 20k steps: B full / C attention q,k,v,o only / D MLP gate,up only | done (2026-11-25) | B 1.5%, C 3.8%, D 7.0% (LIBERO-object 92.4 / 93.2 / 90.4%); most of the drop happens in the first 1k steps |
| `exp/drift` | Can a one-step Drifting generator replace flow matching (1 NFE)? | `objective: drift`, G=16 samples/obs, R=[0.02, 0.05, 0.2] | G16 50k done (2026-11-24); B1 (+ forward-dynamics latent loss) failed twice, in progress | 26.0% (OSMesa); EGL partial 5 tasks 36.4% |
| `exp/timestep` | Train flow matching only at the timesteps used at inference? | `time_sampling: discrete`, t ~ U{0.1, ..., 1.0} (`train_num_steps: 10`) instead of Beta(1.5, 1) on (0, 1]; 2 GPUs x 16 | done (2026-11-25) | 30.7% (OSMesa; A 30.3% OSMesa) |
| `exp/cfg` | Does classifier-free guidance on the observation help the VLA policy? | train with p=0.1 null conditioning (vision + language replaced by null tokens together, state kept); sample v = v_null + w (v_cond - v_null) | done (2026-11-26) | w=1 30.7%, w=2 25.6% (OSMesa; A 30.3% OSMesa) |
| `exp/interval-sum` | Does predicting interval sums S_i = sum(a[t..t+i]) of the arm command (instead of raw a_i) help? | A-pad: `drop_incomplete_action_chunks: true` (no end padding; control). B: A-pad + arm pos/rot target S_i with per-slot z-score, decoded a_i = S_i - S_{i-1} in the server. Follow-ups: (1) arm LPF 3 Hz at decode, (2) closed-loop tracking of the chunk (K=0.5), (3) relpose: + recorded relative eef pose D_i, Q_i as 7 extra target dims | done (2026-11-30) | A-pad 33.7%, B 29.9%, B+LPF 33.5%; tracking hurts everywhere (A-pad 27.3%, B+LPF 24.7%, relpose 33.4% learned / 28.8% nominal); relpose open-loop 36.1% (30k ckpt 29.9%); one seed (OSMesa; A 30.3% OSMesa) |
| `exp/robocasa_agent` | Human teleop vs. agent teleop data: which trains a better policy? | same 50 scenes/task as Human-50 (layout, objects, init state, cameras, generative textures restored exactly), only the actions come from LLM-written scripted policies (Opus subagents); PoC on 15 non-PnP tasks (CoffeeSetupMug excluded) x 50 matched scenes = 750 demos per source (agent 170.6k frames vs. human 191.3k); SmolVLA full FT, 30k steps, batch 32 | done | OSMesa official eval, 15 tasks x 50 eps: **human 44.4% vs. agent 30.8% (-13.6 pt)**. Agent loses on Drawers (81->31), Sink (46.7->13.3), Doors (41.5->29), Stove (20->15); wins on Microwave (65->78) and Coffee (14->29). Agent actions saturate far more (bang-bang P-servo) and have larger |da|. W&B: human `p84ijkzk`, agent `dbgsujkb`. Follow-ups: (1) mix human+agent (1500 demos, same 30k steps): **21.9%**, below both (Doors 23, Drawers 21, Sink 16.7, Stove 6, Coffee 12, Microwave 54), W&B `hwv54svj`; (2) retimed agent data (idle frames removed, path re-executed at the human demo length; 660/750 scenes at human length, the rest needed fallbacks: longer 66, shorter 10, gripper waits kept 12, plain replay 2): **34.8%** (+4.0 vs agent, -9.6 vs human; Drawers 31->57 with CloseDrawer 40->92, Sink 13.3->32, Doors 29->25.5, Stove 15->16, Coffee 29->23, Microwave 78->66), W&B `jotgx07w`. Human-data analysis (flow-matching view, report artifact): the learned flow is nearly straight (NFE 1-50, noise=0 change nothing); human data has 37% exact-zero arm entries (deadzone), variable start delays and 5.5x larger action jumps at chunk boundaries than inside, all visible in the policy, but inference-time fixes (deadzone snap 42.5, N_ACT 25 44.3, NFE 50 44.5, noise 0 45.2 vs 44.4) stay within noise; per-task sample spread on training frames predicts failure (Spearman -0.82, -0.60 controlling for gripper-switch share). Training-time: seed-7 rerun **41.9%** (W&B `wynnzr1z`; per-task up to 40 pt apart), 5-step low-passed arm commands **46.9%** (W&B `jxbxkuh5`; Sink 46.7->63.3 consistently, others within seed noise). |
| `exp/libero_lowpass` | Does low-passing the human teleop arm commands help a flow policy on another dataset (LIBERO)? | follow-up of exp/robocasa_agent (RoboCasa: 5-step moving average of the arm commands 44.4 -> 46.9%, Sink +12-17 pt). All 4 LIBERO suites (IPEC no-noops, 1693 demos) in the RoboCasa layout (bench_forget converter), SmolVLA from `lerobot/smolvla_base`, baseline recipe, 20k steps, batch 32: recorded actions vs. arm commands (dims 0:6) low-passed by a centred 5-step moving average | done (2026-12-02): **no effect** | LIBERO eval (4 suites x 10 tasks x 50 fixed init states, `N_ACT=10`, seed 7, EGL, NFE 10), raw -> LP5: spatial 93.0 -> 93.0, object 98.2 -> 99.0, goal 93.6 -> 94.4, libero_10 82.2 -> 79.0; **mean 91.8 -> 91.4%** (per-suite SE ~1-2 pt). The RoboCasa gain does not transfer. LIBERO arm commands have the same texture as RoboCasa human (exact zeros 25% vs 36%, discrete value lattice) and a little less HF power (DCT k>=10 share 0.015 vs 0.023), but success is near ceiling (single seed). W&B `eval_egl/*` on both training runs |
| `exp/action_diffusability` | Is the human teleop action distribution itself hard for flow matching (a "diffusability" question), and can a change of the target distribution or of training fix it? | follow-up of exp/robocasa_agent. Human arm commands are lattice-valued (pos 1/140, rot 1/350) with 20-48% exact zeros per axis (SpaceMouse deadzone); their flow loss is 1.65x the agent data's near the data end (t=0.05) and half of it near the noise end. RoboCasa Human-50 SmolVLA recipe (30k steps, seed 42, 15 non-PnP tasks), one run each: E2 human + train-time uniform dequantization of the arm lattice; E4 human + training t ~ U(0,1) instead of Beta(1.5,1); E1 agent data put on the human lattice + human-matched deadzone (error feedback keeps the displacement), and lattice only | done: 4/4 runs, chunk-16 reruns, DCT low-passed training data (2026-12-03) | OSMesa eval 15 tasks x 50, `N_ACT=50`, seed 0, NFE 10; flow loss by noise level on the run's own frames. Baselines: human 44.4 / 41.9 (seed 42 / 7), agent 30.8. **human_dequant 45.9%** (within seed noise); loss by t identical to human on the same 1162 frames (ratio 0.99-1.04). **agent_hqdz 31.1%** (agent 30.8): the texture raises the near-data loss (t=0.05: x1.45 on 85 paired frames, ~70% of the human/agent gap in log terms) without changing success, so the excess near-data loss of human data looks like irreducible target texture rather than a learning failure. Geometry (analysis/geom.py): human chunks have high local intrinsic dimension (TwoNN 19.5 vs agent 3.0, LP5 17.9, hqdz 4.6) and sparse cross-demo coverage; hqdz does not reproduce that. **human_tunif 44.5%**, **agent_hq 31.1%**: none of the four changes moves success, so value texture and the t-sampling are not the bottleneck. Held-out human demos (G2): human model's loss is 2.2x (t=0.05) to 5.8x (t=0.4) its training-frame loss (agent model 0.92-0.98): the human model memorizes demos, though its successful rollouts do not copy training chunks. High d comes from slow (<1 Hz) cross-demo variation, not from high frequencies (low-pass to 3 Hz: d 18.9), and grows with chunk length (H=2: 8.0, H=100: 23.2; agent ~3). Open-loop replay of 300 recorded demos: raw 94.0%, arm low-passed at 3 Hz 92.7%, 1 Hz 88.0%, 0.5 Hz 76.7%; timing removal (idea A) lowers d only to 17.2 and constant-speed retiming breaks contact tasks (94 -> 77-78%). Inference-side DCT low-pass of the human policy's chunks: 6 Hz 44.4%, 3 Hz 44.7% (vs 44.4%), so its excess high frequencies do not hurt. Spectrum: on training frames one sample has x0.90 / 0.57 / 1.05 / 1.72 of the demo power in 0.2-0.8 / 1-2.8 / 3-5.8 / 6-9.8 Hz (corr with the demo 0.84 / 0.26 / 0.03 / 0.00); the 1-3 Hz deficit is where replay starts to fail (correlational). **Chunk 16** (action_horizon = N_ACT = 16, 6 runs, W&B `*_c16_smolvla_30k`): human 44.3, human_dequant 42.4, human_tunif 46.8, agent 33.1, agent_hqdz 29.2, agent_hq 32.1% (chunk 50: 44.4 / 45.9 / 44.5 / 30.8 / 31.1 / 31.1): chunk length is not the cause; G2 at H=16 x2.1-6.0, d 14.1 vs 2.9. Noised inputs (analysis/noisy_geom.py, x_t = t eps + (1-t) a, 350-D arm+gripper): the training-set posterior over demos given x_t puts >= 0.92 on the true human demo up to t=0.2 (agent 0.6-0.8: near-duplicate chunks across demos), the two converge for t >= 0.4, and the action-only ideal G2 is ~1 for t >= 0.6 while the model's G2 stays 6-7x, so high-t memorization comes from the observation (one demo per scene), not from the action geometry. **DCT low-passed human training data** (arm commands per episode, ideal filter, make_dct_lp_dataset.py; W&B `human_ep3/ep6_smolvla_30k`): ep3 **45.3%**, ep6 **44.7%** (human 44.4 / 41.9; LP5 moving average 46.9): no effect, G2 unchanged (ep3 x2.8-7.7, ep6 x2.5-7.0 vs x2.4-7.4). The ep3 policy, trained on targets with 0.22x / 0.06x of the demo amplitude at 3-6 / 6-10 Hz, still samples 1.10x / 1.45x of the *unfiltered* demo there (5x / 24x its own targets), and its 0.2-0.8 / 1-2.8 Hz deficit (0.82 / 0.84 of target) equals the baseline's: the policy's spectral errors do not come from the high frequencies of the human data. Held-out frames give the same spectral ratios as training frames. |

## Details

### exp/interval-sum
W&B: `exp/interval-sum_human50_smolvla_{pad,isum,relpose}_50k` (`eval_osmesa*/`, `offline_heldout/`). Code: 9799567, 29494b3, 3a72324.
One seed, OSMesa, 24 tasks x 50 episodes (1 seed: ~+-3 %p noise between runs).
- B's interval-sum target gives no gain. Decoding a_i = S_i - S_{i-1} turns the per-slot error of S into step-to-step
  jitter (held-out: second-difference energy ~120x the recorded commands pooled, MSE 0.118 vs 0.077 for A-pad), and
  B's cumulative sum is not more accurate than A-pad's. A 3 Hz low-pass at decode removes the jitter: 29.9% -> 33.5% (= A-pad 33.7%).
- The command is not a displacement: the best linear command->motion model (lag kernel, 0.0109 m/unit) still misses the
  recorded eef displacement by 19 / 42 / 72 mm at step 10 / 25 / 49 with the ground-truth commands.
- Closed-loop tracking of the chunk (K=0.5) lowers success for every model (-3 to -9 %p), mostly Doors and Drawers
  (contact tasks), even with the learned reference (tracking error 13 mm, 15% of commands clipped).
- relpose's learned reference D_i is no better than "stay put" on held-out demos (247 vs 246 mm at step 49) and nearly
  equal to the motion implied by its own commands (cos 0.99): it adds no information beyond the commands. Its open-loop
  36.1% (+2.4 %p vs A-pad) is within one-seed noise (30k checkpoint 29.9%); needs more seeds before it counts.

### exp/smolvla-kv-stopgrad
W&B: `exp/smolvla-kv-stopgrad_human50_smolvla_kvsg_50k` (backfilled).
Stop-gradient at each VLM block's K/V hand-off to the action expert: the VLM's own attention uses
stop-grad q/k/v and the block-input residual is detached, while the K/V given to the expert stay
attached. Final train loss 0.0250 vs 0.0159 (full FT); 27.0% vs 30.4%. Test: `tests/test_smolvla_kv_stopgrad.py`.

### exp/bench-forget
Catastrophic-forgetting benchmark: LIBERO rewritten into the RoboCasa I/O layout
(`examples/experiments/bench_forget/`), continued training from A. All variants keep LIBERO-object
>= 90% but RoboCasa drops to 1.5-7.0%; a 2x2 weights x eval-setup check shows the drop comes from
the weights, not the stage-2 eval setup. See `examples/experiments/bench_forget/README.md` on the branch.

Forgetting curve (re-runs keeping checkpoints at 1k/5k/10k/15k; RoboCasa / LIBERO-object success %, 20k = runs above):

| stage-2 step | B full | C attention q,k,v,o | D MLP gate,up (+ SigLIP fc1) |
|---|---|---|---|
| 0 (A) | 30.4 / - | 30.4 / - | 30.4 / - |
| 1k | 5.0 / 13.8 | 10.5 / 24.2 | 11.1 / 38.4 |
| 5k | 0.7 / 59.8 | 4.2 / 69.6 | 7.2 / 70.8 |
| 10k | 0.8 / 85.6 | 2.7 / 89.6 | 6.5 / 88.2 |
| 15k | 1.0 / 93.0 | 3.6 / 88.8 | 7.6 / 90.4 |
| 20k | 1.5 / 92.4 | 3.8 / 93.2 | 7.0 / 90.4 |

RoboCasa falls during the 1k warmup, before LIBERO is learned, then stays flat; D keeps Drawers at 34-43%
(A 82%), doors and microwave go to ~0% for all three. W&B (backfilled from offline runs):
`exp/bench-forget_bench_forget_{B_full,C_attn_only,D_mlp_in_only}` and `exp/bench-forget_bench_forget_{B,C,D}_curve`.

### exp/drift
SmolVLA expert as a one-step generator a = eps - v(eps, t=1), trained with the Drifting objective
(arXiv 2602.04770): G=16 chunks per observation (VLM prefix computed once), attracted to the
ground-truth chunk and repelled from each other. Per category (OSMesa): PnP 3.0, Doors 37.5,
Drawers 78.0, Sink 48.7, Stove 18.0, Coffee 10.0, Microwave 41.0.
B1 adds a forward-dynamics latent loss: without normalization it was stopped at 6.7k steps, and with
LayerNorm (weight 100) the target latent collapsed at 1.2k steps. All three runs are on W&B (`exp/drift_*`).

### exp/timestep
Flow matching is trained only at the times the Euler sampler visits at inference
(t = 1, 0.9, ..., 0.1 for 10 steps; 4 steps -> 0.25 grid via `train_num_steps: 4`); t = 0 is never
queried, so it is never trained. Config `starvla_smolvla_tsdiscrete_robocasa_human50.yaml`.
W&B run `exp/timestep_human50_smolvla_tsdiscrete10_50k`. 50k steps on 2x H200 in 3h35 (3.87 it/s).
Eval with 10 Euler steps (OSMesa): **30.7%**, i.e. the same as A (OSMesa 30.3%, EGL 30.4%; +-1.3 pp
standard error over 1,200 episodes). Per category, tsdiscrete vs A: PnP 2.5 / 4.0, Doors 46.5 / 47.5, Drawers 82.0 / 82.0,
Sink 47.3 / 44.0, Stove 26.0 / 18.0, Coffee 4.7 / 10.7, Microwave 79.0 / 72.0.

### exp/cfg
Classifier-free guidance for the flow-matching action expert. Training: per sample, with probability
p = 0.1 the image tokens and the language tokens are replaced by null tokens (both at once; the
proprio-state token is kept). Inference: the conditional and null prefixes are run as one batch and each
Euler step uses v = v_null + w (v_cond - v_null) (w = 1: plain conditional sampling). Same recipe as A
(SmolVLA full FT on Human-50, 50k steps, from `lerobot/smolvla_base`); null tokens are learned vectors (one for
vision, one for language) and null text uses a fixed-length mask. Config `starvla_smolvla_cfg_robocasa_human50.yaml`,
test `tests/test_smolvla_cfg.py`. Eval: same protocol as A, OSMesa, guidance w = 1 (no guidance) and w = 2.
W&B run `exp/cfg_human50_smolvla_cfg_p01_50k`.
Result (OSMesa, 1,200 episodes each): training with null dropout alone does not hurt (w = 1: 30.7% vs A
30.3%, p = 0.89); guidance w = 2 lowers success to 25.6% (-5.1 pp vs w = 1, chi2 p = 0.006; paired per-task
Wilcoxon p = 0.028), mostly Microwave 79 -> 48 (TurnOnMicrowave 76 -> 22) and Drawers 79 -> 63; Sink
48 -> 52. Per category A / w=1 / w=2: PnP 2.5 / 1.0 / 2.5, Doors 43.5 / 46.0 / 37.5, Drawers 81.0 / 79.0 / 63.0,
Sink 48.0 / 48.0 / 52.0, Stove 17.0 / 20.0 / 15.0, Coffee 12.7 / 14.7 / 12.0, Microwave 78.0 / 79.0 / 48.0.
Training 5.5 h on 1x H200 (2.5 it/s).
