"""Probe a trained SmolVLA flow policy on (a subset of) its own training frames.

Per observation (S samples from the same noise seeds for every NFE):
  - error to the recorded chunk: mean over samples, best of S, error of the sample mean
  - sample spread (std across samples): how multi-modal / uncertain the policy is at that frame
  - discretization: |x_NFE - x_50| with the same noise (curvature of the learned flow)
  - straightness at NFE 50: mean_k |(-v_k) - D|^2 / |D|^2, D = x_0 - x_1 (chord noise -> sample)
  - flow-matching loss at fixed t (t=1 noise, t=0 data): the conditional-variance floor shows at large t
All in the model's normalized action space, arm + gripper dims (0:7).

    python -m examples.simBenchmarks.Robocasa_human50.agent_teleop.analysis.model_probe --run human_smolvla_30k --source human
Output: /mnt/nvme/duhoekim/logs/robocasa_agent/analysis/probe_<run>_on_<source>.jsonl
"""
from __future__ import annotations

import argparse
import os
import json
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from examples.simBenchmarks.Robocasa_human50.human50_tasks import AGENT_POC_TASKS

REPO = Path(__file__).resolve().parents[5]
SOURCES = {"agent_hq": "robocasa_agent50_hq", "agent_hqdz": "robocasa_agent50_hqdz",  # exp/action_diffusability
           "human_ep3": "robocasa_human50_ep3", "human_ep6": "robocasa_human50_ep6",  # DCT low-pass (make_dct_lp_dataset.py)
           "human": "robocasa_human50_matched", "agent": "robocasa_agent50", "retimed": "robocasa_agent50_retimed",
           "mix": "robocasa_mix50", "human_lp5": "robocasa_human50_lp5",  # mix: the mix run's own 30 datasets (human/ + agent/), labelled per frame
           "human_heldout": "robocasa_human50_heldout_ts"}  # G2: held-out human demos read with the training normalization stats
OUT = Path(os.environ.get("STARVLA_PROBE_OUT", "/mnt/nvme/duhoekim/logs/robocasa_agent/analysis"))
D = 7  # arm (6) + gripper (1)
TGRID = [0.05, 0.2, 0.4, 0.6, 0.8, 0.95]


@torch.no_grad()
def sample_with_velocities(m, prefix_pad_masks, pkv, noise, num_steps, record=False):
    dt = -1.0 / num_steps
    x = noise
    vs = []
    for k in range(num_steps):
        t = torch.full((noise.shape[0],), 1.0 + k * dt, dtype=torch.float32, device=noise.device)
        v = m.denoise_step(prefix_pad_masks, pkv, x, t)
        if record:
            vs.append(v[:, :, :D].float())
        x = x + dt * v
    return x, vs


@torch.no_grad()
def prefix_cache(m, images, img_masks, lang_tokens, lang_masks, state):
    from starVLA.model.framework.VLM4A.SmolVLA import make_att_2d_masks

    pe, ppm, pam = m.embed_prefix(images, img_masks, lang_tokens, lang_masks, state)
    att = make_att_2d_masks(ppm, pam)
    pos = torch.cumsum(ppm, dim=1) - 1
    _, pkv = m.vlm_with_expert.forward(attention_mask=att, position_ids=pos, past_key_values=None,
                                       inputs_embeds=[pe, None], use_cache=True, fill_kv_cache=True)
    return ppm, pkv


def rms(x, axis):
    return torch.sqrt((x ** 2).mean(axis))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", required=True, choices=list(SOURCES))
    ap.add_argument("--demos-per-task", type=int, default=6)
    ap.add_argument("--frame-stride", type=int, default=20)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--nfe", default="1,2,5,10,50")
    ap.add_argument("--loss-noises", type=int, default=4)
    ap.add_argument("--tag", default="", help="output name suffix")
    ap.add_argument("--save-samples", action="store_true", help="also save NFE-10 samples + recorded chunks (npz)")
    a = ap.parse_args()

    from starVLA.dataloader.lerobot_datasets import get_vla_dataset
    from starVLA.model.framework.base_framework import baseframework

    run = REPO / "playground/Checkpoints" / a.run
    cfg = OmegaConf.load(run / "config.full.yaml")
    dcfg = cfg.datasets.vla_data
    dcfg.data_root_dir = str(REPO / "playground/Datasets" / SOURCES[a.source])
    mix = get_vla_dataset(data_cfg=dcfg)
    model = baseframework.from_pretrained(str(run / "final_model/pytorch_model.pt")).cuda().eval()
    nfes = [int(x) for x in a.nfe.split(",")]
    S = a.samples
    OUT.mkdir(parents=True, exist_ok=True)
    out = open(OUT / f"probe_{a.run}_on_{a.source}{'_' + a.tag if a.tag else ''}.jsonl", "w")
    t0 = time.time()
    saved = dict(samples=[], gt=[], task=[], part=[], traj=[], frame=[])
    labels = [(t, a.source) for t in AGENT_POC_TASKS] if a.source != "mix" else \
        [(t, s) for s in ("human", "agent") for t in AGENT_POC_TASKS]
    for (task, part), ds in zip(labels, mix.datasets):
        assert task in str(ds.dataset_path) and (a.source != "mix" or f"/{part}/" in str(ds.dataset_path)), (task, ds.dataset_path)
        trajs = sorted({tr for tr, _ in ds.all_steps})
        pick = set(trajs[:: max(1, len(trajs) // a.demos_per_task)][: a.demos_per_task])
        idx = [i for i, (tr, b) in enumerate(ds.all_steps) if tr in pick and b % a.frame_stride == 0]
        lens = {}
        for tr, b in ds.all_steps:
            lens[tr] = max(lens.get(tr, 0), b + 1)
        n_done = 0
        for i in idx:
            tr, b = ds.all_steps[i]
            ex = ds[i]
            gen = torch.Generator(device="cuda").manual_seed(int(tr) * 100003 + int(b))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                exs = [ex] * S
                images, img_masks = model._prepare_images(exs)
                lang_tokens, lang_masks = model._prepare_language(exs)
                state = model._prepare_state(exs)
                gt = torch.from_numpy(np.asarray(ex["action"], dtype=np.float32))[:, :D].cuda()
                ppm, pkv = prefix_cache(model, images, img_masks, lang_tokens, lang_masks, state)
                noise = torch.randn(S, model.chunk_size, model.max_action_dim, generator=gen, device="cuda")
                xs, vel = {}, None
                for n in nfes:
                    x, vs = sample_with_velocities(model, ppm, pkv, noise, n, record=(n == max(nfes)))
                    xs[n] = x[:, :, :D].float()
                    if vs:
                        vel = torch.stack(vs)  # [K, S, H, D]
                # flow loss at fixed t
                B = a.loss_noises
                exl = [ex] * B
                act = model._prepare_actions(exl)
                li, lm = model._prepare_images(exl)
                lt, lmask = model._prepare_language(exl)
                st = model._prepare_state(exl)
                lossd = {}
                for tt in TGRID:
                    nz = torch.randn(act.shape, generator=gen, device="cuda")
                    l = model.compute_flow_loss(li, lm, lt, lmask, st, act, noise=nz,
                                                time=torch.full((B,), tt, device="cuda"))
                    lossd[str(tt)] = float(l[:, :, :D].float().mean())
            r = dict(task=task, part=part, traj=int(tr), frame=int(b), progress=b / lens[tr],
                     gt_arm_absmax=float(gt[:, :6].abs().max()), gt_arm_mean=float(gt[:, :6].abs().mean()),
                     gt_idle_frac=float((gt[:, :6].abs().amax(1) < 0.05).float().mean()), loss_t=lossd)
            ref = xs[max(nfes)]
            for n, x in xs.items():
                e = rms(x - gt[None], (1, 2))  # [S]
                r[f"err_mean_{n}"] = float(e.mean())
                r[f"err_best_{n}"] = float(e.min())
                r[f"err_of_mean_{n}"] = float(rms(x.mean(0) - gt, (0, 1)))
                r[f"spread_{n}"] = float(torch.sqrt(x.var(0).mean()))
                r[f"spread_arm_{n}"] = float(torch.sqrt(x[:, :, :6].var(0).mean()))
                r[f"spread_grip_{n}"] = float(torch.sqrt(x[:, :, 6].var(0).mean()))
                r[f"disc_{n}"] = float(rms(x - ref, (1, 2)).mean())
            chord = xs[max(nfes)] - noise[:, :, :D].float()  # displacement noise -> sample
            dev = ((-vel) - chord[None]).pow(2).sum((2, 3)).mean(0) / chord.pow(2).sum((1, 2))
            r["straightness_err"] = float(dev.mean())
            out.write(json.dumps(r) + "\n")
            if a.save_samples:
                saved["samples"].append(xs[10 if 10 in xs else max(nfes)].cpu().numpy().astype(np.float16))
                saved["gt"].append(gt.cpu().numpy().astype(np.float32))
                for k, v in (("task", task), ("part", part), ("traj", int(tr)), ("frame", int(b))):
                    saved[k].append(v)
            n_done += 1
        out.flush()
        print(f"[{a.run} on {a.source}] {part} {task}: {n_done} frames, {time.time() - t0:.0f}s", flush=True)
    out.close()
    if a.save_samples:
        np.savez_compressed(OUT / f"samples_{a.run}_on_{a.source}{'_' + a.tag if a.tag else ''}.npz", **{k: np.asarray(v) for k, v in saved.items()})


if __name__ == "__main__":
    main()
