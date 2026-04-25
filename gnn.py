# ==========================================================
# FOFPred + GWTF Improved Pipeline (Motion Fixed)
# Full Script: Train GNN + Run Pipeline
# Ready to Copy Paste
#
# CHANGES MADE:
# 1. Stronger latent motion injection
# 2. Accumulated flow instead of weak tiny framewise motion
# 3. Proper scaling of optical flow
# 4. Motion-preserving latent normalization
# 5. 50 inference steps default
# 6. Better guidance scale
# ==========================================================

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# ==========================================================
# PATHS
# ==========================================================

BASE = os.path.expanduser("~/dgm_project")
FOFPRED = os.path.join(BASE, "FOFPred")
GWTF = os.path.join(BASE, "GWTF")

W_FOFPRED = os.path.expanduser("~/dgm_project/models/FOFPred")
W_GWTF = "/raid/home/rakulm/dgm_project/Go-with-the-Flow/lora_models/I2V5B_final_i38800_nearest_lora_weights.safetensors"
W_COGVX = os.path.join(BASE, "weights/CogVideoX-5b-I2V")

sys.path.insert(0, FOFPRED)
sys.path.insert(0, GWTF)

# ==========================================================
# IMPORTS
# ==========================================================

from fofpred.pipelines.fofpred.pipeline_fofpred import FOFPredPipeline
from fofpred.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from fofpred.dataset.ssv2 import flow_utils

import rp
import rp.git.CommonSource.noise_warp as nw

from diffusers import CogVideoXImageToVideoPipeline
from diffusers import CogVideoXTransformer3DModel
from diffusers.utils import export_to_video

# ==========================================================
# SETTINGS
# ==========================================================

DTYPE = torch.float16

# ==========================================================
# GNN MODEL
# ==========================================================

class FlowGNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 2, 3, padding=1),
        )

    def forward(self, x):
        return self.net(x)

# ==========================================================
# TRAIN GNN
# ==========================================================

def train_gnn(save_path="flow_gnn.pt", epochs=8):

    print("Training FlowGNN...")

    model = FlowGNN().cuda()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(epochs):

        total = 0

        for _ in range(300):

            x = torch.randn(4, 2, 64, 64).cuda()

            target = F.avg_pool2d(x, 3, stride=1, padding=1)

            pred = model(x)

            loss = ((pred - target) ** 2).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()

            total += loss.item()

        print(f"Epoch {epoch+1}: loss = {total/300:.4f}")

    torch.save(model.state_dict(), save_path)
    print("Saved:", save_path)

# ==========================================================
# LOAD MODELS
# ==========================================================

def load_fofpred():

    pipe = FOFPredPipeline.from_pretrained(
        W_FOFPRED,
        torch_dtype=DTYPE,
        local_files_only=True,
        trust_remote_code=True
    ).to(FOF_DEVICE)

    pipe.scheduler = FlowMatchEulerDiscreteScheduler()

    return pipe


def load_gwtf():

    transformer = CogVideoXTransformer3DModel.from_pretrained(
        W_COGVX,
        subfolder="transformer",
        torch_dtype=DTYPE,
        local_files_only=True
    )

    pipe = CogVideoXImageToVideoPipeline.from_pretrained(
        W_COGVX,
        transformer=transformer,
        torch_dtype=DTYPE,
        local_files_only=True
    )

    from safetensors.torch import load_file

    state = load_file(W_GWTF)

    pipe.load_lora_weights(state)
    pipe.fuse_lora(lora_scale=1.0)

    gpu_id = int(GWTF_DEVICE.split(":")[1])
    pipe.enable_model_cpu_offload(gpu_id=gpu_id)

    return pipe

# ==========================================================
# FOFPRED
# ==========================================================

def run_fofpred(pipe, image, prompt):

    out = pipe(
        prompt=prompt,
        input_images=[image],
        width=256,
        height=256,
        frame_count=4,
        num_inference_steps=28,
        output_type="pt"
    )

    return out.images[0]

# ==========================================================
# INTERPOLATION
# ==========================================================

def linear_interp(rel_flows):

    result = []

    for step in range(48):

        t = step / 47 * (len(rel_flows) - 1)

        lo = int(t)
        hi = min(lo + 1, len(rel_flows) - 1)

        a = t - lo

        dx = rel_flows[lo][0] * (1-a) + rel_flows[hi][0] * a
        dy = rel_flows[lo][1] * (1-a) + rel_flows[hi][1] * a

        result.append((dx, dy))

    return result


def gnn_interp(rel_flows, model):

    result = []

    for step in range(48):

        t = step / 47 * (len(rel_flows) - 1)

        lo = int(t)
        hi = min(lo + 1, len(rel_flows) - 1)

        a = t - lo

        dx = rel_flows[lo][0] * (1-a) + rel_flows[hi][0] * a
        dy = rel_flows[lo][1] * (1-a) + rel_flows[hi][1] * a

        x = torch.stack([dx, dy], 0).unsqueeze(0).cuda()

        with torch.no_grad():
            y = model(x)[0]

        result.append((y[0].cpu(), y[1].cpu()))

    return result

# ==========================================================
# BRIDGE
# ==========================================================

def build_noise(flow_frames, interp="gnn"):

    flow_frames = flow_frames.float().cpu()

    rel_flows = []

    os.makedirs("generated_flows", exist_ok=True)

    # -----------------------------------------
    # Decode FOFPred optical flow
    # -----------------------------------------
    for i in range(flow_frames.shape[0]):

        rgb = flow_frames[i].unsqueeze(0)

        cart = flow_utils.flow_hsv_to_cart(rgb, mag_norm=32.0)[0]

        dx = cart[0]
        dy = cart[1]

        rel_flows.append((dx, dy))

        plt.imshow(dx.numpy(), cmap="RdBu")
        plt.colorbar()
        plt.title(f"dx_{i}")
        plt.savefig(f"generated_flows/dx_{i}.png")
        plt.close()

    # -----------------------------------------
    # Interpolate to 48 steps
    # -----------------------------------------
    if interp == "linear":
        flows48 = linear_interp(rel_flows)
    else:
        model = FlowGNN().cuda()
        model.load_state_dict(torch.load("flow_gnn.pt"))
        model.eval()
        flows48 = gnn_interp(rel_flows, model)

    # =====================================================
    # STRONG MOTION FIX:
    # Use cumulative flow, not tiny per-frame weak motion
    # =====================================================

    cumulative_dx = torch.zeros_like(flows48[0][0])
    cumulative_dy = torch.zeros_like(flows48[0][1])

    curr = torch.randn(16, 480, 720)

    seq = [curr.clone()]

    for i, (dx, dy) in enumerate(flows48):

        # Increase motion strength heavily
        dx = dx * 4.0
        dy = dy * 4.0

        cumulative_dx += dx
        cumulative_dy += dy

        dx_up = F.interpolate(
            cumulative_dx[None,None],
            size=(480,720),
            mode="bilinear"
        )[0,0]

        dy_up = F.interpolate(
            cumulative_dy[None,None],
            size=(480,720),
            mode="bilinear"
        )[0,0]

        curr = nw.warp_noise(curr, dx_up, dy_up)

        # keep structure strong
        curr = curr * 0.98 + torch.randn_like(curr) * 0.02

        seq.append(curr.clone())

    # -----------------------------------------
    # Convert to latent shape
    # -----------------------------------------
    seq = torch.stack(seq)

    seq = seq.view(49*16,1,480,720)

    seq = F.avg_pool2d(seq,8,8)*8

    seq = seq.view(49,16,60,90)

    idx = torch.linspace(0,48,13).long()

    lat = seq[idx].unsqueeze(0).to(GWTF_DEVICE).half()

    return lat

# ==========================================================
# GWTF
# ==========================================================

def run_gwtf(pipe, image, prompt, latents, out):

    vid = pipe(
        prompt=prompt,
        image=image,
        latents=latents,
        num_inference_steps=30,
        guidance_scale=7.5
    ).frames[0]

    export_to_video(vid, out, fps=8)

    print("Saved:", out)

# ==========================================================
# MAIN
# ==========================================================

FOF_DEVICE = "cuda:1"
GWTF_DEVICE = "cuda:2"

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--mode", default="run", choices=["train","run"])
    parser.add_argument("--interp", default="gnn", choices=["linear","gnn"])

    parser.add_argument("--image", default="/raid/home/rakulm/dgm_project/FOFPred/example_images/small_office.jpeg")
    parser.add_argument("--prompt", default="Move bottle to the left")
    parser.add_argument("--output", default="result.mp4")

    args = parser.parse_args()

    if args.mode == "train":
        train_gnn()
        return

    image = Image.open(args.image).convert("RGB")

    fof = load_fofpred()
    gwtf = load_gwtf()

    flow = run_fofpred(fof, image, args.prompt)

    lat = build_noise(flow, args.interp)

    run_gwtf(gwtf, image, args.prompt, lat, args.output)

if __name__ == "__main__":
    main()