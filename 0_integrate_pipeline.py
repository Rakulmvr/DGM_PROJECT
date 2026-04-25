"""
FOFPred + GWTF Pipeline v4
Adds flow visualizations while keeping the FOFPred -> GWTF bridge aligned
with the integration design:
  1. Decode FOFPred's RGB/HSV flow into dense (dx, dy)
  2. Remove background motion for static-camera generation
  3. Interpolate the 4 FOFPred flow frames into 48 frame-to-frame steps
  4. Warp noise sequentially, the way GWTF expects
  5. Save generated optical flows to ./generated_flows/ folder

Usage:
    CUDA_VISIBLE_DEVICES=1 python pipeline_v4.py \
        --image FOFPred/example_images/small_office.jpeg \
        --prompt "Moving the bottle from right to left" \
        --output result_v4.mp4
"""

import os, sys, argparse



BASE      = os.path.expanduser("~/dgm_int")
BASE      = os.path.expanduser("~/dgm_project")
FOFPRED   = os.path.join(BASE, "FOFPred")
GWTF      = os.path.join(BASE, "GWTF")
W_FOFPRED = os.path.expanduser("~/dgm_project/models/FOFPred")

W_GWTF = "/raid/home/rakulm/dgm_project/Go-with-the-Flow/lora_models/I2V5B_final_i38800_nearest_lora_weights.safetensors"
W_COGVX   = os.path.join(BASE, "weights/CogVideoX-5b-I2V")

sys.path.insert(0, FOFPRED)
sys.path.insert(0, GWTF)

import torch
import numpy as np
import torch.nn.functional as F
import rp
import rp.git.CommonSource.noise_warp as nw
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2

from diffusers import CogVideoXImageToVideoPipeline
from diffusers import AutoencoderKLCogVideoX, CogVideoXTransformer3DModel
from diffusers.utils import export_to_video
from transformers import T5EncoderModel
import sys
sys.path.append("/raid/home/rakulm/dgm_project/FOFPred")
from fofpred.pipelines.fofpred.pipeline_fofpred import FOFPredPipeline
from fofpred.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from fofpred.dataset.ssv2 import flow_utils

# DEVICE  = "cuda:0"
FOF_DEVICE  = "cuda:0"
GWTF_DEVICE = "cuda:5"
# DTYPE   = torch.bfloat16
import os
os.environ["TORCH_CUDA_ARCH_LIST"] = "7.0"
os.environ["TRITON_DISABLE_AUTOTUNE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

DTYPE = torch.float16

B, F_LAT, C, H_LAT, W_LAT = 1, 13, 16, 60, 90

def load_fofpred():
    print("[1/2] Loading FOFPred...")

    pipe = FOFPredPipeline.from_pretrained(
        W_FOFPRED,
        torch_dtype=DTYPE,
        local_files_only=True,
        trust_remote_code=True
    ).to(FOF_DEVICE)

    pipe.scheduler = FlowMatchEulerDiscreteScheduler()
    return pipe


def load_gwtf():
    print("[2/2] Loading GWTF...")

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

    print("Loading local LoRA directly...")
    state_dict = load_file(W_GWTF)

    pipe.load_lora_weights(state_dict)
    pipe.fuse_lora(lora_scale=1.0)

    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    # THIS is correct multi-GPU memory management
    pipe.enable_model_cpu_offload()

    return pipe

# ── FOFPred inference ─────────────────────────────────────────────────────
def run_fofpred(
    pipe,
    image,
    prompt,
    seed=42,
    fofpred_steps=28,
    fofpred_text_guidance=5.5,
    fofpred_image_guidance=2.2,
):
    print("\n[Stage 1] Running FOFPred...")
    results = pipe(
        prompt=prompt, input_images=[image],
        width=256, height=256,
        max_input_image_side_length=512, max_pixels=65536,
        num_inference_steps=fofpred_steps, max_sequence_length=1024,
        text_guidance_scale=fofpred_text_guidance,
        image_guidance_scale=fofpred_image_guidance,
        negative_prompt="",
        generator=torch.Generator(device=FOF_DEVICE).manual_seed(seed),
        output_type="pt", frame_count=4,
    )
    flow = results.images[0]
    print(f"      Flow shape: {flow.shape}, range: [{flow.min():.3f}, {flow.max():.3f}]")
    return flow


# ── Flow saving & visualization ───────────────────────────────────────────
def save_flows(raw_flows, rel_flows, masks, cumul_flows_49,
               flow_H, flow_W, out_dir):
    """Save all flow representations to generated_flows/ folder."""
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n[Saving flows to {out_dir}]")

    # 1. Raw decoded flows (4 frames)
    for i, (dx, dy) in enumerate(raw_flows):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        im0 = axes[0].imshow(dx.numpy(), cmap='RdBu', vmin=-64, vmax=64)
        axes[0].set_title(f'Raw dx Frame {i} (mean={dx.mean():.1f})')
        plt.colorbar(im0, ax=axes[0])
        im1 = axes[1].imshow(dy.numpy(), cmap='RdBu', vmin=-64, vmax=64)
        axes[1].set_title(f'Raw dy Frame {i} (mean={dy.mean():.1f})')
        plt.colorbar(im1, ax=axes[1])
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'raw_flow_frame{i:02d}.png'), dpi=80)
        plt.close()

    # 2. Relative (bg-subtracted) flows (4 frames)
    for i, (dx, dy) in enumerate(rel_flows):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        vmax = max(abs(dx).max().item(), abs(dy).max().item(), 1.0)
        im0 = axes[0].imshow(dx.numpy(), cmap='RdBu', vmin=-vmax, vmax=vmax)
        axes[0].set_title(f'Relative dx Frame {i} (mean={dx.mean():.2f})')
        plt.colorbar(im0, ax=axes[0])
        im1 = axes[1].imshow(dy.numpy(), cmap='RdBu', vmin=-vmax, vmax=vmax)
        axes[1].set_title(f'Relative dy Frame {i} (mean={dy.mean():.2f})')
        plt.colorbar(im1, ax=axes[1])
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'relative_flow_frame{i:02d}.png'), dpi=80)
        plt.close()

    # 3. Spatial masks (where object motion exists)
    for i, mask in enumerate(masks):
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(mask.numpy(), cmap='hot', vmin=0, vmax=1)
        ax.set_title(f'Object Motion Mask Frame {i} '
                     f'({mask.float().mean()*100:.1f}% pixels active)')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'mask_frame{i:02d}.png'), dpi=80)
        plt.close()

    # 4. Cumulative flow trajectory (49 frames) as quiver plot
    # Sample every 6th frame
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    sample_idxs = np.linspace(0, 48, 10).astype(int)
    for j, idx in enumerate(sample_idxs):
        ax = axes[j // 5][j % 5]
        dx_c, dy_c = cumul_flows_49[idx]
        # Subsample for quiver
        step = max(flow_H // 12, 1)
        Y, X = np.mgrid[0:flow_H:step, 0:flow_W:step]
        U = dx_c.numpy()[::step, ::step]
        V = dy_c.numpy()[::step, ::step]
        ax.quiver(X, Y, U, V, scale=50, scale_units='inches', color='blue', alpha=0.7)
        ax.set_xlim(0, flow_W)
        ax.set_ylim(flow_H, 0)
        ax.set_title(f'Cumul Flow t={idx}')
        ax.set_aspect('equal')
    plt.suptitle('Cumulative Flow Trajectory (49 frames)', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'cumulative_flow_trajectory.png'), dpi=80)
    plt.close()

    # 5. HSV color wheel visualization of relative flow
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for i, (dx, dy) in enumerate(rel_flows):
        # Convert to HSV color wheel
        magnitude = torch.sqrt(dx**2 + dy**2)
        angle     = torch.atan2(dy, dx)
        # Normalize
        mag_norm = (magnitude / (magnitude.max() + 1e-8)).numpy()
        ang_norm = ((angle + np.pi) / (2 * np.pi)).numpy()
        # Build HSV image
        hsv = np.zeros((flow_H, flow_W, 3), dtype=np.float32)
        hsv[..., 0] = ang_norm        # hue = direction
        hsv[..., 1] = mag_norm        # sat = magnitude
        hsv[..., 2] = 1.0             # val = 1
        rgb = cv2.cvtColor((hsv * 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
        axes[i].imshow(rgb)
        axes[i].set_title(f'Flow Frame {i} (HSV)')
        axes[i].axis('off')
    plt.suptitle('Relative Flow — HSV Color Wheel Visualization', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'flow_hsv_visualization.png'), dpi=80)
    plt.close()

    # 6. Save raw flow values as numpy for further analysis
    np.save(os.path.join(out_dir, 'raw_flows_dx.npy'),
            np.stack([dx.numpy() for dx, dy in raw_flows]))
    np.save(os.path.join(out_dir, 'raw_flows_dy.npy'),
            np.stack([dy.numpy() for dx, dy in raw_flows]))
    np.save(os.path.join(out_dir, 'rel_flows_dx.npy'),
            np.stack([dx.numpy() for dx, dy in rel_flows]))
    np.save(os.path.join(out_dir, 'rel_flows_dy.npy'),
            np.stack([dy.numpy() for dx, dy in rel_flows]))

    print(f"      Saved: raw flows, relative flows, masks, trajectory, HSV viz, .npy arrays")
    print(f"      Files: {sorted(os.listdir(out_dir))}")


# ── Bridge v4 ─────────────────────────────────────────────────────────────
def flow_to_warped_noise_v4(flow_frames, flow_dir, noise_mix=0.35):
    """
    Convert FOFPred flow frames into GWTF-compatible warped latent noise.

    The key integration constraint from the design doc is that GWTF expects
    frame-to-frame flow for sequential warping, not independent warps from
    frame 0 to every target frame. We still save diagnostics for inspection.
    """
    print("\n[Bridge v4] Extracting relative object flow...")

    flow_frames = flow_frames.float().cpu()
    n_flow_frames = flow_frames.shape[0]
    flow_H = flow_frames.shape[2]
    flow_W = flow_frames.shape[3]

    # ── Decode flows and subtract background ─────────────────────────────
    raw_flows = []
    rel_flows = []
    masks     = []

    for i in range(n_flow_frames):
        flow_rgb = flow_frames[i].unsqueeze(0)
        flow_cart = flow_utils.flow_hsv_to_cart(flow_rgb, mag_norm=32.0)[0]
        dx, dy = flow_cart[0], flow_cart[1]
        raw_flows.append((dx.clone(), dy.clone()))

        # Background estimation from border pixels
        border_h, border_w = flow_H // 5, flow_W // 5
        bg_dx = torch.cat([
            dx[:border_h, :].flatten(), dx[-border_h:, :].flatten(),
            dx[:, :border_w].flatten(), dx[:, -border_w:].flatten(),
        ]).median()
        bg_dy = torch.cat([
            dy[:border_h, :].flatten(), dy[-border_h:, :].flatten(),
            dy[:, :border_w].flatten(), dy[:, -border_w:].flatten(),
        ]).median()

        # Relative flow
        rel_dx = dx - bg_dx
        rel_dy = dy - bg_dy

        # Spatial mask is saved only for diagnostics.
        rel_mag = torch.sqrt(rel_dx**2 + rel_dy**2)
        mask = (rel_mag > 1.5).float()
        mask_np = cv2.GaussianBlur(mask.numpy().astype(np.float32), (7, 7), 2.0)
        mask = torch.from_numpy(mask_np)

        rel_flows.append((rel_dx, rel_dy))
        masks.append(mask)

        active_pct = mask.mean().item() * 100
        print(f"      Flow {i}: bg=({bg_dx:.1f},{bg_dy:.1f}) "
              f"rel_dx=[{rel_dx.min():.1f},{rel_dx.max():.1f}] "
              f"mask_active={active_pct:.1f}%")

    # ── Build 48 frame-to-frame flows and 49 cumulative diagnostics ──────
    zero = (torch.zeros(flow_H, flow_W), torch.zeros(flow_H, flow_W))
    step_flows_48 = []
    step_masks_48 = []
    for step in range(48):
        if n_flow_frames == 1:
            dx_step, dy_step = rel_flows[0]
            m_step = masks[0]
        else:
            t = step / 47.0 * (n_flow_frames - 1)
            lo = int(t)
            hi = min(lo + 1, n_flow_frames - 1)
            a = t - lo
            dx_step = rel_flows[lo][0] * (1 - a) + rel_flows[hi][0] * a
            dy_step = rel_flows[lo][1] * (1 - a) + rel_flows[hi][1] * a
            m_step = masks[lo] * (1 - a) + masks[hi] * a

        step_flows_48.append((dx_step, dy_step))
        step_masks_48.append(m_step)

    cumul_49 = [zero]
    for step in range(48):
        dx_prev, dy_prev = cumul_49[-1]
        dx_step, dy_step = step_flows_48[step]
        cumul_49.append((dx_prev + dx_step, dy_prev + dy_step))

    # ── Save all flows for inspection ─────────────────────────────────────
    save_flows(raw_flows, rel_flows, masks, cumul_49, flow_H, flow_W, flow_dir)

    # ── Sequential GWTF-style noise warping ───────────────────────────────
    # Warp the current noise by each consecutive step flow. This preserves
    # the temporal correlation GWTF was trained to consume.
    scale_x = 720 / flow_W
    scale_y = 480 / flow_H

    curr_noise = torch.randn(C, 480, 720)
    noise_seq_49 = [curr_noise.clone()]

    for dx_step, dy_step in step_flows_48:
        dx_vid = F.interpolate(
            dx_step.unsqueeze(0).unsqueeze(0),
            size=(480, 720), mode='bilinear', align_corners=False
        ).squeeze() * scale_x

        dy_vid = F.interpolate(
            dy_step.unsqueeze(0).unsqueeze(0),
            size=(480, 720), mode='bilinear', align_corners=False
        ).squeeze() * scale_y

        curr_noise = nw.warp_noise(curr_noise, dx_vid, dy_vid)
        noise_seq_49.append(curr_noise.clone())

    noise_49 = torch.stack(noise_seq_49)  # [49, 16, 480, 720]

    # ── Spatially downsample 480x720 → 60x90 ─────────────────────────────
    noise_49_flat = noise_49.view(49 * C, 1, 480, 720)
    noise_49_lat  = F.avg_pool2d(noise_49_flat, kernel_size=8, stride=8) * 8.0
    noise_49_lat  = noise_49_lat.view(49, C, H_LAT, W_LAT)

    # ── Temporally downsample 49 → 13 ────────────────────────────────────
    # Sample the latent timesteps directly instead of averaging them away.
    indices = torch.linspace(0, 48, 13).long()
    noise_13 = noise_49_lat[indices].unsqueeze(0)
    noise_13 = noise_13.to(device=GWTF_DEVICE, dtype=DTYPE)

    # Match the earlier GWTF-style degradation level to keep the warped
    # structure strong enough to steer motion.
    noise_13 = nw.mix_new_noise(noise_13, noise_mix)

    assert noise_13.shape == (B, F_LAT, C, H_LAT, W_LAT), \
        f"Shape mismatch: {noise_13.shape}"
    print(f"      Warped noise shape: {noise_13.shape} ✓")
    return noise_13


# ── GWTF inference ────────────────────────────────────────────────────────
def run_gwtf(
    pipe,
    image,
    prompt,
    warped_noise,
    output_path,
    seed=42,
    gwtf_steps=50,
    gwtf_guidance=6.5,
):
    print("\n[Stage 2] Running GWTF video generation...")
    image_pil = rp.as_pil_image(rp.as_rgb_image(image))
    video = pipe(
        prompt=prompt, image=image_pil,
        num_inference_steps=gwtf_steps,
        latents=warped_noise,
        guidance_scale=gwtf_guidance,
        generator=torch.Generator(device="cuda").manual_seed(seed)
    ).frames[0]
    export_to_video(video, output_path, fps=8)
    print(f"\n✓ Done! Video saved to: {output_path}")



# ── Main ──────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="FOFPred + GWTF Pipeline v4")
    parser.add_argument("--image",    required=True)
    parser.add_argument("--prompt",   required=True)
    parser.add_argument("--output",   default="result_v4.mp4")
    parser.add_argument("--flow_dir", default="generated_flows")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fofpred_steps", type=int, default=28)
    parser.add_argument("--fofpred_text_guidance", type=float, default=5.5)
    parser.add_argument("--fofpred_image_guidance", type=float, default=2.2)
    parser.add_argument("--noise_mix", type=float, default=0.35)
    parser.add_argument("--gwtf_steps", type=int, default=1)
    parser.add_argument("--gwtf_guidance", type=float, default=6.5)
    args = parser.parse_args()

    flow_dir = os.path.join(BASE, args.flow_dir)

    print("=" * 60)
    print("  FOFPred + GWTF Pipeline v4")
    print("  Quality preset: stronger denoising + tighter guidance")
    print("                  + lower bridge noise mixing")
    print("=" * 60)
    print(f"  Image    : {args.image}")
    print(f"  Prompt   : {args.prompt}")
    print(f"  Output   : {args.output}")
    print(f"  Flow dir : {flow_dir}")
    print(f"  Seed     : {args.seed}")
    print(f"  FOF steps/text/image guidance: {args.fofpred_steps} / "
          f"{args.fofpred_text_guidance} / {args.fofpred_image_guidance}")
    print(f"  Bridge noise_mix: {args.noise_mix}")
    print(f"  GWTF steps/guidance: {args.gwtf_steps} / {args.gwtf_guidance}")
    print("=" * 60)

    image        = Image.open(args.image).convert("RGB")
    fofpred_pipe = load_fofpred()
    gwtf_pipe    = load_gwtf()

    flow_frames = run_fofpred(
        fofpred_pipe,
        image,
        args.prompt,
        seed=args.seed,
        fofpred_steps=args.fofpred_steps,
        fofpred_text_guidance=args.fofpred_text_guidance,
        fofpred_image_guidance=args.fofpred_image_guidance,
    )

    del fofpred_pipe
    torch.cuda.empty_cache()
    print("      FOFPred unloaded.")

    warped_noise = flow_to_warped_noise_v4(
        flow_frames,
        flow_dir,
        noise_mix=args.noise_mix,
    )
    
    
    run_gwtf(
        gwtf_pipe,
        image,
        args.prompt,
        warped_noise,
        args.output,
        seed=args.seed,
        gwtf_steps=args.gwtf_steps,
        gwtf_guidance=args.gwtf_guidance,
    )

    print(f"\n  Flow visualizations saved to: {flow_dir}/")
    print(f"  Files: {sorted(os.listdir(flow_dir))}")


if __name__ == "__main__":
    main()