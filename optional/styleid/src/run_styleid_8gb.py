import argparse
import gc
import json
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from diffusers.models.attention_processor import AttnProcessor
from PIL import Image
from torchvision.transforms import CenterCrop
from tqdm import tqdm


def load_img_512(path: Path) -> Image.Image:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        cropped = CenterCrop(min(w, h))(rgb)
        return cropped.resize((512, 512), resample=Image.Resampling.LANCZOS)


def pil_to_sd_tensor(pil_img: Image.Image, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    arr = np.asarray(pil_img, dtype=np.float32) / 127.5 - 1.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return t.to(device=device, dtype=dtype)


def sd_tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    t = (tensor / 2.0 + 0.5).clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).float().cpu().numpy()
    arr = np.clip(np.rint(t * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def get_unet_attn_layers(unet) -> List[Any]:
    attn_layers = []
    for idx in range(12):
        up_block_idx = idx // 3
        layer_idx = idx % 3
        if up_block_idx > 0:
            attn_layers.append(unet.up_blocks[up_block_idx].attentions[layer_idx])
        else:
            attn_layers.append(None)
    return attn_layers


def attention_op(
    attn,
    hidden_states: torch.Tensor,
    query: Optional[torch.Tensor] = None,
    key: Optional[torch.Tensor] = None,
    value: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    residual = hidden_states
    input_ndim = hidden_states.ndim
    if input_ndim == 4:
        b, c, h, w = hidden_states.shape
        hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)

    batch_size, sequence_length, _ = hidden_states.shape
    attention_mask = attn.prepare_attention_mask(None, sequence_length, batch_size)

    if attn.group_norm is not None:
        hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

    if query is None:
        query = attn.to_q(hidden_states)
        query = attn.head_to_batch_dim(query)

    if key is None:
        key = attn.to_k(hidden_states)
        key = attn.head_to_batch_dim(key)
    if value is None:
        value = attn.to_v(hidden_states)
        value = attn.head_to_batch_dim(value)

    if key.shape[0] != query.shape[0]:
        key, value = key[: query.shape[0]], value[: query.shape[0]]

    q_scaled = query * temperature
    attention_probs = attn.get_attention_scores(q_scaled, key, attention_mask)
    hidden_states = torch.bmm(attention_probs, value)
    hidden_states = attn.batch_to_head_dim(hidden_states)

    hidden_states = attn.to_out[0](hidden_states)
    hidden_states = attn.to_out[1](hidden_states)

    if input_ndim == 4:
        hidden_states = hidden_states.transpose(-1, -2).reshape(b, c, h, w)

    if attn.residual_connection:
        hidden_states = hidden_states + residual

    hidden_states = hidden_states / attn.rescale_output_factor
    return query, key, value, hidden_states


class StyleIDModule:
    def __init__(
        self,
        unet,
        vae,
        text_encoder,
        tokenizer,
        scheduler,
        device: torch.device,
        dtype: torch.dtype,
        injection_layers: Tuple[int, ...] = (7, 8, 9, 10, 11),
        gamma: float = 0.75,
        tau: float = 1.5,
    ) -> None:
        self.unet = unet
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.scheduler = scheduler
        self.device = device
        self.dtype = dtype
        self.injection_layers = list(injection_layers)
        self.gamma = gamma
        self.tau = tau

        self.cur_t: Optional[int] = None
        self.trigger_get_qkv = False
        self.trigger_modify_qkv = False
        self.attn_features: Dict[str, Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        self.attn_features_modify: Dict[str, Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}

        attn_layers = get_unet_attn_layers(unet)
        for i in self.injection_layers:
            name = f"layer{i}_attn"
            self.attn_features[name] = {}
            attn_mod = attn_layers[i].transformer_blocks[0].attn1
            attn_mod.register_forward_hook(self._make_get_hook(name))
            attn_mod.register_forward_hook(self._make_modify_hook(name))

        with torch.no_grad():
            uncond_input = tokenizer(
                [""],
                padding="max_length",
                max_length=tokenizer.model_max_length,
                return_tensors="pt",
            )
            self.uncond_emb = text_encoder(uncond_input.input_ids.to(device))[0].to(
                device=device, dtype=dtype
            )

    def _make_get_hook(self, name: str):
        def hook(model, inp, out):
            if self.trigger_get_qkv:
                q, k, v, _ = attention_op(model, inp[0])
                # Offload to CPU to fit comfortably inside 8 GB VRAM
                self.attn_features[name][int(self.cur_t)] = (
                    q.detach().cpu(),
                    k.detach().cpu(),
                    v.detach().cpu(),
                )

        return hook

    def _make_modify_hook(self, name: str):
        def hook(model, inp, out):
            if self.trigger_modify_qkv:
                q_cs, _, _, _ = attention_op(model, inp[0])
                q_c, k_s, v_s = self.attn_features_modify[name][int(self.cur_t)]
                q_c = q_c.to(device=q_cs.device, dtype=q_cs.dtype)
                k_s = k_s.to(device=q_cs.device, dtype=q_cs.dtype)
                v_s = v_s.to(device=q_cs.device, dtype=q_cs.dtype)

                q_hat = q_c * self.gamma + q_cs * (1.0 - self.gamma)
                _, _, _, modified_out = attention_op(
                    model, inp[0], query=q_hat, key=k_s, value=v_s, temperature=self.tau
                )
                return modified_out

        return hook

    @torch.no_grad()
    def encode_and_invert(self, pil_img: Image.Image) -> Dict[str, Any]:
        for k in self.attn_features:
            self.attn_features[k] = {}
        self.trigger_get_qkv = True
        self.trigger_modify_qkv = False

        x = pil_to_sd_tensor(pil_img, self.device, self.dtype)
        latents = 0.18215 * self.vae.encode(x).latent_dist.mode()

        timesteps = list(reversed(self.scheduler.timesteps))
        num_steps = len(timesteps)
        cur_latent = latents.clone()

        for i in range(num_steps):
            t = timesteps[i]
            self.cur_t = int(t.item())
            noise_pred = self.unet(
                cur_latent, t.to(self.device), encoder_hidden_states=self.uncond_emb
            ).sample

            current_t = max(0, int(t.item()) - (1000 // num_steps))
            next_t = int(t.item())
            alpha_t = self.scheduler.alphas_cumprod[current_t].to(device=self.device, dtype=self.dtype)
            alpha_t_next = self.scheduler.alphas_cumprod[next_t].to(device=self.device, dtype=self.dtype)

            cur_latent = (
                (cur_latent - (1.0 - alpha_t).sqrt() * noise_pred)
                * (alpha_t_next.sqrt() / alpha_t.sqrt())
                + (1.0 - alpha_t_next).sqrt() * noise_pred
            )

        self.trigger_get_qkv = False
        feats_copy = {
            lname: {ts: tensors for ts, tensors in tmap.items()}
            for lname, tmap in self.attn_features.items()
        }
        cache_bytes = sum(
            ten.numel() * ten.element_size()
            for tmap in feats_copy.values()
            for tup in tmap.values()
            for ten in tup
        )
        return {
            "latent": cur_latent.detach().cpu(),
            "features": feats_copy,
            "cache_mib": round(cache_bytes / (1024.0**2), 2),
        }

    @torch.no_grad()
    def stylize(
        self,
        cnt_inv: Dict[str, Any],
        sty_inv: Dict[str, Any],
        gamma: float,
        tau: float,
    ) -> Image.Image:
        self.gamma = gamma
        self.tau = tau
        for lname in sty_inv["features"]:
            self.attn_features_modify[lname] = {}
            for t in self.scheduler.timesteps:
                ti = int(t.item())
                self.attn_features_modify[lname][ti] = (
                    cnt_inv["features"][lname][ti][0],  # Q_c
                    sty_inv["features"][lname][ti][1],  # K_s
                    sty_inv["features"][lname][ti][2],  # V_s
                )

        self.trigger_get_qkv = False
        self.trigger_modify_qkv = True

        c_lat = cnt_inv["latent"].to(device=self.device, dtype=self.dtype)
        s_lat = sty_inv["latent"].to(device=self.device, dtype=self.dtype)
        latent_cs = (
            (c_lat - c_lat.mean(dim=(2, 3), keepdim=True))
            / (c_lat.std(dim=(2, 3), keepdim=True) + 1e-4)
            * s_lat.std(dim=(2, 3), keepdim=True)
            + s_lat.mean(dim=(2, 3), keepdim=True)
        )

        cur_latent = latent_cs
        for t in self.scheduler.timesteps:
            self.cur_t = int(t.item())
            noise_pred = self.unet(
                cur_latent, t.to(self.device), encoder_hidden_states=self.uncond_emb
            ).sample
            cur_latent = self.scheduler.step(noise_pred, t, cur_latent).prev_sample

        self.trigger_modify_qkv = False
        self.attn_features_modify.clear()

        decoded = self.vae.decode(cur_latent / 0.18215).sample
        return sd_tensor_to_pil(decoded)


def main() -> None:
    p = argparse.ArgumentParser(description="8GB-adapted StyleID (SD 1.4 fp16, 50 DDIM steps)")
    p.add_argument("--ddim_steps", type=int, default=50)
    p.add_argument("--gamma", type=float, default=0.75)
    p.add_argument("--T", type=float, default=1.5)
    p.add_argument("--skip_50", action="store_true")
    args = p.parse_args()

    styleid_root = Path(__file__).resolve().parent.parent
    project_root = styleid_root.parent.parent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    local_sd_dir = styleid_root / "cache" / "sd-v1-4"
    model_id = str(local_sd_dir) if local_sd_dir.exists() else "CompVis/stable-diffusion-v1-4"
    print(f"Loading CompVis/stable-diffusion-v1-4 from {model_id} (dtype={dtype})...")
    t_load0 = time.perf_counter()
    load_kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "safety_checker": None,
        "feature_extractor": None,
    }
    if not local_sd_dir.exists():
        load_kwargs["revision"] = "fp16"
    pipe = StableDiffusionPipeline.from_pretrained(model_id, **load_kwargs)
    vae = pipe.vae.to(device).eval()
    text_encoder = pipe.text_encoder.to(device).eval()
    tokenizer = pipe.tokenizer
    unet = pipe.unet.to(device).eval()
    unet.set_attn_processor(AttnProcessor())
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    sched_kwargs: Dict[str, Any] = {"subfolder": "scheduler", "torch_dtype": dtype}
    if not local_sd_dir.exists():
        sched_kwargs["revision"] = "fp16"
    scheduler = DDIMScheduler.from_pretrained(model_id, **sched_kwargs)
    scheduler.set_timesteps(args.ddim_steps)
    model_load_sec = time.perf_counter() - t_load0

    import diffusers
    import transformers

    env_info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "model_id": "CompVis/stable-diffusion-v1-4",
        "revision": "fp16-cast" if local_sd_dir.exists() else "fp16",
        "dtype": str(dtype),
        "native_resolution": [512, 512],
        "ddim_steps": args.ddim_steps,
        "injection_layers": [7, 8, 9, 10, 11],
        "cpu_offload_qkv_cache": True,
        "model_load_sec": round(model_load_sec, 2),
    }
    (styleid_root / "env_styleid.json").write_text(
        json.dumps(env_info, indent=2), encoding="utf-8"
    )

    module = StyleIDModule(
        unet=unet,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        scheduler=scheduler,
        device=device,
        dtype=dtype,
        gamma=args.gamma,
        tau=args.T,
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    # 1. Core course pairs: C1-S1, C1-S2, C1-S3 (plus gamma=0.30 on C1-S1)
    core_dir = styleid_root / "results" / "core_pairs"
    core_in_dir = core_dir / "inputs_512"
    core_out_dir = core_dir / "stylized"
    core_in_dir.mkdir(parents=True, exist_ok=True)
    core_out_dir.mkdir(parents=True, exist_ok=True)

    c1_pil = load_img_512(project_root / "data" / "raw" / "c1_content.jpg")
    c1_pil.save(core_in_dir / "c1_512.png")
    t0 = time.perf_counter()
    c1_inv = module.encode_and_invert(c1_pil)
    c1_inv_sec = time.perf_counter() - t0
    print(f"Inverted C1 in {c1_inv_sec:.2f}s (cache={c1_inv['cache_mib']} MiB)")

    core_styles = [
        ("s1", project_root / "data" / "raw" / "s1_hokusai_24645.jpg"),
        ("s2", project_root / "data" / "raw" / "s2_seurat_27992.jpg"),
        ("s3", project_root / "data" / "raw" / "s3_vangogh_28560.jpg"),
    ]
    core_records = []
    for skey, spath in core_styles:
        s_pil = load_img_512(spath)
        s_pil.save(core_in_dir / f"{skey}_512.png")
        t0 = time.perf_counter()
        s_inv = module.encode_and_invert(s_pil)
        s_inv_sec = time.perf_counter() - t0

        t0 = time.perf_counter()
        out_pil = module.stylize(c1_inv, s_inv, gamma=args.gamma, tau=args.T)
        samp_sec = time.perf_counter() - t0
        out_path = core_out_dir / f"c1_{skey}_g{int(round(args.gamma*100))}.png"
        out_pil.save(out_path)
        core_records.append(
            {
                "pair_id": f"c1_{skey}",
                "gamma": args.gamma,
                "T": args.T,
                "content_inv_sec": round(c1_inv_sec, 2),
                "style_inv_sec": round(s_inv_sec, 2),
                "sample_sec": round(samp_sec, 2),
                "cache_mib_per_image": s_inv["cache_mib"],
                "stylized_path": str(out_path.relative_to(project_root).as_posix()),
            }
        )
        print(f"  Core c1_{skey} (gamma={args.gamma}): inv={s_inv_sec:.2f}s, sample={samp_sec:.2f}s")

        if skey == "s1":
            t0 = time.perf_counter()
            out_high = module.stylize(c1_inv, s_inv, gamma=0.30, tau=args.T)
            samp_h_sec = time.perf_counter() - t0
            out_h_path = core_out_dir / "c1_s1_g30.png"
            out_high.save(out_h_path)
            core_records.append(
                {
                    "pair_id": "c1_s1_high_style",
                    "gamma": 0.30,
                    "T": args.T,
                    "content_inv_sec": round(c1_inv_sec, 2),
                    "style_inv_sec": round(s_inv_sec, 2),
                    "sample_sec": round(samp_h_sec, 2),
                    "cache_mib_per_image": s_inv["cache_mib"],
                    "stylized_path": str(out_h_path.relative_to(project_root).as_posix()),
                }
            )
            print(f"  Core c1_s1 (gamma=0.30): sample={samp_h_sec:.2f}s")

    # 2. 10x5 = 50 MS-COCO x WikiArt pairs
    batch_summary: Dict[str, Any] = {}
    if not args.skip_50:
        manifest = json.loads(
            (project_root / "data" / "coco_wikiart" / "manifest_10x5.json").read_text(encoding="utf-8")
        )
        cw_dir = styleid_root / "results" / "coco_wikiart_50"
        cw_c_dir = cw_dir / "inputs_512_content"
        cw_s_dir = cw_dir / "inputs_512_style"
        cw_out_dir = cw_dir / "images"
        cw_c_dir.mkdir(parents=True, exist_ok=True)
        cw_s_dir.mkdir(parents=True, exist_ok=True)
        cw_out_dir.mkdir(parents=True, exist_ok=True)

        c_invs = []
        inv_times = []
        cache_sizes = []
        for idx, c_rec in enumerate(manifest["content"], start=1):
            cpil = load_img_512(project_root / c_rec["local_raw_path"])
            cpil.save(cw_c_dir / f"c{idx:02d}.png")
            t0 = time.perf_counter()
            inv = module.encode_and_invert(cpil)
            inv_times.append(time.perf_counter() - t0)
            cache_sizes.append(inv["cache_mib"])
            c_invs.append((idx, c_rec["key"], inv))
            print(f"  Inverted COCO {idx:02d}/10 in {inv_times[-1]:.2f}s")

        s_invs = []
        for jdx, s_rec in enumerate(manifest["style"], start=1):
            spil = load_img_512(project_root / s_rec["local_raw_path"])
            spil.save(cw_s_dir / f"s{jdx:02d}.png")
            t0 = time.perf_counter()
            inv = module.encode_and_invert(spil)
            inv_times.append(time.perf_counter() - t0)
            cache_sizes.append(inv["cache_mib"])
            s_invs.append((jdx, s_rec["key"], inv))
            print(f"  Inverted WikiArt {jdx:02d}/05 in {inv_times[-1]:.2f}s")

        samp_times = []
        cw_records = []
        for c_idx, c_key, c_inv in c_invs:
            for s_idx, s_key, s_inv in s_invs:
                pid = f"c{c_idx:02d}_s{s_idx:02d}"
                t0 = time.perf_counter()
                out_pil = module.stylize(c_inv, s_inv, gamma=args.gamma, tau=args.T)
                dt = time.perf_counter() - t0
                samp_times.append(dt)
                out_path = cw_out_dir / f"{pid}.png"
                out_pil.save(out_path)
                cw_records.append(
                    {
                        "pair_id": pid,
                        "content_key": c_key,
                        "style_key": s_key,
                        "sample_sec": round(dt, 2),
                        "stylized_path": str(out_path.relative_to(project_root).as_posix()),
                    }
                )
        batch_summary = {
            "num_pairs": len(cw_records),
            "mean_inversion_sec": round(float(np.mean(inv_times)), 2),
            "mean_sample_sec": round(float(np.mean(samp_times)), 2),
            "total_inversion_sec": round(float(np.sum(inv_times)), 2),
            "total_sample_sec": round(float(np.sum(samp_times)), 2),
            "mean_cache_mib_per_image": round(float(np.mean(cache_sizes)), 2),
            "pairs": cw_records,
        }

    peak_alloc_mib = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
        if device.type == "cuda"
        else 0.0
    )
    peak_reserved_mib = (
        float(torch.cuda.max_memory_reserved(device) / (1024.0**2))
        if device.type == "cuda"
        else 0.0
    )

    run_report = {
        "env": env_info,
        "peak_memory_allocated_mib": round(peak_alloc_mib, 2),
        "peak_memory_reserved_mib": round(peak_reserved_mib, 2),
        "core_pairs": core_records,
        "coco_wikiart_50": batch_summary,
    }
    (styleid_root / "results" / "styleid_run_summary.json").write_text(
        json.dumps(run_report, indent=2), encoding="utf-8"
    )
    print(
        f"\nStyleID complete! Peak VRAM allocated={peak_alloc_mib:.2f} MiB, "
        f"reserved={peak_reserved_mib:.2f} MiB"
    )


if __name__ == "__main__":
    main()
