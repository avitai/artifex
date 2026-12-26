r"""Generate reference golden values from pinned ``diffusers`` and ``k-diffusion`` checkouts.

Run in an isolated environment with PyTorch and the reference repositories installed or
passed via ``--diffusers-repo`` and ``--k-diffusion-repo``::

    uv run --no-project --python 3.12 \
      --index https://download.pytorch.org/whl/cpu \
      --default-index https://pypi.org/simple \
      --index-strategy unsafe-best-match \
      --with "torch<3" --with "torchvision<1" --with numpy --with scipy \
      --with tqdm --with safetensors --with huggingface-hub --with packaging \
      --with requests --with Pillow --with torchsde --with torchdiffeq \
      python scripts/generate_diffusion_sampler_goldens.py \
        --diffusers-repo /path/to/diffusers \
        --k-diffusion-repo /path/to/k-diffusion \
        --output tests/artifex/generative_models/core/sampling/fixtures/goldens.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import subprocess
import sys
import types
from pathlib import Path
from typing import Any


X0_SEED_VALUES = [
    [-0.75, 0.42, 1.18, -1.31],
    [0.63, -0.94, 0.27, 0.88],
]
MODEL_OUT_VALUES = [
    [0.21, -0.58, 0.74, -0.19],
    [-0.44, 0.83, -0.32, 0.65],
]


def _git_rev_parse(repo_path: Path) -> str:
    """Return the full git commit SHA of a local reference repository."""
    return subprocess.check_output(
        ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def _load_reference_modules(
    diffusers_repo: Path,
    k_diffusion_repo: Path,
) -> tuple[Any, Any, Any, Any]:
    """Import ``torch``, ``diffusers.schedulers``, ``k_diffusion.sampling``, and ``external``."""
    sys.path.insert(0, str(diffusers_repo / "src"))
    pkg = types.ModuleType("k_diffusion")
    pkg.__path__ = [str(k_diffusion_repo / "k_diffusion")]
    sys.modules["k_diffusion"] = pkg

    torch = importlib.import_module("torch")
    schedulers = importlib.import_module("diffusers.schedulers")
    k_sampling = importlib.import_module("k_diffusion.sampling")
    k_external = importlib.import_module("k_diffusion.external")
    return torch, schedulers, k_sampling, k_external


def _discrete_model_fn(torch: Any, xt: Any, t_int: int) -> Any:
    """Deterministic nonlinear discrete-time test model identical in PyTorch and JAX."""
    return 0.35 * torch.sin(xt) + 0.15 * xt - 0.002 * float(t_int)


def _sigma_denoiser_fn(torch: Any, x: Any, sigma: Any) -> Any:
    """Deterministic nonlinear sigma-space denoiser identical in PyTorch and JAX."""
    s = sigma.reshape((-1,) + (1,) * (x.ndim - 1))
    return x / (1.0 + s * s) + 0.2 * torch.tanh(x) / (1.0 + s)


def _collect_ddpm_goldens(torch: Any, schedulers: Any) -> dict[str, Any]:
    """Generate DDPMScheduler single-step means and posterior standard deviations."""
    x_init = torch.tensor(X0_SEED_VALUES, dtype=torch.float32)
    out = torch.tensor(MODEL_OUT_VALUES, dtype=torch.float32)

    cases: list[dict[str, Any]] = []
    for pred_type in ("epsilon", "sample", "v_prediction"):
        for var_type in ("fixed_small", "fixed_large"):
            sched = schedulers.DDPMScheduler(
                num_train_timesteps=100,
                beta_start=1e-4,
                beta_end=2e-2,
                beta_schedule="linear",
                variance_type=var_type,
                clip_sample=False,
                prediction_type=pred_type,
            )
            for num_steps, t_val in ((100, 50), (100, 1), (100, 0), (10, 90), (10, 50)):
                sched.set_timesteps(num_steps)
                g1 = torch.Generator().manual_seed(17)
                g2 = torch.Generator().manual_seed(29)
                z1 = torch.randn(x_init.shape, generator=torch.Generator().manual_seed(17))
                z2 = torch.randn(x_init.shape, generator=torch.Generator().manual_seed(29))
                s1 = sched.step(out, t_val, x_init, generator=g1).prev_sample
                s2 = sched.step(out, t_val, x_init, generator=g2).prev_sample
                if t_val > 0:
                    std_val = float(((s1 - s2) / (z1 - z2))[0, 0].item())
                    mean = s1 - std_val * z1
                else:
                    std_val = 0.0
                    mean = s1
                cases.append(
                    {
                        "prediction_type": pred_type,
                        "variance_type": var_type,
                        "num_steps": num_steps,
                        "timestep": t_val,
                        "prev_timestep": int(sched.previous_timestep(t_val)),
                        "mean": mean.tolist(),
                        "std_scalar": std_val,
                    }
                )
    return {"cases": cases}


def _collect_ddim_goldens(torch: Any, schedulers: Any) -> dict[str, Any]:
    """Generate DDIMScheduler multi-step trajectories, stochastic eta=1 steps, and zero-SNR."""
    x_init = torch.tensor(X0_SEED_VALUES, dtype=torch.float32)
    out = torch.tensor(MODEL_OUT_VALUES, dtype=torch.float32)
    zeros = torch.zeros_like(x_init)
    ones = torch.ones_like(x_init)

    trajectories: list[dict[str, Any]] = []
    # Use leading and trailing spacings where diffusers' prev_timestep = t - T // N matches
    # the actual next grid entry times[i + 1] (diffusers DDIMScheduler hardcodes T // N even
    # under linspace where consecutive entries differ by round((T - 1) / (N - 1))).
    for spacing in ("leading", "trailing"):
        for pred_type in ("epsilon", "sample", "v_prediction"):
            sched = schedulers.DDIMScheduler(
                num_train_timesteps=100,
                beta_start=1e-4,
                beta_end=2e-2,
                beta_schedule="linear",
                clip_sample=False,
                set_alpha_to_one=True,
                steps_offset=0,
                timestep_spacing=spacing,
                prediction_type=pred_type,
            )
            sched.set_timesteps(10)
            x = x_init.clone()
            for t in sched.timesteps:
                t_int = int(t.item())
                x = sched.step(_discrete_model_fn(torch, x, t_int), t, x, eta=0.0).prev_sample
            trajectories.append(
                {
                    "spacing": spacing,
                    "prediction_type": pred_type,
                    "timesteps": [int(v) for v in sched.timesteps.tolist()],
                    "final_x": x.tolist(),
                }
            )

    sched_zsnr = schedulers.DDIMScheduler(
        num_train_timesteps=100,
        beta_start=1e-4,
        beta_end=2e-2,
        beta_schedule="linear",
        clip_sample=False,
        set_alpha_to_one=True,
        steps_offset=0,
        timestep_spacing="trailing",
        prediction_type="v_prediction",
        rescale_betas_zero_snr=True,
    )
    sched_zsnr.set_timesteps(10)
    x_z = x_init.clone()
    for t in sched_zsnr.timesteps:
        t_int = int(t.item())
        x_z = sched_zsnr.step(_discrete_model_fn(torch, x_z, t_int), t, x_z, eta=0.0).prev_sample

    sched_stoch = schedulers.DDIMScheduler(
        num_train_timesteps=100,
        beta_start=1e-4,
        beta_end=2e-2,
        beta_schedule="linear",
        clip_sample=False,
        set_alpha_to_one=True,
        steps_offset=0,
        timestep_spacing="leading",
        prediction_type="epsilon",
    )
    sched_stoch.set_timesteps(10)
    stochastic_steps = []
    for t_val in (90, 50, 0):
        mean = sched_stoch.step(out, t_val, x_init, eta=1.0, variance_noise=zeros).prev_sample
        plus_one = sched_stoch.step(out, t_val, x_init, eta=1.0, variance_noise=ones).prev_sample
        stochastic_steps.append(
            {
                "timestep": t_val,
                "mean": mean.tolist(),
                "sigma_t": float((plus_one - mean)[0, 0].item()),
            }
        )

    return {
        "trajectories": trajectories,
        "zero_snr_trailing_v": {
            "timesteps": [int(v) for v in sched_zsnr.timesteps.tolist()],
            "final_x": x_z.tolist(),
        },
        "stochastic_eta_1_leading": stochastic_steps,
    }


def _collect_dpm_solver_goldens(torch: Any, schedulers: Any) -> dict[str, Any]:
    """Generate DPMSolverMultistepScheduler (DPM-Solver++ 2M) multi-step trajectories.

    Uses ``timestep_spacing="trailing"`` where ``DPMSolverMultistepScheduler`` produces
    the exact Lin et al. (2024) trailing grid matching :class:`DiscreteTimeSchedule`.
    """
    x_init = torch.tensor(X0_SEED_VALUES, dtype=torch.float32)
    trajectories: list[dict[str, Any]] = []
    for pred_type in ("epsilon", "sample", "v_prediction"):
        sched = schedulers.DPMSolverMultistepScheduler(
            num_train_timesteps=100,
            beta_start=1e-4,
            beta_end=2e-2,
            beta_schedule="linear",
            algorithm_type="dpmsolver++",
            solver_order=2,
            lower_order_final=True,
            thresholding=False,
            timestep_spacing="trailing",
            final_sigmas_type="zero",
            prediction_type=pred_type,
        )
        sched.set_timesteps(10)
        x = x_init.clone()
        for t in sched.timesteps:
            t_int = int(t.item())
            x = sched.step(_discrete_model_fn(torch, x, t_int), t, x).prev_sample
        trajectories.append(
            {
                "prediction_type": pred_type,
                "timesteps": [int(v) for v in sched.timesteps.tolist()],
                "final_x": x.tolist(),
            }
        )
    return {"trajectories": trajectories}


def _collect_k_diffusion_goldens(torch: Any, k_sampling: Any, k_external: Any) -> dict[str, Any]:
    """Generate k-diffusion Karras sigmas, VDenoiser, Euler, Heun, Ancestral, and DPM++ 2M."""
    x_init = torch.tensor(X0_SEED_VALUES, dtype=torch.float32)
    out = torch.tensor(MODEL_OUT_VALUES, dtype=torch.float32)
    sigmas = k_sampling.get_sigmas_karras(8, 0.002, 80.0, rho=7.0, device="cpu")

    def model(x: Any, sigma: Any) -> Any:
        return _sigma_denoiser_fn(torch, x, sigma)

    euler_out = k_sampling.sample_euler(model, x_init.clone(), sigmas, s_churn=0.0, disable=True)
    heun_out = k_sampling.sample_heun(model, x_init.clone(), sigmas, s_churn=0.0, disable=True)
    dpmpp_2m_out = k_sampling.sample_dpmpp_2m(model, x_init.clone(), sigmas, disable=True)

    euler_churn_zero_noise = k_sampling.sample_euler(
        model,
        x_init.clone(),
        sigmas,
        s_churn=4.0,
        s_tmin=0.05,
        s_tmax=50.0,
        s_noise=0.0,
        disable=True,
    )
    ancestral_zero_noise = k_sampling.sample_euler_ancestral(
        model,
        x_init.clone(),
        sigmas,
        eta=1.0,
        s_noise=0.0,
        disable=True,
    )
    ancestral_steps = []
    for idx in range(len(sigmas) - 1):
        s_down, s_up = k_sampling.get_ancestral_step(sigmas[idx], sigmas[idx + 1], eta=1.0)
        ancestral_steps.append(
            {
                "sigma": float(sigmas[idx].item()),
                "sigma_next": float(sigmas[idx + 1].item()),
                "sigma_down": float(s_down.item()),
                "sigma_up": float(s_up.item()),
            }
        )

    v_denoiser = k_external.VDenoiser(inner_model=lambda x_in, t: out)
    v_cases = []
    for sigma_val in (0.05, 0.5, 2.0, 20.0):
        s_t = torch.full((x_init.shape[0],), sigma_val, dtype=torch.float32)
        c_skip, c_out, c_in = v_denoiser.get_scalings(s_t)
        denoised = v_denoiser(x_init, s_t)
        v_cases.append(
            {
                "sigma": sigma_val,
                "c_skip": float(c_skip[0].item()),
                "c_out": float(c_out[0].item()),
                "c_in": float(c_in[0].item()),
                "denoised": denoised.tolist(),
            }
        )

    churn_steps = []
    num_steps = len(sigmas) - 1
    for idx in range(num_steps):
        s_val = float(sigmas[idx].item())
        gamma = min(4.0 / num_steps, math.sqrt(2.0) - 1.0) if 0.05 <= s_val <= 50.0 else 0.0
        s_hat = s_val * (1.0 + gamma)
        noise_scale = math.sqrt(max(s_hat * s_hat - s_val * s_val, 0.0))
        churn_steps.append(
            {
                "step": idx,
                "sigma": s_val,
                "gamma": gamma,
                "sigma_hat": s_hat,
                "noise_scale": noise_scale,
            }
        )

    return {
        "karras_sigmas_8": sigmas.tolist(),
        "sample_euler": euler_out.tolist(),
        "sample_heun": heun_out.tolist(),
        "sample_dpmpp_2m": dpmpp_2m_out.tolist(),
        "sample_euler_churn_zero_noise": euler_churn_zero_noise.tolist(),
        "sample_euler_ancestral_zero_noise": ancestral_zero_noise.tolist(),
        "ancestral_steps": ancestral_steps,
        "churn_steps": churn_steps,
        "v_denoiser_cases": v_cases,
    }


def main() -> None:
    """Generate and write the reference golden JSON fixture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diffusers-repo", type=Path, required=True)
    parser.add_argument("--k-diffusion-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch, schedulers, k_sampling, k_external = _load_reference_modules(
        args.diffusers_repo, args.k_diffusion_repo
    )
    payload = {
        "provenance": {
            "diffusers_commit": _git_rev_parse(args.diffusers_repo),
            "k_diffusion_commit": _git_rev_parse(args.k_diffusion_repo),
            "torch_version": str(torch.__version__),
        },
        "inputs": {
            "x0": X0_SEED_VALUES,
            "model_out": MODEL_OUT_VALUES,
        },
        "diffusers_ddpm": _collect_ddpm_goldens(torch, schedulers),
        "diffusers_ddim": _collect_ddim_goldens(torch, schedulers),
        "diffusers_dpm_solver_2m": _collect_dpm_solver_goldens(torch, schedulers),
        "k_diffusion": _collect_k_diffusion_goldens(torch, k_sampling, k_external),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(f"Wrote {args.output} ({args.output.stat().st_size} bytes)\n")


if __name__ == "__main__":
    main()
