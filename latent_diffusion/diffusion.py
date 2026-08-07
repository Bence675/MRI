from __future__ import annotations

import torch


class GaussianDiffusion:
    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        device: torch.device | None = None,
    ) -> None:
        self.timesteps = timesteps
        self.device = device or torch.device("cpu")
        self.betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32, device=self.device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.ones(1, device=self.device), self.alphas_cumprod[:-1]], dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod).clamp_min(1e-8)
        )

    def to(self, device: torch.device) -> "GaussianDiffusion":
        self.device = device
        for name in (
            "betas",
            "alphas",
            "alphas_cumprod",
            "alphas_cumprod_prev",
            "sqrt_alphas_cumprod",
            "sqrt_one_minus_alphas_cumprod",
            "sqrt_recip_alphas",
            "posterior_variance",
        ):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def sample_timesteps(self, batch_size: int, device: torch.device | None = None) -> torch.Tensor:
        device = device or self.device
        return torch.randint(0, self.timesteps, (batch_size,), device=device, dtype=torch.long)

    def q_sample(self, x_start: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, timesteps, x_start.shape)
        sqrt_one_minus_alpha = self._extract(self.sqrt_one_minus_alphas_cumprod, timesteps, x_start.shape)
        noisy = sqrt_alpha * x_start + sqrt_one_minus_alpha * noise
        return noisy, noise

    def p_sample(self, model, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        betas_t = self._extract(self.betas, timesteps, x.shape)
        sqrt_one_minus_alpha = self._extract(self.sqrt_one_minus_alphas_cumprod, timesteps, x.shape)
        sqrt_recip_alpha = self._extract(self.sqrt_recip_alphas, timesteps, x.shape)
        predicted_noise = model(x, timesteps)
        model_mean = sqrt_recip_alpha * (x - betas_t * predicted_noise / sqrt_one_minus_alpha.clamp_min(1e-8))
        posterior_variance = self._extract(self.posterior_variance, timesteps, x.shape)
        noise = torch.randn_like(x)
        nonzero_mask = (timesteps > 0).float().view(-1, 1, 1, 1, 1)
        return model_mean + nonzero_mask * posterior_variance.sqrt() * noise

    @torch.no_grad()
    def sample_loop(self, model, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        latent = torch.randn(shape, device=device)
        for step in reversed(range(self.timesteps)):
            timesteps = torch.full((shape[0],), step, device=device, dtype=torch.long)
            latent = self.p_sample(model, latent, timesteps)
        return latent

    @torch.no_grad()
    def denoise_from_latent(self, model, latent: torch.Tensor, start_timestep: int) -> torch.Tensor:
        timesteps = torch.full((latent.shape[0],), start_timestep, device=latent.device, dtype=torch.long)
        noisy, _ = self.q_sample(latent, timesteps)
        current = noisy
        for step in reversed(range(start_timestep + 1)):
            current_t = torch.full((latent.shape[0],), step, device=latent.device, dtype=torch.long)
            current = self.p_sample(model, current, current_t)
        return current

    def _extract(self, values: torch.Tensor, timesteps: torch.Tensor, shape: torch.Size) -> torch.Tensor:
        gathered = values.gather(0, timesteps)
        return gathered.view(shape[0], *([1] * (len(shape) - 1)))