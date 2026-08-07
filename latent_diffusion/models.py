from __future__ import annotations

import importlib
import math

import torch
from torch import nn
import torch.nn.functional as F

try:
    _monai_nets = importlib.import_module("monai.networks.nets")
    AutoencoderKL = getattr(_monai_nets, "AutoencoderKL")
    DiffusionModelUNet = getattr(_monai_nets, "DiffusionModelUNet")

    MONAI_AVAILABLE = True
except ImportError:
    MONAI_AVAILABLE = False


def default_group_count(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ResBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, embedding_dim: int | None = None) -> None:
        super().__init__()
        groups_in = default_group_count(in_channels)
        groups_out = default_group_count(out_channels)
        self.norm1 = nn.GroupNorm(groups_in, in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups_out, out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.embedding = nn.Linear(embedding_dim, out_channels) if embedding_dim is not None else None

    def forward(self, x: torch.Tensor, embedding: torch.Tensor | None = None) -> torch.Tensor:
        residual = self.skip(x)
        out = self.conv1(F.silu(self.norm1(x)))
        if self.embedding is not None and embedding is not None:
            scale = self.embedding(F.silu(embedding)).view(embedding.shape[0], -1, 1, 1, 1)
            out = out + scale
        out = self.conv2(F.silu(self.norm2(out)))
        return out + residual


class Downsample3D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(channels, channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample3D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose3d(channels, channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DownStage3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, embedding_dim: int, add_downsample: bool) -> None:
        super().__init__()
        self.res1 = ResBlock3D(in_channels, out_channels, embedding_dim=embedding_dim)
        self.res2 = ResBlock3D(out_channels, out_channels, embedding_dim=embedding_dim)
        self.downsample = Downsample3D(out_channels) if add_downsample else nn.Identity()
        self.add_downsample = add_downsample

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.res1(x, embedding)
        x = self.res2(x, embedding)
        skip = x
        x = self.downsample(x)
        return x, skip


class UpStage3D(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, embedding_dim: int, add_upsample: bool) -> None:
        super().__init__()
        self.res1 = ResBlock3D(in_channels + skip_channels, out_channels, embedding_dim=embedding_dim)
        self.res2 = ResBlock3D(out_channels, out_channels, embedding_dim=embedding_dim)
        self.upsample = Upsample3D(out_channels) if add_upsample else nn.Identity()
        self.add_upsample = add_upsample

    def forward(self, x: torch.Tensor, skip: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.res1(x, embedding)
        x = self.res2(x, embedding)
        x = self.upsample(x)
        return x


class _FallbackLatentAutoencoder3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        latent_channels: int = 8,
        hidden_dims: tuple[int, ...] = (32, 64, 128, 256),
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims must not be empty")

        self.stem = nn.Conv3d(in_channels, hidden_dims[0], kernel_size=3, padding=1)

        encoder_blocks = []
        current = hidden_dims[0]
        for next_channels in hidden_dims:
            encoder_blocks.append(ResBlock3D(current, next_channels))
            current = next_channels
            if next_channels != hidden_dims[-1]:
                encoder_blocks.append(Downsample3D(current))
        self.encoder = nn.ModuleList(encoder_blocks)
        self.mu_head = nn.Conv3d(current, latent_channels, kernel_size=1)
        self.logvar_head = nn.Conv3d(current, latent_channels, kernel_size=1)

        self.latent_to_features = nn.Conv3d(latent_channels, current, kernel_size=3, padding=1)
        decoder_blocks = []
        reversed_dims = list(reversed(hidden_dims))
        for index, out_channels in enumerate(reversed_dims):
            decoder_blocks.append(ResBlock3D(current, out_channels))
            current = out_channels
            if index != len(reversed_dims) - 1:
                decoder_blocks.append(Upsample3D(current))
        self.decoder = nn.ModuleList(decoder_blocks)
        self.output_head = nn.Conv3d(current, in_channels, kernel_size=3, padding=1)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.stem(x)
        for block in self.encoder:
            hidden = block(hidden)
        mu = self.mu_head(hidden)
        logvar = self.logvar_head(hidden)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        noise = torch.randn_like(std)
        return mu + noise * std

    def decode(self, z: torch.Tensor, output_shape: tuple[int, int, int] | None = None) -> torch.Tensor:
        hidden = self.latent_to_features(z)
        for block in self.decoder:
            hidden = block(hidden)
        reconstruction = torch.sigmoid(self.output_head(hidden))
        if output_shape is not None and reconstruction.shape[2:] != output_shape:
            reconstruction = F.interpolate(reconstruction, size=output_shape, mode="trilinear", align_corners=False)
        return reconstruction

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z, output_shape=x.shape[2:])
        return reconstruction, mu, logvar, z


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.embedding_dim // 2
        exponent = -math.log(10000.0) / max(half_dim - 1, 1)
        frequencies = torch.exp(torch.arange(half_dim, device=timesteps.device) * exponent)
        angles = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
        embedding = torch.cat([angles.sin(), angles.cos()], dim=1)
        if self.embedding_dim % 2 == 1:
            embedding = F.pad(embedding, (0, 1))
        return embedding


class _FallbackLatentDiffusionUNet3D(nn.Module):
    def __init__(
        self,
        latent_channels: int = 8,
        base_channels: int = 64,
        channel_multipliers: tuple[int, ...] = (1, 2, 4),
        time_embedding_dim: int = 256,
    ) -> None:
        super().__init__()
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(time_embedding_dim),
            nn.Linear(time_embedding_dim, time_embedding_dim),
            nn.SiLU(),
            nn.Linear(time_embedding_dim, time_embedding_dim),
        )

        self.input_conv = nn.Conv3d(latent_channels, base_channels, kernel_size=3, padding=1)

        down_blocks = []
        current_channels = base_channels
        self.skip_channels = []
        for index, multiplier in enumerate(channel_multipliers):
            out_channels = base_channels * multiplier
            down_blocks.append(
                DownStage3D(
                    in_channels=current_channels,
                    out_channels=out_channels,
                    embedding_dim=time_embedding_dim,
                    add_downsample=index != len(channel_multipliers) - 1,
                )
            )
            self.skip_channels.append(out_channels)
            current_channels = out_channels
        self.down_blocks = nn.ModuleList(down_blocks)

        self.mid_block1 = ResBlock3D(current_channels, current_channels, embedding_dim=time_embedding_dim)
        self.mid_block2 = ResBlock3D(current_channels, current_channels, embedding_dim=time_embedding_dim)

        up_blocks = []
        reversed_skips = list(reversed(self.skip_channels))
        for index, skip_channels in enumerate(reversed_skips):
            next_channels = reversed_skips[index + 1] if index + 1 < len(reversed_skips) else skip_channels
            up_blocks.append(
                UpStage3D(
                    in_channels=current_channels,
                    skip_channels=skip_channels,
                    out_channels=next_channels,
                    embedding_dim=time_embedding_dim,
                    add_upsample=index != len(reversed_skips) - 1,
                )
            )
            current_channels = next_channels
        self.up_blocks = nn.ModuleList(up_blocks)
        self.output_norm = nn.GroupNorm(default_group_count(current_channels), current_channels)
        self.output_conv = nn.Conv3d(current_channels, latent_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        embedding = self.time_embedding(timesteps)
        hidden = self.input_conv(x)
        skips = []

        for block in self.down_blocks:
            hidden, skip = block(hidden, embedding)
            skips.append(skip)

        hidden = self.mid_block1(hidden, embedding)
        hidden = self.mid_block2(hidden, embedding)

        for block in self.up_blocks:
            skip = skips.pop()
            hidden = block(hidden, skip, embedding)

        return self.output_conv(F.silu(self.output_norm(hidden)))


class LatentAutoencoder3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        latent_channels: int = 8,
        hidden_dims: tuple[int, ...] = (32, 64, 128, 256),
        num_res_blocks: tuple[int, ...] | int = 1,
        attention_levels: tuple[bool, ...] | None = None,
        use_monai: bool = True,
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims must not be empty")

        self.uses_monai = MONAI_AVAILABLE and use_monai
        if self.uses_monai:
            attention_levels = attention_levels or tuple(False for _ in hidden_dims)
            self.model = AutoencoderKL(
                spatial_dims=3,
                in_channels=in_channels,
                out_channels=in_channels,
                latent_channels=latent_channels,
                channels=hidden_dims,
                attention_levels=attention_levels,
                num_res_blocks=num_res_blocks,
                norm_num_groups=_compatible_group_count(hidden_dims),
                with_encoder_nonlocal_attn=False,
                with_decoder_nonlocal_attn=False,
            )
        else:
            self.model = _FallbackLatentAutoencoder3D(
                in_channels=in_channels,
                latent_channels=latent_channels,
                hidden_dims=hidden_dims,
            )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.uses_monai:
            mu, sigma = self.model.encode(x)
            logvar = torch.log(sigma.pow(2).clamp_min(1e-8))
            return mu, logvar
        return self.model.encode(x)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.uses_monai:
            sigma = torch.exp(0.5 * logvar)
            return self.model.sampling(mu, sigma)
        return self.model.reparameterize(mu, logvar)

    def decode(self, z: torch.Tensor, output_shape: tuple[int, int, int] | None = None) -> torch.Tensor:
        reconstruction = self.model.decode(z)
        if output_shape is not None and reconstruction.shape[2:] != output_shape:
            reconstruction = F.interpolate(reconstruction, size=output_shape, mode="trilinear", align_corners=False)
        return reconstruction

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z, output_shape=x.shape[2:])
        return reconstruction, mu, logvar, z


class LatentDiffusionUNet3D(nn.Module):
    def __init__(
        self,
        latent_channels: int = 8,
        base_channels: int = 64,
        channel_multipliers: tuple[int, ...] = (1, 2, 4),
        time_embedding_dim: int = 256,
        num_res_blocks: tuple[int, ...] | int = 1,
        attention_levels: tuple[bool, ...] | None = None,
        use_monai: bool = True,
    ) -> None:
        super().__init__()
        channels = tuple(base_channels * multiplier for multiplier in channel_multipliers)
        self.uses_monai = MONAI_AVAILABLE and use_monai
        if self.uses_monai:
            attention_levels = attention_levels or tuple(False for _ in channels)
            self.model = DiffusionModelUNet(
                spatial_dims=3,
                in_channels=latent_channels,
                out_channels=latent_channels,
                channels=channels,
                attention_levels=attention_levels,
                num_res_blocks=num_res_blocks,
                norm_num_groups=_compatible_group_count(channels),
            )
        else:
            self.model = _FallbackLatentDiffusionUNet3D(
                latent_channels=latent_channels,
                base_channels=base_channels,
                channel_multipliers=channel_multipliers,
                time_embedding_dim=time_embedding_dim,
            )

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        return self.model(x, timesteps)


def _compatible_group_count(channels: tuple[int, ...]) -> int:
    smallest = min(channels)
    return default_group_count(smallest)