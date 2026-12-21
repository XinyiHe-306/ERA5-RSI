"""Single-hour ERA5 reconstruction with vertical and horizontal attention."""
import torch
from torch import nn
from torch.nn import functional as F

LEVELS = (1000, 950, 900, 850, 750, 550, 350, 200)
UPPER = ("z", "q", "t", "u", "v")
SURFACE = ("u10", "v10", "t2m", "sp")
CHANNELS = tuple(f"{v}_{p}hPa" for v in UPPER for p in LEVELS) + SURFACE
SHAPE = (44, 45, 57)
DEFAULT_UNITS = 2


def conv(in_channels, out_channels, stride=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride, 1),
                         nn.GroupNorm(8, out_channels), nn.SiLU())


def encoder(channels):
    return nn.Sequential(conv(channels, 32), conv(32, 48, 2), conv(48, 64, 2))


def decoder(channels):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        conv(64, 48),
        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        conv(48, 32), nn.Conv2d(32, channels, 1),
    )


class RelativePositionBias(nn.Module):
    """Map a query–key coordinate difference to an additive attention score."""

    def __init__(self, pair_features):
        super().__init__()
        self.register_buffer("pair_features", pair_features, persistent=False)
        # An equal offset on every key cancels in the softmax.
        self.projection = nn.Sequential(
            nn.Linear(pair_features.size(-1), 8), nn.SiLU(), nn.Linear(8, 1, bias=False)
        )
        nn.init.zeros_(self.projection[-1].weight)

    def forward(self):
        return self.projection(self.pair_features).squeeze(-1)


def vertical_pair_features(log_pressure):
    """Use log-pressure differences for upper-air pairs and flags for surface pairs."""
    surface = torch.arange(len(log_pressure) + 1) == len(log_pressure)
    surface_query = surface[:, None].expand(-1, len(surface))
    surface_key = surface[None, :].expand(len(surface), -1)
    pressure = F.pad(log_pressure.flatten(), (0, 1))
    difference = pressure[:, None] - pressure[None, :]
    difference = difference.masked_fill(surface_query | surface_key, 0)
    return torch.stack([difference, surface_query, surface_key], dim=-1)


def horizontal_pair_features(coordinates):
    """Use signed north/east separations and distance in units of 1,000 km."""
    lat, lon = (torch.as_tensor(coordinates[key], dtype=torch.float32) for key in ("lat", "lon"))
    if lat.shape != (SHAPE[1],) or lon.shape != (SHAPE[2],):
        raise ValueError("Geographic attention requires coordinates for the 45 × 57 input grid")
    if not torch.isfinite(lat).all() or not torch.isfinite(lon).all():
        raise ValueError("Non-finite geographic coordinates")

    # The two stride-2, padding-1 convolutions center token i on input index 4*i.
    lat, lon = torch.meshgrid(lat[::4].deg2rad(), lon[::4].deg2rad(), indexing="ij")
    lat, lon = lat.flatten(), lon.flatten()
    north = 6.371 * (lat[None, :] - lat[:, None])
    delta_lon = lon[None, :] - lon[:, None]
    delta_lon = torch.atan2(delta_lon.sin(), delta_lon.cos())
    east = 6.371 * delta_lon * ((lat[None, :] + lat[:, None]) / 2).cos()
    return torch.stack([north, east, torch.hypot(north, east)], dim=-1)


def apply_attention(block, tokens, position_bias):
    if position_bias is None:
        return block(tokens)

    # Use the pre-norm block's layers directly so the floating-point bias is
    # additive during both training and inference, including on the fused SDPA path.
    normalized = block.norm1(tokens)
    attended, _ = block.self_attn(
        normalized, normalized, normalized, need_weights=False,
        attn_mask=position_bias.to(normalized.dtype),
    )
    tokens = tokens + block.dropout1(attended)
    hidden = block.activation(block.linear1(block.norm2(tokens)))
    return tokens + block.dropout2(block.linear2(block.dropout(hidden)))


def encode_grid(encoder, grid, keep_skip):
    if not keep_skip:
        return encoder(grid), None

    finer = encoder[1](encoder[0](grid))
    return encoder[2](finer), finer


def decode_grid(decoder, grid, finer, fusion):
    if fusion is None:
        return decoder(grid)

    upsampled = decoder[1](decoder[0](grid))
    fused = upsampled + fusion(torch.cat([upsampled, finer], dim=1))
    return decoder[4](decoder[3](decoder[2](fused)))


class LocalVolumeAttention(nn.Module):
    """Refine adjacent locations and pressure levels within the same window."""

    def __init__(self, mask_conditioned):
        super().__init__()
        # Width 384 keeps the parameter count close to one extra axial pair.
        self.attention = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=384, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.log_gain = nn.Parameter(torch.tensor(2.0).log()) if mask_conditioned else None
        self.offset = nn.Parameter(torch.zeros(())) if mask_conditioned else None

    @staticmethod
    def missing_fraction(visible, dtype):
        upper = visible[:, :40].unflatten(1, (5, 8)).to(dtype).mean(dim=1)
        surface = visible[:, 40:].to(dtype).mean(dim=1, keepdim=True)
        groups = torch.cat([upper, surface], dim=1)
        # Each bin covers up to 4 × 4 input cells. Partial bins use only real cells.
        coverage = F.avg_pool2d(groups, 4, stride=4, ceil_mode=True, count_include_pad=False)
        return 1 - coverage.flatten(2).unsqueeze(-1)

    def forward(self, tokens, visible):
        batch, groups, _, channels = tokens.shape
        # Nine spatial windows, each covering all groups and 4 × 5 coarse cells.
        grid = tokens.reshape(batch, groups, 3, 4, 3, 5, channels)
        windows = grid.permute(0, 2, 4, 1, 3, 5, 6).reshape(batch * 9, groups * 20, channels)
        corrections = self.attention(windows) - windows
        corrections = corrections.reshape(batch, 3, 3, groups, 4, 5, channels)
        corrections = corrections.permute(0, 3, 1, 4, 2, 5, 6).reshape_as(tokens)

        gate = 0.5
        if self.log_gain is not None:
            missing = self.missing_fraction(visible, tokens.dtype)
            gate = torch.sigmoid(self.log_gain.exp() * (missing - 0.5) + self.offset)
        return tokens + gate * corrections


class GlobalLocalUnit(nn.Module):
    """One independent unit: two axial pairs, then one local-3D refinement.

    Geographic biases are computed once by the parent and reused by every unit.
    This unit does not re-add position embeddings or use an extra outer residual.
    """
    def __init__(self, cross_level, axial_depth, local_3d):
        super().__init__()
        self.axial_pairs = nn.ModuleList([
            nn.ModuleList([AxialAutoencoder.attention() if cross_level else nn.Identity(),
                           AxialAutoencoder.attention()]) for _ in range(axial_depth)
        ])
        self.local_attention = (LocalVolumeAttention(local_3d == "masked")
                                if local_3d != "off" else None)

    def forward(self, tokens, visible, vertical_bias, horizontal_bias):
        batch = tokens.size(0)
        for vertical_block, horizontal_block in self.axial_pairs:
            vertical = tokens.transpose(1, 2).reshape(batch * 180, 9, 64)
            vertical = apply_attention(vertical_block, vertical, vertical_bias)
            vertical = vertical.reshape(batch, 180, 9, 64).transpose(1, 2)
            horizontal = apply_attention(horizontal_block, vertical.reshape(batch * 9, 180, 64), horizontal_bias)
            tokens = horizontal.reshape(batch, 9, 180, 64)
        if self.local_attention is not None:
            tokens = self.local_attention(tokens, visible)
        return tokens


class AxialAutoencoder(nn.Module):
    def __init__(self, cross_level=True, grid_coordinates=None, *, axial_depth=2,
                 multiscale_skip=True, local_3d="uniform", num_units=DEFAULT_UNITS):
        super().__init__()
        if not isinstance(num_units, int) or isinstance(num_units, bool) or num_units < 1:
            raise ValueError("num_units must be a positive integer")
        self.num_units = num_units
        if axial_depth < 1:
            raise ValueError("axial_depth must be at least 1")
        if local_3d not in ("off", "uniform", "masked"):
            raise ValueError("local_3d must be off, uniform, or masked")
        if local_3d != "off" and not cross_level:
            raise ValueError("Local 3D attention mixes pressure levels and requires cross-level attention")
        self.upper_encoder, self.surface_encoder = encoder(10), encoder(8)
        self.upper_decoder, self.surface_decoder = decoder(5), decoder(4)
        self.pressure_embedding = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        self.register_buffer("log_pressure", torch.tensor(LEVELS).float().div(1000).log()[:, None])
        self.surface_embedding = nn.Parameter(torch.zeros(1, 64))
        self.row_embedding = nn.Parameter(torch.randn(12, 1, 64) * 0.02)
        self.col_embedding = nn.Parameter(torch.randn(1, 15, 64) * 0.02)
        self.vertical = self.attention() if cross_level else nn.Identity()
        self.horizontal = self.attention()
        self.vertical_bias = None
        self.horizontal_bias = None
        if grid_coordinates is not None:
            # Extra parameter initialization should not change the baseline's dropout RNG.
            with torch.random.fork_rng(devices=[]):
                if cross_level:
                    self.vertical_bias = RelativePositionBias(vertical_pair_features(self.log_pressure))
                self.horizontal_bias = RelativePositionBias(horizontal_pair_features(grid_coordinates))
        self.extra_axial_blocks = nn.ModuleList()
        self.upper_fusion = self.surface_fusion = None
        self.local_attention = None
        # The first unit retains D's original module names for strict checkpoint
        # compatibility when num_units=1. Additional complete units are below.
        self.extra_units = nn.ModuleList()
        # Create optional blocks after the original layers and preserve their RNG stream.
        with torch.random.fork_rng(devices=[]):
            for _ in range(axial_depth - 1):
                vertical = self.attention() if cross_level else nn.Identity()
                self.extra_axial_blocks.append(nn.ModuleList([vertical, self.attention()]))
            if multiscale_skip:
                self.upper_fusion = self.skip_fusion()
                self.surface_fusion = self.skip_fusion()
            if local_3d != "off":
                self.local_attention = LocalVolumeAttention(mask_conditioned=local_3d == "masked")
            # Continue the same optional-module initialization RNG stream: weights
            # are independently initialized, not copies of the first unit.
            self.extra_units.extend([
                GlobalLocalUnit(cross_level, axial_depth, local_3d)
                for _ in range(num_units - 1)
            ])

    @staticmethod
    def attention():
        return nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )

    @staticmethod
    def skip_fusion():
        projection = nn.Conv2d(96, 48, 1)
        nn.init.zeros_(projection.weight)
        nn.init.zeros_(projection.bias)
        return projection

    def encode(self, x, visible, *, return_skips=False):
        batch = x.size(0)
        visible = visible.bool()
        x = torch.where(visible, x, 0)
        x = F.pad(x, (0, 3, 0, 3))
        mask = F.pad(visible.to(x.dtype), (0, 3, 0, 3))
        upper = torch.cat([x[:, :40].unflatten(1, (5, 8)),
                           mask[:, :40].unflatten(1, (5, 8))], dim=1)
        upper = upper.transpose(1, 2).reshape(batch * 8, 10, 48, 60)
        surface = torch.cat([x[:, 40:], mask[:, 40:]], dim=1)
        keep_skip = return_skips and self.upper_fusion is not None
        upper, upper_skip = encode_grid(self.upper_encoder, upper, keep_skip)
        surface, surface_skip = encode_grid(self.surface_encoder, surface, keep_skip)
        upper = upper.reshape(batch, 8, 64, 180)
        surface = surface.reshape(batch, 1, 64, 180)
        tokens = torch.cat([upper, surface], dim=1).transpose(-1, -2)
        levels = torch.cat([self.pressure_embedding(self.log_pressure),
                            self.surface_embedding], dim=0)
        positions = (self.row_embedding + self.col_embedding).reshape(180, 64)
        tokens = tokens + levels[None, :, None] + positions[None, None]
        vertical_bias = self.vertical_bias() if self.vertical_bias is not None else None
        horizontal_bias = self.horizontal_bias() if self.horizontal_bias is not None else None
        for vertical_block, horizontal_block in [(self.vertical, self.horizontal), *self.extra_axial_blocks]:
            # Each vertical sequence has nine groups at the same horizontal location.
            vertical = tokens.transpose(1, 2).reshape(batch * 180, 9, 64)
            vertical = apply_attention(vertical_block, vertical, vertical_bias)
            vertical = vertical.reshape(batch, 180, 9, 64).transpose(1, 2)
            # Each horizontal sequence has 180 locations in one group.
            horizontal = apply_attention(
                horizontal_block, vertical.reshape(batch * 9, 180, 64), horizontal_bias
            )
            tokens = horizontal.reshape(batch, 9, 180, 64)
        if self.local_attention is not None:
            tokens = self.local_attention(tokens, visible)
        # Finish the first complete unit before entering the next one:
        # [axial pair -> axial pair -> local refinement] repeated num_units times.
        for unit in self.extra_units:
            tokens = unit(tokens, visible, vertical_bias, horizontal_bias)
        return (tokens, (upper_skip, surface_skip)) if return_skips else tokens

    def decode(self, tokens, skips=None):
        if skips is None and self.upper_fusion is not None:
            raise ValueError("Multiscale decode requires encode(..., return_skips=True)")
        upper_skip, surface_skip = skips if skips is not None else (None, None)
        batch = tokens.size(0)
        features = tokens.transpose(-1, -2).reshape(batch, 9, 64, 12, 15)
        upper = decode_grid(self.upper_decoder, features[:, :8].reshape(batch * 8, 64, 12, 15),
                            upper_skip, self.upper_fusion)
        upper = upper.reshape(batch, 8, 5, 48, 60).transpose(1, 2).reshape(batch, 40, 48, 60)
        surface = decode_grid(self.surface_decoder, features[:, 8], surface_skip, self.surface_fusion)
        return torch.cat([upper, surface], dim=1)[..., :45, :57]

    def forward(self, x, visible, *, return_tokens=False):
        tokens, skips = self.encode(x, visible, return_skips=True)
        prediction = self.decode(tokens, skips)
        return (prediction, tokens) if return_tokens else prediction
