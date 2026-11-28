# halo_condition_chuck.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

# ---------------------------------------------------------
# EGNN Block (Memory-safe + Autocast-aware)
# ---------------------------------------------------------
class EGNNLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        edge_dim: int = 0,
        dropout: float = 0.0,
        edge_chunk: int = 2_000,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.edge_dim = int(edge_dim)
        self.dropout = float(dropout)
        self.edge_chunk = int(edge_chunk)

        in_m = 2 * self.hidden_dim + 1 + (self.edge_dim if self.edge_dim > 0 else 0)
        self.phi_m = nn.Sequential(
            nn.Linear(in_m, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )

        self.phi_h = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.norm = nn.LayerNorm(self.hidden_dim)

    def forward(self, h, pos, edge_index, edge_attr=None):
        if self.edge_dim > 0:
            if (
                edge_attr is None
                or edge_attr.ndim != 2
                or edge_attr.shape[0] != edge_index.shape[1]
                or edge_attr.shape[1] != self.edge_dim
                or edge_attr.shape[1] < 4
            ):
                raise ValueError(
                    "EGNNLayer requires edge_attr with one row per edge "
                    "and the configured number of columns "
                    "(4 for the released GNN: dx, dy, dz, r)."
                )

        src_all, dst_all = edge_index[0], edge_index[1]
        N, E = int(h.size(0)), int(src_all.numel())
        
        # --- FIX: Match dtype to the current Autocast state (e.g., BFloat16) ---
        current_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else h.dtype
        agg = torch.zeros((N, self.hidden_dim), device=h.device, dtype=current_dtype)
        # ----------------------------------------------------------------------

        chunk = self.edge_chunk if self.edge_chunk > 0 else E

        for s in range(0, E, chunk):
            e = min(s + chunk, E)
            src, dst = src_all[s:e], dst_all[s:e]
            
            # Ensure inputs match the working dtype for the MLP
            hs, hd = h[src].to(current_dtype), h[dst].to(current_dtype)

            if edge_attr is not None and edge_attr.size(1) >= 4:
                r2 = (edge_attr[s:e, 3:4]**2).to(current_dtype)
                ea = edge_attr[s:e].to(current_dtype) if (self.edge_dim > 0) else None
            else:
                rel = pos[dst] - pos[src]
                # Positions are normalized by the periodic box size.
                rel = (rel + 0.5) % 1.0 - 0.5
                r2 = (rel * rel).sum(dim=-1, keepdim=True).to(current_dtype)
                ea = None

            # Concatenate features
            m_in = torch.cat([hs, hd, r2] + ([ea] if ea is not None else []), dim=-1)
            
            # phi_m will output BFloat16 if in autocast
            m = self.phi_m(m_in)
            if self.dropout > 0:
                m = F.dropout(m, p=self.dropout, training=self.training)

            # agg and m now have the same scalar type
            agg.index_add_(0, dst, m)
            
            del src, dst, hs, hd, r2, m_in, m

        # Project node update and return to the original input dtype
        h_new = self.phi_h(torch.cat([h.to(current_dtype), agg], dim=-1))
        return self.norm((h + h_new).to(h.dtype))

# ---------------------------------------------------------
# SEGNN Encoder (Stack of EGNN layers with checkpointing)
# ---------------------------------------------------------
class SEGNN(nn.Module):
    def __init__(
        self,
        node_in_dim: int = 6,
        hidden_dim: int = 128,
        n_layers: int = 4,
        edge_dim: int = 4,
        dropout: float = 0.0,
        edge_chunk: int = 2_000,
        use_layer_checkpoint: bool = True,
    ):
        super().__init__()
        self.use_layer_checkpoint = use_layer_checkpoint
        self.node_proj = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList([
            EGNNLayer(hidden_dim, edge_dim, dropout, edge_chunk)
            for _ in range(n_layers)
        ])

    def forward(self, data):
        h = self.node_proj(data.x)
        edge_attr = getattr(data, "edge_attr", None)
        
        for layer in self.layers:
            if self.use_layer_checkpoint:
                # Same math, but activations are recalculated during backward pass
                h = ckpt.checkpoint(layer, h, data.pos, data.edge_index, edge_attr, use_reentrant=False)
            else:
                h = layer(h, data.pos, data.edge_index, edge_attr)
        return h

# ---------------------------------------------------------
# Halo -> Grid Aggregator (Memory Optimized)
# ---------------------------------------------------------
class HaloCICAggregator(nn.Module):
    def __init__(
        self,
        emb_dim: int = 128,
        out_channels: int = 16,
        grid_size: int = 128,
        use_sum: bool = True,
        use_mean: bool = False,
        use_logcount: bool = True,
        periodic: bool = True,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.out_channels = out_channels
        self.use_sum, self.use_mean, self.use_logcount = use_sum, use_mean, use_logcount
        self.periodic = periodic

        # Project 128 -> 16 BEFORE splatting to reduce grid memory by 8x
        self.node_proj = nn.Linear(emb_dim, out_channels)
        
        vox_in = (out_channels if use_sum else 0) + (out_channels if use_mean else 0) + (1 if use_logcount else 0)
        self.vox_proj = nn.Conv3d(vox_in, out_channels, kernel_size=1)

    def forward(self, pos, h, batch):
        # Sync dtype with autocast to prevent index_add_ type errors
        dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else h.dtype
        device = h.device
        B = int(batch.max().item()) + 1
        G, C = self.grid_size, self.out_channels

        # Project down to 16 channels early
        node_feat = self.node_proj(h).to(dtype) 

        gpos = (pos * float(G))
        i0 = torch.floor(gpos).long()
        f = (gpos - i0.to(gpos.dtype)).clamp(0.0, 1.0).to(dtype)

        ix0, iy0, iz0 = i0[:, 0], i0[:, 1], i0[:, 2]
        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]

        if self.periodic:
            ix0, iy0, iz0 = ix0 % G, iy0 % G, iz0 % G
            ix1, iy1, iz1 = (ix0 + 1) % G, (iy0 + 1) % G, (iz0 + 1) % G
        else:
            ix0, iy0, iz0 = ix0.clamp(0, G-1), iy0.clamp(0, G-1), iz0.clamp(0, G-1)
            ix1, iy1, iz1 = (ix0 + 1).clamp(0, G-1), (iy0 + 1).clamp(0, G-1), (iz0 + 1).clamp(0, G-1)

        wx, wy, wz = [ (1.0 - f_val, f_val) for f_val in [fx, fy, fz] ]

        V = B * G * G * G
        sum_grid = torch.zeros((V, C), device=device, dtype=dtype)
        cnt_grid = torch.zeros((V, 1), device=device, dtype=dtype) if (self.use_mean or self.use_logcount) else None

        # Trilinear Cloud-in-Cell (CIC) Splatting
        
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    ix, iy, iz = [ix0, ix1][i], [iy0, iy1][j], [iz0, iz1][k]
                    w = (wx[i] * wy[j] * wz[k]).unsqueeze(1)
                    flat_idx = ((batch * G + ix) * G + iy) * G + iz
                    sum_grid.index_add_(0, flat_idx, node_feat * w)
                    if cnt_grid is not None:
                        cnt_grid.index_add_(0, flat_idx, w)

        out_feats = []
        if self.use_sum: out_feats.append(sum_grid)
        if self.use_mean: out_feats.append(sum_grid / (cnt_grid + 1e-6))
        if self.use_logcount: out_feats.append(torch.log1p(cnt_grid))
        
        vox = torch.cat(out_feats, dim=-1).view(B, G, G, G, -1).permute(0, 4, 1, 2, 3).contiguous()
        return self.vox_proj(vox.to(h.dtype))

class HaloConditionEncoder(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder = SEGNN(
            node_in_dim=kwargs.get('node_in_dim', 6),
            hidden_dim=kwargs.get('emb_dim', 128),
            n_layers=kwargs.get('n_gnn_layers', 4),
            edge_dim=kwargs.get('edge_dim', 4),
            dropout=kwargs.get('dropout', 0.0),
            edge_chunk=kwargs.get('edge_chunk', 2000),
            use_layer_checkpoint=kwargs.get('use_layer_checkpoint', True)
        )
        self.aggregator = HaloCICAggregator(
            emb_dim=kwargs.get('emb_dim', 128),
            out_channels=kwargs.get('cond_channels', 16),
            grid_size=kwargs.get('grid_size', 128),
            use_sum=kwargs.get('use_sum', True),
            use_mean=kwargs.get('use_mean', False),
            use_logcount=kwargs.get('use_logcount', True),
            periodic=kwargs.get('periodic', True)
        )

    def forward(self, data):
        if data.pos.size(0) == 0:
            raise ValueError("HaloConditionEncoder requires at least one halo.")

        if not hasattr(data, 'batch') or data.batch is None:
            data.batch = torch.zeros(data.pos.size(0), device=data.pos.device, dtype=torch.long)
        h = self.encoder(data)
        return self.aggregator(data.pos, h, data.batch)