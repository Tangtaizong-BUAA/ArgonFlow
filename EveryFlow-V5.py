# ================================================================
# EveryFlow-V5 — Broadband Spatial + Transient Time + Galilean Convective Embedding
# ================================================================
# 基于 V4 (L-L-Tanh + NTK + FiLM + PI-GNN)，新增三项编码增强:
#
#   创新1: 宽频空间映射 (Broadband Spatial Encoding)
#     空间频率感受野指数级扩大 scales=[1,2,4,8,16]，更好捕捉剪切层与涡边缘。
#
#   创新2: 瞬态包络时间编码 (Transient Envelope Time Encoding)
#     可学习时间包络 envelope_net，拟合振幅缓慢变化与非周期瞬态。
#
#   创新3: 伽利略平流嵌入 (Galilean Convective Embedding)
#     可学习对流速度 wave_speed，静止坐标 + 对流坐标双分支空间特征，便于拟合对流主导流场。
#
#   (V4 四大增强保持不变: L-L-Tanh, NTK 动态加权, 物理注意力, SensorGAT+FiLM)
# ================================================================

import subprocess, sys
subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'scipy', '-q'])

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time, os

matplotlib.rcParams['axes.unicode_minus'] = False

# ==================== 配置区 ====================
mat_path = './cylinder_nektar_wake.mat'

N_PROBES        = 10
MEAN_HIDDEN     = 128
MEAN_LAYERS     = 4
FLUC_HIDDEN     = 256
FLUC_LAYERS     = 8

N_COLL          = 20000
PA_EPOCHS       = 800
PB_EPOCHS       = 3000
LBFGS_OUTER     = 200

N_CAUSAL_BINS   = 20
EPS_INIT        = 1.0
EPS_MAX         = 100.0
CAUSAL_THRESH   = 0.99

N_BC            = 300
BC_WEIGHT       = 5.0
RANS_WEIGHT     = 1.0
ZERO_MEAN_WEIGHT = 5.0
MEAN_DATA_WEIGHT = 10.0

N_HARMONICS     = 8
F0_DEFAULT      = 0.2

RANS_INTERVAL   = 5
RANS_N_PTS      = 300
RANS_N_TIME     = 10
RAR_INTERVAL    = 300
RAR_N_NEW       = 1500
COLL_RESAMPLE   = 30
APPROX_NS_WT    = 0.05
N_MEAN_EXTRA    = 2000

# --- 新增: 增强配置 ---
GNN_EMBED_DIM   = 32        # GAT 节点嵌入维度
GNN_HEADS       = 4         # GAT 注意力头数
GNN_LAYERS      = 2         # GAT 层数
FILM_INTERVAL   = 2         # 每 N 层插入一次 FiLM
PHYS_ATTN_WMIN  = 0.1       # 物理注意力权重下限
PHYS_ATTN_LR    = 1e-3      # 物理注意力对抗学习率
# ================================================

assert os.path.exists(mat_path), f"数据集未找到: {mat_path}"

device = torch.device(
    'cuda' if torch.cuda.is_available()
    else 'mps'  if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    else 'cpu')
print(f'[设备] {device}  PyTorch {torch.__version__}')
if device.type == 'cuda':
    print(f'  GPU: {torch.cuda.get_device_name(0)}')


# ════════════════════════════════════════════════════════════════
#  数据加载 + Strouhal 频率提取
# ════════════════════════════════════════════════════════════════

def farthest_point_sampling(points, n_samples):
    N = points.shape[0]
    selected = [np.random.randint(N)]
    distances = np.full(N, np.inf)
    for _ in range(n_samples - 1):
        dist = np.sum((points - points[selected[-1]])**2, axis=1)
        distances = np.minimum(distances, dist)
        selected.append(int(np.argmax(distances)))
    return np.array(selected)

def load_cylinder_data(path, N_probes=10, device='cpu'):
    data = scipy.io.loadmat(path)
    X_star, t_star = data['X_star'], data['t']
    U_star, p_star = data['U_star'], data['p_star']

    t_min = t_star.min()
    t_mask = (t_star <= t_min + 1.0).flatten()
    t_star = t_star[t_mask, :]
    U_star = U_star[:, :, t_mask]
    p_star = p_star[:, t_mask]

    N_space, N_time = X_star.shape[0], t_star.shape[0]
    print(f'数据集: {N_space} 空间点 × {N_time} 时间步 = {N_space*N_time:,}')
    print(f'空间: x∈[{X_star[:,0].min():.2f}, {X_star[:,0].max():.2f}]  '
          f'y∈[{X_star[:,1].min():.2f}, {X_star[:,1].max():.2f}]')
    print(f'时间: t∈[{t_star.min():.2f}, {t_star.max():.2f}]')

    XX = np.tile(X_star[:, 0:1], (1, N_time))
    YY = np.tile(X_star[:, 1:2], (1, N_time))
    TT = np.tile(t_star.T, (N_space, 1))
    UU, VV, PP = U_star[:, 0, :], U_star[:, 1, :], p_star

    np.random.seed(42)
    pidx = farthest_point_sampling(X_star, N_probes)
    print(f'\n{N_probes} 个探针 (FPS):')
    for i, idx in enumerate(pidx):
        print(f'  P{i+1}: ({X_star[idx,0]:.3f}, {X_star[idx,1]:.3f})')

    x_d = XX[pidx].flatten()[:, None]
    y_d = YY[pidx].flatten()[:, None]
    t_d = TT[pidx].flatten()[:, None]
    u_d = UU[pidx].flatten()[:, None]
    v_d = VV[pidx].flatten()[:, None]

    noise = 0.01
    u_d += noise * np.std(u_d) * np.random.randn(*u_d.shape)
    v_d += noise * np.std(v_d) * np.random.randn(*v_d.shape)
    print(f'观测: {x_d.shape[0]} 条 ({N_probes}×{N_time}, {noise:.0%}噪声)')

    u_mean_probes = UU[pidx].mean(axis=1)[:, None]
    v_mean_probes = VV[pidx].mean(axis=1)[:, None]
    x_probes = X_star[pidx, 0:1]
    y_probes = X_star[pidx, 1:2]

    np.random.seed(123)
    all_idx = np.arange(N_space)
    extra_pool = np.setdiff1d(all_idx, pidx)
    extra_idx = np.random.choice(extra_pool, min(N_MEAN_EXTRA, len(extra_pool)), replace=False)
    u_mean_extra = UU[extra_idx].mean(axis=1)[:, None]
    v_mean_extra = VV[extra_idx].mean(axis=1)[:, None]
    x_mean_all = np.vstack([x_probes, X_star[extra_idx, 0:1]])
    y_mean_all = np.vstack([y_probes, X_star[extra_idx, 1:2]])
    u_mean_all = np.vstack([u_mean_probes, u_mean_extra])
    v_mean_all = np.vstack([v_mean_probes, v_mean_extra])
    print(f'均值场监督: {x_mean_all.shape[0]} 点 ({len(pidx)} 探针 + {len(extra_idx)} PIV)')

    to = lambda a: torch.tensor(a, dtype=torch.float32).to(device)
    lb = [float(XX.min()), float(YY.min()), float(TT.min())]
    ub = [float(XX.max()), float(YY.max()), float(TT.max())]
    return {
        'x_data': to(x_d), 'y_data': to(y_d), 't_data': to(t_d),
        'u_data': to(u_d), 'v_data': to(v_d),
        'x_probes': to(x_probes), 'y_probes': to(y_probes),
        'u_mean_probes': to(u_mean_probes), 'v_mean_probes': to(v_mean_probes),
        'x_mean_all': to(x_mean_all), 'y_mean_all': to(y_mean_all),
        'u_mean_all': to(u_mean_all), 'v_mean_all': to(v_mean_all),
        'x_ref': to(XX.flatten()[:,None]), 'y_ref': to(YY.flatten()[:,None]),
        't_ref': to(TT.flatten()[:,None]), 'u_ref': to(UU.flatten()[:,None]),
        'v_ref': to(VV.flatten()[:,None]), 'p_ref': to(PP.flatten()[:,None]),
        'lb': lb, 'ub': ub,
        'X_star': X_star, 't_star': t_star, 'U_star': U_star, 'p_star': p_star,
        'probe_indices': pidx, 'N_space': N_space, 'N_time': N_time,
    }


def extract_strouhal_frequency(dd):
    t_star = dd['t_star'].flatten()
    U_star = dd['U_star']
    pidx = dd['probe_indices']
    N_time = len(t_star)
    if N_time < 20:
        print(f'  [FFT] 时间步不足 ({N_time})，使用默认 f₀={F0_DEFAULT}')
        return F0_DEFAULT
    dt = np.mean(np.diff(t_star))
    n_fft = max(512, N_time)
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    power = np.zeros(len(freqs))
    for p in pidx:
        v_sig = U_star[p, 1, :] - U_star[p, 1, :].mean()
        fft_v = np.abs(np.fft.rfft(v_sig, n=n_fft))**2
        power[:len(fft_v)] += fft_v[:len(power)]
    power[0] = 0
    f0 = freqs[np.argmax(power)]
    if f0 < 0.05 or f0 > 5.0:
        print(f'  [FFT] 异常频率 f₀={f0:.4f}，回退至默认 {F0_DEFAULT}')
        f0 = F0_DEFAULT
    else:
        print(f'  [FFT] 主频估计 f₀={f0:.4f} Hz')
    return float(f0)


# ════════════════════════════════════════════════════════════════
#  增强1: 可学习自适应激活函数 (Locally Adaptive Tanh)
# ════════════════════════════════════════════════════════════════

class AdaptiveTanh(nn.Module):
    """
    可学习缩放参数的激活函数 (L-L-Tanh / Locally Adaptive Activation Function)
    f(x) = tanh(a * x)
    赋予网络在不同层、不同神经元上自适应调节频率捕捉范围的能力，极大地加快收敛并捕捉高频细节。
    """
    def __init__(self, in_features):
        super().__init__()
        # 初始化为 1.0 (等价于标准 Tanh)，每个神经元一个独立的自适应参数
        self.a = nn.Parameter(torch.ones(in_features))
        
    def forward(self, x):
        return torch.tanh(self.a * x)


class SpatialFourierFeatures(nn.Module):
    """创新1: 宽频空间映射 — 指数级拓宽空间频带，捕捉极细剪切层与涡边缘"""
    def __init__(self, num_freq=64, scales=None):
        super().__init__()
        scales = scales or [1.0, 2.0, 4.0, 8.0, 16.0]
        B_list = [torch.randn(2, num_freq) * s for s in scales]
        self.register_buffer('B', torch.cat(B_list, dim=1))
        self.out_dim = 2 * num_freq * len(scales)

    def forward(self, xy):
        proj = xy @ self.B
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class LearnableTransientTimeEncoding(nn.Module):
    """创新2: 瞬态包络时间编码 — 周期谐波 + 可学习时间包络，拟合非周期瞬态"""
    def __init__(self, n_harmonics=8, f0_init=0.2):
        super().__init__()
        self.omega_0 = nn.Parameter(torch.tensor(2.0 * np.pi * f0_init))
        self.n_harmonics = n_harmonics
        self.envelope_net = nn.Linear(1, 4)
        self.out_dim = 2 * n_harmonics + 4

    def forward(self, t):
        ks = torch.arange(1, self.n_harmonics + 1, device=t.device, dtype=t.dtype)
        angles = ks.unsqueeze(0) * self.omega_0 * t
        periodic = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        envelope = torch.tanh(self.envelope_net(t))
        return torch.cat([periodic, envelope], dim=-1)


class SimpleMLP(nn.Module):
    """使用自适应激活函数 (AdaptiveTanh) 的多层感知机"""
    def __init__(self, in_dim, out_dim, hidden_dim=128, num_layers=4):
        super().__init__()
        self.layers = nn.ModuleList()
        self.acts = nn.ModuleList()
        
        self.layers.append(nn.Linear(in_dim, hidden_dim))
        self.acts.append(AdaptiveTanh(hidden_dim))
        
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
            self.acts.append(AdaptiveTanh(hidden_dim))
            
        self.output_layer = nn.Linear(hidden_dim, out_dim)
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        for layer, act in zip(self.layers, self.acts):
            x = act(layer(x))
        return self.output_layer(x)


# ════════════════════════════════════════════════════════════════
#  物理注意力 & 传感器 GAT
# ════════════════════════════════════════════════════════════════

class PhysicsAttentionNet(nn.Module):
    def __init__(self, w_min=PHYS_ATTN_WMIN):
        super().__init__()
        self.layer1 = nn.Linear(2, 32)
        self.act1 = AdaptiveTanh(32)
        self.layer2 = nn.Linear(32, 32)
        self.act2 = AdaptiveTanh(32)
        self.layer3 = nn.Linear(32, 3)
        self.w_min = w_min

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xy_norm):
        h = self.act1(self.layer1(xy_norm))
        h = self.act2(self.layer2(h))
        return F.softplus(self.layer3(h)) + self.w_min


class GATLayer(nn.Module):
    def __init__(self, dim, n_heads=4):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, H):
        N = H.shape[0]
        h, d = self.n_heads, self.head_dim
        qkv = self.qkv(H).reshape(N, 3, h, d).permute(1, 2, 0, 3)
        Q, K, V = qkv.unbind(0)
        attn = (Q @ K.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        out = (attn @ V).permute(1, 0, 2).reshape(N, h * d)
        return H + self.proj(out)


class SensorGAT(nn.Module):
    def __init__(self, node_feat_dim=4, embed_dim=GNN_EMBED_DIM,
                 n_heads=GNN_HEADS, n_layers=GNN_LAYERS):
        super().__init__()
        self.embed = nn.Linear(node_feat_dim, embed_dim)
        self.layers = nn.ModuleList([GATLayer(embed_dim, n_heads) for _ in range(n_layers)])
        self.out_dim = embed_dim
        self.log_sigma = nn.Parameter(torch.tensor(0.0))

    def forward(self, node_features):
        H = torch.relu(self.embed(node_features))
        for layer in self.layers:
            H = layer(H)
        return H

    def interpolate(self, query_xy, probe_xy, node_embeddings):
        sigma = torch.exp(self.log_sigma) + 0.3
        diff = query_xy.unsqueeze(1) - probe_xy.unsqueeze(0)
        dist_sq = (diff ** 2).sum(dim=-1)
        w = torch.exp(-dist_sq / (2 * sigma ** 2))
        w = w / (w.sum(dim=1, keepdim=True) + 1e-8)
        return w @ node_embeddings


# ════════════════════════════════════════════════════════════════
#  FiLM 调制与 FlucNet
# ════════════════════════════════════════════════════════════════

class FiLMGenerator(nn.Module):
    def __init__(self, cond_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_dim, 64),
            nn.GELU(),
            nn.Linear(64, hidden_dim * 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias[:hidden_dim] = 1.0    # γ
            self.net[-1].bias[hidden_dim:] = 0.0    # β

    def forward(self, cond):
        out = self.net(cond)
        return out.chunk(2, dim=-1)


class FiLMModulatedMLP(nn.Module):
    """
    搭载 AdaptiveTanh 与 FiLM 调制的 FlucNet
    """
    def __init__(self, spatial_dim, cond_dim, out_dim,
                 hidden_dim=256, num_layers=8, film_interval=FILM_INTERVAL):
        super().__init__()
        self.encoder_U   = nn.Linear(spatial_dim, hidden_dim)
        self.act_U       = AdaptiveTanh(hidden_dim)
        self.encoder_V   = nn.Linear(spatial_dim, hidden_dim)
        self.act_V       = AdaptiveTanh(hidden_dim)
        self.first_layer = nn.Linear(spatial_dim, hidden_dim)
        self.act_first   = AdaptiveTanh(hidden_dim)
        
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers - 1)])
        self.acts_hidden = nn.ModuleList(
            [AdaptiveTanh(hidden_dim) for _ in range(num_layers - 1)])
            
        self.output_layer = nn.Linear(hidden_dim, out_dim)
        self.alphas = nn.ParameterList(
            [nn.Parameter(torch.tensor(0.5)) for _ in range(num_layers - 1)])

        self.film_interval = film_interval
        n_film = (num_layers - 1 + film_interval - 1) // film_interval
        self.film_gens = nn.ModuleList(
            [FiLMGenerator(cond_dim, hidden_dim) for _ in range(n_film)])

        for m in [self.encoder_U, self.encoder_V, self.first_layer, self.output_layer]:
            nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)
        for layer in self.hidden_layers:
            nn.init.xavier_normal_(layer.weight); nn.init.zeros_(layer.bias)

    def forward(self, spatial_feat, cond_feat):
        U = self.act_U(self.encoder_U(spatial_feat))
        V = self.act_V(self.encoder_V(spatial_feat))
        H = self.act_first(self.first_layer(spatial_feat))

        film_idx = 0
        for i, (layer, act, alpha) in enumerate(zip(self.hidden_layers, self.acts_hidden, self.alphas)):
            Z = act(layer(H))
            H_gate = (1.0 - Z) * U + Z * V

            if i % self.film_interval == 0 and film_idx < len(self.film_gens):
                gamma, beta = self.film_gens[film_idx](cond_feat)
                H_gate = gamma * H_gate + beta
                film_idx += 1

            H = H + alpha * (H_gate - H)

        return self.output_layer(H)


# ════════════════════════════════════════════════════════════════
#  Reynolds 分解 PINN 模型主干
# ════════════════════════════════════════════════════════════════

class ReynoldsDecomposedPINN(nn.Module):
    def __init__(self, lb, ub, f0=0.2,
                 probe_xy=None, probe_u_mean=None, probe_v_mean=None):
        super().__init__()
        # MeanNet 纯数据驱动，简单平滑，防止波纹伪影
        self.mean_net = SimpleMLP(2, 2, MEAN_HIDDEN, MEAN_LAYERS)

        self.fluc_spatial  = SpatialFourierFeatures(num_freq=64, scales=[1.0,2.0,4.0,8.0,16.0])
        self.fluc_temporal = LearnableTransientTimeEncoding(N_HARMONICS, f0)

        self.sensor_gat = SensorGAT(node_feat_dim=4, embed_dim=GNN_EMBED_DIM)
        if probe_xy is not None:
            u_m = probe_u_mean if probe_u_mean is not None else torch.zeros(probe_xy.shape[0],1)
            v_m = probe_v_mean if probe_v_mean is not None else torch.zeros(probe_xy.shape[0],1)
            node_feat = torch.cat([probe_xy, u_m, v_m], dim=1)
            self.register_buffer('probe_xy', probe_xy)
            self.register_buffer('gat_node_feat', node_feat)
        else:
            self.register_buffer('probe_xy', torch.zeros(N_PROBES, 2))
            self.register_buffer('gat_node_feat', torch.zeros(N_PROBES, 4))

        # 创新3: 可学习全局对流速度 (Galilean embedding)
        self.wave_speed = nn.Parameter(torch.tensor([1.0]))

        cond_dim = self.fluc_temporal.out_dim + self.sensor_gat.out_dim
        spatial_dim = self.fluc_spatial.out_dim * 2  # 静止坐标 + 对流坐标双分支
        self.fluc_net = FiLMModulatedMLP(
            spatial_dim, cond_dim, 2, FLUC_HIDDEN, FLUC_LAYERS)

        self.phys_attn = PhysicsAttentionNet()

        self.lambda_1 = nn.Parameter(torch.tensor([1.0]))
        self.lambda_2 = nn.Parameter(torch.tensor([0.01]))

        self.register_buffer('lb', torch.tensor(lb, dtype=torch.float32))
        self.register_buffer('ub', torch.tensor(ub, dtype=torch.float32))

    def _norm_xy(self, x, y):
        xy = torch.cat([x, y], dim=1)
        return 2.0 * (xy - self.lb[:2]) / (self.ub[:2] - self.lb[:2] + 1e-8) - 1.0

    def _gnn_context(self, x, y):
        node_emb = self.sensor_gat(self.gat_node_feat)
        query_xy = torch.cat([x, y], dim=1)
        return self.sensor_gat.interpolate(query_xy, self.probe_xy, node_emb)

    def mean_forward(self, x, y):
        xy = self._norm_xy(x, y)
        out = self.mean_net(xy)
        return out[:, 0:1], out[:, 1:2]

    def fluct_forward(self, x, y, t):
        # 静止坐标系特征 (Eulerian)
        s_feat_stat = self.fluc_spatial(self._norm_xy(x, y))
        # 对流坐标系特征 (Lagrangian)，wave_speed 限制范围防梯度爆炸
        w_speed = torch.clamp(self.wave_speed, -5.0, 5.0)
        x_conv = x - w_speed * t
        s_feat_conv = self.fluc_spatial(self._norm_xy(x_conv, y))
        s_feat = torch.cat([s_feat_stat, s_feat_conv], dim=-1)
        t_feat = self.fluc_temporal(t)
        gnn_feat = self._gnn_context(x, y)
        cond = torch.cat([t_feat, gnn_feat], dim=-1)
        out = self.fluc_net(s_feat, cond)
        return out[:, 0:1], out[:, 1:2]

    def full_forward(self, x, y, t):
        psi_m, p_m = self.mean_forward(x, y)
        psi_f, p_f = self.fluct_forward(x, y, t)
        return psi_m + psi_f, p_m + p_f

    def mean_velocities(self, x, y):
        x = x.detach().requires_grad_(True)
        y = y.detach().requires_grad_(True)
        psi_m, p_m = self.mean_forward(x, y)
        u_m = torch.autograd.grad(psi_m, y, torch.ones_like(psi_m), create_graph=True)[0]
        v_m = -torch.autograd.grad(psi_m, x, torch.ones_like(psi_m), create_graph=True)[0]
        return u_m, v_m, p_m

    def velocities(self, x, y, t):
        x = x.detach().requires_grad_(True)
        y = y.detach().requires_grad_(True)
        psi, p = self.full_forward(x, y, t)
        u = torch.autograd.grad(psi, y, torch.ones_like(psi), create_graph=True)[0]
        v = -torch.autograd.grad(psi, x, torch.ones_like(psi), create_graph=True)[0]
        return u, v, p

    def ns_residual(self, x, y, t):
        # FP32 计算与 detach 保证宽频/二阶导数值稳定
        x = x.float().detach().requires_grad_(True)
        y = y.float().detach().requires_grad_(True)
        t = t.float().detach().requires_grad_(True)
        psi, p = self.full_forward(x, y, t)

        u = torch.autograd.grad(psi, y, torch.ones_like(psi), create_graph=True)[0]
        v = -torch.autograd.grad(psi, x, torch.ones_like(psi), create_graph=True)[0]

        g = {}
        for nm, var, src in [('u_t',t,u),('u_x',x,u),('u_y',y,u),
                              ('v_t',t,v),('v_x',x,v),('v_y',y,v),
                              ('p_x',x,p),('p_y',y,p)]:
            g[nm] = torch.autograd.grad(src, var, torch.ones_like(src), create_graph=True)[0]

        u_xx = torch.autograd.grad(g['u_x'], x, torch.ones_like(g['u_x']), create_graph=True)[0]
        u_yy = torch.autograd.grad(g['u_y'], y, torch.ones_like(g['u_y']), create_graph=True)[0]
        v_xx = torch.autograd.grad(g['v_x'], x, torch.ones_like(g['v_x']), create_graph=True)[0]
        v_yy = torch.autograd.grad(g['v_y'], y, torch.ones_like(g['v_y']), create_graph=True)[0]

        L1, L2 = self.lambda_1, self.lambda_2
        f_u = g['u_t'] + L1*(u*g['u_x'] + v*g['u_y']) + g['p_x'] - L2*(u_xx + u_yy)
        f_v = g['v_t'] + L1*(u*g['v_x'] + v*g['v_y']) + g['p_y'] - L2*(v_xx + v_yy)
        return u, v, p, f_u, f_v

    def get_phys_weights(self, x, y):
        xy_norm = self._norm_xy(x, y)
        return self.phys_attn(xy_norm)


# ════════════════════════════════════════════════════════════════
#  配点生成
# ════════════════════════════════════════════════════════════════

def gen_collocation(lb, ub, N, device, wake_ratio=0.5):
    N_wake = int(N * wake_ratio); N_rest = N - N_wake
    x_mid = 0.5 * (lb[0] + ub[0])
    xw = np.random.uniform(x_mid, ub[0], (N_wake,1))
    yw = np.random.uniform(lb[1], ub[1], (N_wake,1))
    tw = np.random.uniform(lb[2], ub[2], (N_wake,1))
    xr = np.random.uniform(lb[0], ub[0], (N_rest,1))
    yr = np.random.uniform(lb[1], ub[1], (N_rest,1))
    tr = np.random.uniform(lb[2], ub[2], (N_rest,1))
    to = lambda a: torch.tensor(np.vstack(a), dtype=torch.float32).to(device)
    return to([xw,xr]), to([yw,yr]), to([tw,tr])


# ════════════════════════════════════════════════════════════════
#  Reynolds 训练器 — 集成四项增强 (包含 NTK)
# ════════════════════════════════════════════════════════════════

class ReynoldsTrainer:
    def __init__(self, model, dd, device):
        self.model = model
        self.data = dd
        self.device = device
        lb, ub = dd['lb'], dd['ub']
        self.t_min, self.t_max = lb[2], ub[2]
        self.eps = EPS_INIT
        self.x_c, self.y_c, self.t_c = gen_collocation(lb, ub, N_COLL, device)

        # 物理注意力的独立优化器 (对抗训练)
        self.attn_opt = torch.optim.Adam(model.phys_attn.parameters(), lr=PHYS_ATTN_LR)

        # 增强2: 动态 NTK 权重初始化
        self.w_p = 1.0
        self.w_bc = BC_WEIGHT
        self.w_zm = ZERO_MEAN_WEIGHT
        self.w_rans = RANS_WEIGHT

        self.history = {
            'loss':[], 'data':[], 'data_mean':[], 'phys':[],
            'bc':[], 'zero_mean':[], 'rans':[],
            'lambda1':[], 'lambda2':[], 'omega0':[],
        }

    def _log(self, **kw):
        for k, v in kw.items():
            if k in self.history:
                self.history[k].append(v)

    def _data_loss(self, x, y, t, u_true, v_true):
        x = x.detach().requires_grad_(True)
        y = y.detach().requires_grad_(True)
        psi, _ = self.model.full_forward(x, y, t)
        u = torch.autograd.grad(psi, y, torch.ones_like(psi), create_graph=True)[0]
        v = -torch.autograd.grad(psi, x, torch.ones_like(psi), create_graph=True)[0]
        return torch.mean((u - u_true)**2 + (v - v_true)**2)

    def _mean_data_loss(self):
        xp = self.data['x_mean_all'].detach().requires_grad_(True)
        yp = self.data['y_mean_all'].detach().requires_grad_(True)
        psi_m, _ = self.model.mean_forward(xp, yp)
        u_m = torch.autograd.grad(psi_m, yp, torch.ones_like(psi_m), create_graph=True)[0]
        v_m = -torch.autograd.grad(psi_m, xp, torch.ones_like(psi_m), create_graph=True)[0]
        return torch.mean((u_m - self.data['u_mean_all'])**2 + (v_m - self.data['v_mean_all'])**2)

    def _zero_mean_loss(self, n_pts=200, n_time=4, use_attn=False):
        lb, ub = self.data['lb'], self.data['ub']
        x_s = torch.rand(n_pts,1,device=self.device)*(ub[0]-lb[0])+lb[0]
        y_s = torch.rand(n_pts,1,device=self.device)*(ub[1]-lb[1])+lb[1]
        psi_sum = torch.zeros(n_pts,1,device=self.device)
        for _ in range(n_time):
            t_k = torch.rand(n_pts,1,device=self.device)*(ub[2]-lb[2])+lb[2]
            psi_f, _ = self.model.fluct_forward(x_s, y_s, t_k)
            psi_sum = psi_sum + psi_f
        residual = (psi_sum / n_time)**2
        if use_attn:
            w = self.model.get_phys_weights(x_s, y_s)[:, 2:3]
            return torch.mean(w * residual)
        return torch.mean(residual)

    def _causal_physics_loss(self, xc, yc, tc, use_attn=False):
        _, _, _, f_u, f_v = self.model.ns_residual(xc, yc, tc)
        r_ns = f_u**2 + f_v**2

        t_norm = (tc - self.t_min)/(self.t_max - self.t_min + 1e-8)
        bin_edges = torch.linspace(0,1,N_CAUSAL_BINS+1,device=self.device)
        bin_idx = torch.bucketize(t_norm.squeeze(), bin_edges[1:]).clamp(0, N_CAUSAL_BINS-1)
        bin_res = torch.zeros(N_CAUSAL_BINS, device=self.device)
        bin_cnt = torch.zeros(N_CAUSAL_BINS, device=self.device)
        r_det = r_ns.squeeze().detach()
        bin_cnt.scatter_add_(0, bin_idx, torch.ones_like(bin_idx, dtype=torch.float32))
        bin_res.scatter_add_(0, bin_idx, r_det)
        bin_res = bin_res / (bin_cnt + 1e-8)
        cumsum = torch.cumsum(bin_res, dim=0)
        cumsum = torch.cat([torch.zeros(1, device=self.device), cumsum[:-1]])
        w_bins = torch.exp(-self.eps * cumsum)
        causal_w = w_bins[bin_idx].unsqueeze(1).detach()
        causal_w = causal_w / (causal_w.mean() + 1e-8)

        if use_attn:
            spatial_w = self.model.get_phys_weights(xc, yc)[:, 0:1]
            combined_w = causal_w * spatial_w
        else:
            combined_w = causal_w

        loss = torch.mean(combined_w * r_ns)

        min_w = w_bins.min().item()
        if min_w > CAUSAL_THRESH and self.eps < EPS_MAX:
            self.eps = min(self.eps * 2.0, EPS_MAX)
        return loss, min_w

    def _full_rans_loss(self, n_pts=RANS_N_PTS, n_time=RANS_N_TIME, use_attn=False):
        lb, ub = self.data['lb'], self.data['ub']
        ones = lambda t: torch.ones_like(t)

        x = (torch.rand(n_pts,1,device=self.device)*(ub[0]-lb[0])+lb[0]).requires_grad_(True)
        y = (torch.rand(n_pts,1,device=self.device)*(ub[1]-lb[1])+lb[1]).requires_grad_(True)

        psi_m, p_m = self.model.mean_forward(x, y)
        u_m = torch.autograd.grad(psi_m, y, ones(psi_m), create_graph=True)[0]
        v_m = -torch.autograd.grad(psi_m, x, ones(psi_m), create_graph=True)[0]

        g = {}
        for nm, var, src in [('u_x',x,u_m),('u_y',y,u_m),
                              ('v_x',x,v_m),('v_y',y,v_m),
                              ('p_x',x,p_m),('p_y',y,p_m)]:
            g[nm] = torch.autograd.grad(src, var, ones(src), create_graph=True)[0]
        u_xx = torch.autograd.grad(g['u_x'], x, ones(g['u_x']), create_graph=True)[0]
        u_yy = torch.autograd.grad(g['u_y'], y, ones(g['u_y']), create_graph=True)[0]
        v_xx = torch.autograd.grad(g['v_x'], x, ones(g['v_x']), create_graph=True)[0]
        v_yy = torch.autograd.grad(g['v_y'], y, ones(g['v_y']), create_graph=True)[0]

        tau_11 = torch.zeros(n_pts,1,device=self.device)
        tau_12 = torch.zeros(n_pts,1,device=self.device)
        tau_22 = torch.zeros(n_pts,1,device=self.device)
        for _ in range(n_time):
            t_k = torch.rand(n_pts,1,device=self.device)*(ub[2]-lb[2])+lb[2]
            psi_f, _ = self.model.fluct_forward(x, y, t_k)
            u_f = torch.autograd.grad(psi_f, y, ones(psi_f), create_graph=True)[0]
            v_f = -torch.autograd.grad(psi_f, x, ones(psi_f), create_graph=True)[0]
            tau_11 += u_f*u_f/n_time; tau_12 += u_f*v_f/n_time; tau_22 += v_f*v_f/n_time

        dtau11_dx = torch.autograd.grad(tau_11.sum(), x, create_graph=True)[0]
        dtau12_dy = torch.autograd.grad(tau_12.sum(), y, create_graph=True)[0]
        dtau12_dx = torch.autograd.grad(tau_12.sum(), x, create_graph=True)[0]
        dtau22_dy = torch.autograd.grad(tau_22.sum(), y, create_graph=True)[0]

        L1, L2 = self.model.lambda_1, self.model.lambda_2
        f_u = L1*(u_m*g['u_x']+v_m*g['u_y'])+g['p_x']-L2*(u_xx+u_yy)+dtau11_dx+dtau12_dy
        f_v = L1*(u_m*g['v_x']+v_m*g['v_y'])+g['p_y']-L2*(v_xx+v_yy)+dtau12_dx+dtau22_dy

        r_rans = f_u**2 + f_v**2
        if use_attn:
            w = self.model.get_phys_weights(x, y)[:, 1:2]
            return torch.mean(w * r_rans)
        return torch.mean(r_rans)

    def _bc_loss(self, n=N_BC):
        lb, ub = self.data['lb'], self.data['ub']
        losses = {}
        n2 = n // 2
        x_f = torch.rand(n2,1,device=self.device)*(ub[0]-lb[0])+lb[0]
        t_f = torch.rand(n2,1,device=self.device)*(ub[2]-lb[2])+lb[2]
        y_top = torch.full((n2,1), ub[1], device=self.device)
        y_bot = torch.full((n2,1), lb[1], device=self.device)
        _, vt, _ = self.model.velocities(x_f, y_top, t_f)
        _, vb, _ = self.model.velocities(x_f, y_bot, t_f)
        losses['farfield'] = torch.mean(vt**2 + vb**2)

        x_out = torch.full((n2,1), ub[0], device=self.device).requires_grad_(True)
        y_out = torch.linspace(lb[1],ub[1],n2,device=self.device).unsqueeze(1).requires_grad_(True)
        t_out = torch.rand(n2,1,device=self.device)*(ub[2]-lb[2])+lb[2]
        psi_out, _ = self.model.full_forward(x_out, y_out, t_out)
        u_out = torch.autograd.grad(psi_out, y_out, torch.ones_like(psi_out), create_graph=True)[0]
        du_dx = torch.autograd.grad(u_out, x_out, torch.ones_like(u_out), create_graph=True)[0]
        losses['outlet'] = torch.mean(du_dx**2)
        return losses

    def _mean_bc_loss(self, n=200):
        lb, ub = self.data['lb'], self.data['ub']; n2 = n//2
        xf = torch.rand(n2,1,device=self.device)*(ub[0]-lb[0])+lb[0]
        yt = torch.full((n2,1), ub[1], device=self.device)
        yb = torch.full((n2,1), lb[1], device=self.device)
        _, vt_m, _ = self.model.mean_velocities(xf, yt)
        _, vb_m, _ = self.model.mean_velocities(xf, yb)
        lbc_far = torch.mean(vt_m**2 + vb_m**2)
        xo = torch.full((n2,1), ub[0], device=self.device).requires_grad_(True)
        yo = torch.linspace(lb[1],ub[1],n2,device=self.device).unsqueeze(1).requires_grad_(True)
        psio, _ = self.model.mean_forward(xo, yo)
        uo = torch.autograd.grad(psio, yo, torch.ones_like(psio), create_graph=True)[0]
        duo_dx = torch.autograd.grad(uo, xo, torch.ones_like(uo), create_graph=True)[0]
        return lbc_far + torch.mean(duo_dx**2)

    def _rar(self, n_new=RAR_N_NEW):
        with torch.no_grad():
            nc = self.x_c.shape[0]
            idx = torch.randperm(nc, device=self.device)[:min(nc, 20000)]
            with torch.enable_grad():
                _, _, _, fu, fv = self.model.ns_residual(
                    self.x_c[idx], self.y_c[idx], self.t_c[idx])
            res = (fu**2 + fv**2).squeeze().detach()
            k = min(n_new, res.shape[0]//2)
            if k < 10: return
            ti = torch.topk(res, k=k).indices
            ns = 0.05; lb, ub = self.model.lb, self.model.ub
            xn = (self.x_c[idx[ti]]+ns*torch.randn(k,1,device=self.device)).clamp(lb[0],ub[0])
            yn = (self.y_c[idx[ti]]+ns*torch.randn(k,1,device=self.device)).clamp(lb[1],ub[1])
            tn = (self.t_c[idx[ti]]+ns*torch.randn(k,1,device=self.device)).clamp(lb[2],ub[2])
            self.x_c = torch.cat([self.x_c,xn])
            self.y_c = torch.cat([self.y_c,yn])
            self.t_c = torch.cat([self.t_c,tn])
            print(f'      [RAR] +{k} → {self.x_c.shape[0]}')


    def _update_adaptive_weights(self, md, mp, mbc, m_zm, m_rans):
        params = self.model.fluc_net.output_layer.weight

        def get_trace(loss):
            if loss.item() == 0.0: return 0.0
            scale = 128.0
            try:
                g = torch.autograd.grad(loss * scale, params, retain_graph=True, allow_unused=True)[0]
                if g is None: return 0.0
                tr = torch.sum((g / scale) ** 2).item()
                if np.isnan(tr) or np.isinf(tr): return 0.0
                return tr
            except Exception:
                return 0.0

        tr_data = get_trace(md)
        if tr_data == 0.0 or np.isnan(tr_data) or np.isinf(tr_data): return

        tr_p = get_trace(mp)
        tr_bc = get_trace(mbc)
        tr_zm = get_trace(m_zm)
        tr_rans = get_trace(m_rans) if m_rans.item() > 0 else 0.0

        alpha = 0.9

        def calc_w(tr_target, old_w):
            if tr_target <= 1e-8 or np.isnan(tr_target) or np.isinf(tr_target): return old_w
            target_w = tr_data / tr_target
            if np.isnan(target_w) or np.isinf(target_w): return old_w
            target_w = np.clip(target_w, 0.01, 100.0)
            return alpha * old_w + (1 - alpha) * target_w

        self.w_p = calc_w(tr_p, self.w_p)
        self.w_bc = calc_w(tr_bc, self.w_bc)
        self.w_zm = calc_w(tr_zm, self.w_zm)
        if tr_rans > 0:
            self.w_rans = calc_w(tr_rans, self.w_rans)

    # ═════════ Phase A: MeanNet 预训练 (纯数据驱动) ═════════
    def phase_a(self, epochs=PA_EPOCHS, lr=1e-3):
        print(f'\n  [Phase A] MeanNet 预训练 ({epochs} ep) - 纯数据驱动')
        params = list(self.model.mean_net.parameters())
        opt = torch.optim.Adam(params, lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        for ep in range(epochs):
            opt.zero_grad()
            ld_mean = self._mean_data_loss()
            lbc = self._mean_bc_loss(n=200)
            loss = ld_mean + BC_WEIGHT * lbc
            if torch.isnan(loss) or torch.isinf(loss): opt.zero_grad(); continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sch.step()
            self._log(loss=loss.item(), data=0.0, data_mean=ld_mean.item(),
                     phys=0.0, bc=lbc.item(), zero_mean=0.0, rans=0.0,
                     lambda1=self.model.lambda_1.item(), lambda2=self.model.lambda_2.item(),
                     omega0=self.model.fluc_temporal.omega_0.item()/(2*np.pi))
            if ep % 100 == 0 or ep == epochs-1:
                print(f'    ep {ep:4d}/{epochs}  Dm={ld_mean.item():.6f}  '
                      f'BC={lbc.item():.6f}')

    # ═════════ Phase B: 联合训练 ═════════
    def phase_b(self, epochs=PB_EPOCHS, lr=5e-4, bd=2000, bc_sz=12000):
        print(f'\n  [Phase B] 联合训练 ({epochs} ep)')
        print(f'    增强1: L-L-Tanh (逐神经元自适应激活)')
        print(f'    增强2: NTK 动态梯度加权 (Gradient Pathology Mitigation)')
        print(f'    增强3: 物理注意力 (SA-PINN 对抗)')
        print(f'    增强4: SensorGAT + FiLM 时间调制')

        main_params = [p for n, p in self.model.named_parameters() if 'phys_attn' not in n]
        opt = torch.optim.Adam(main_params, lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            opt, T_0=500, T_mult=2, eta_min=1e-6)

        Nd = self.data['x_data'].shape[0]
        rans_cache = 0.0
        lb, ub = self.data['lb'], self.data['ub']

        for ep in range(epochs):
            if ep % COLL_RESAMPLE == 0 and ep > 0:
                self.x_c, self.y_c, self.t_c = gen_collocation(lb, ub, N_COLL, self.device)

            idx_d = torch.randperm(Nd, device=self.device)[:min(bd, Nd)]
            Nc = self.x_c.shape[0]
            idx_c = torch.randperm(Nc, device=self.device)[:bc_sz]

            opt.zero_grad()
            md = self._data_loss(
                self.data['x_data'][idx_d], self.data['y_data'][idx_d],
                self.data['t_data'][idx_d], self.data['u_data'][idx_d],
                self.data['v_data'][idx_d])
            md_mean = self._mean_data_loss()
            mp, min_w = self._causal_physics_loss(
                self.x_c[idx_c], self.y_c[idx_c], self.t_c[idx_c], use_attn=True)
            bc_d = self._bc_loss(n=200)
            mbc = sum(bc_d.values())
            m_zm = self._zero_mean_loss(n_pts=200, n_time=4, use_attn=True)

            if ep % RANS_INTERVAL == 0:
                m_rans = self._full_rans_loss(use_attn=True)
                rans_cache = m_rans.item()
            else:
                m_rans = torch.tensor(0.0, device=self.device)

            # 增强2: NTK 动态加权 (每10步更新一次，减少开销)
            if ep % 10 == 0:
                self._update_adaptive_weights(md, mp, mbc, m_zm, m_rans)

            l_reg = 100.0*((self.model.lambda_1-1.0)**2 + (self.model.lambda_2-0.01)**2)
            
            # 使用动态计算得到的权重整合损失
            loss = (md + MEAN_DATA_WEIGHT * md_mean 
                  + self.w_p * mp 
                  + self.w_bc * mbc
                  + self.w_zm * m_zm 
                  + self.w_rans * m_rans 
                  + l_reg)

            if torch.isnan(loss) or torch.isinf(loss): opt.zero_grad(); continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(main_params, 1.0)
            opt.step(); sch.step()
            with torch.no_grad(): self.model.lambda_2.data.clamp_(min=1e-4)

            # 更新物理注意力网络 (对抗最大化)
            self.attn_opt.zero_grad()
            with torch.no_grad(): pass # 主网络冻结隐式发生
            mp_attn, _ = self._causal_physics_loss(
                self.x_c[idx_c].detach(), self.y_c[idx_c].detach(),
                self.t_c[idx_c].detach(), use_attn=True)
            (-mp_attn).backward()
            torch.nn.utils.clip_grad_norm_(self.model.phys_attn.parameters(), 1.0)
            self.attn_opt.step()

            if (ep+1) % RAR_INTERVAL == 0:
                self._rar()

            f0_val = self.model.fluc_temporal.omega_0.item() / (2*np.pi)
            self._log(loss=loss.item(), data=md.item(), data_mean=md_mean.item(),
                     phys=mp.item(), bc=mbc.item(), zero_mean=m_zm.item(),
                     rans=rans_cache, lambda1=self.model.lambda_1.item(),
                     lambda2=self.model.lambda_2.item(), omega0=f0_val)

            if ep % 300 == 0 or ep == epochs-1:
                print(f'    ep {ep:4d}/{epochs}  L={loss.item():.4f}  '
                      f'D={md.item():.5f} Dm={md_mean.item():.5f} '
                      f'P={mp.item():.5f} BC={mbc.item():.5f} '
                      f'w_p={self.w_p:.2f} w_bc={self.w_bc:.2f} '
                      f'f₀={f0_val:.4f} coll={self.x_c.shape[0]}')

    # ═════════ Phase C: L-BFGS ═════
    def phase_c(self, max_outer=LBFGS_OUTER, bc_sz=8000):
        print(f'\n  [Phase C] L-BFGS ({max_outer} outer)')
        lbfgs_params = [p for n,p in self.model.named_parameters() if 'phys_attn' not in n]
        opt = torch.optim.LBFGS(lbfgs_params, max_iter=10,
                                 tolerance_grad=1e-5, tolerance_change=1e-7,
                                 history_size=50, line_search_fn='strong_wolfe')
        Nd, Nc = self.data['x_data'].shape[0], self.x_c.shape[0]
        best, pat, it = float('inf'), 0, [0]
        best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
        nan_flag = [False]
        idx_d = torch.randperm(Nd, device=self.device)[:min(Nd, 2000)]
        x_d,y_d,t_d = self.data['x_data'][idx_d],self.data['y_data'][idx_d],self.data['t_data'][idx_d]
        u_d,v_d = self.data['u_data'][idx_d],self.data['v_data'][idx_d]
        idx_c = torch.randperm(Nc, device=self.device)[:bc_sz]
        xc,yc,tc = self.x_c[idx_c],self.y_c[idx_c],self.t_c[idx_c]

        for outer in range(max_outer):
            def closure():
                opt.zero_grad()
                md = self._data_loss(x_d,y_d,t_d,u_d,v_d)
                _,_,_,fu,fv = self.model.ns_residual(xc,yc,tc)
                mp = torch.mean(fu**2+fv**2)
                md_mean = self._mean_data_loss()
                bc_d = self._bc_loss(n=150); mbc = sum(bc_d.values())
                l_reg = 100.0*((self.model.lambda_1-1.0)**2+(self.model.lambda_2-0.01)**2)
                # 复用之前学到的自适应权重
                loss = md + MEAN_DATA_WEIGHT*md_mean + self.w_p*mp + self.w_bc*mbc + l_reg
                if torch.isnan(loss) or torch.isinf(loss): nan_flag[0]=True; return loss
                loss.backward()
                if it[0]%50==0:
                    print(f'      LBFGS {it[0]:4d}  L={loss.item():.5f}  '
                          f'D={md.item():.6f}  P={mp.item():.6f}')
                self._log(loss=loss.item(), data=md.item(), data_mean=md_mean.item(),
                         phys=mp.item(), bc=mbc.item(), zero_mean=0.0, rans=0.0,
                         lambda1=self.model.lambda_1.item(), lambda2=self.model.lambda_2.item(),
                         omega0=self.model.fluc_temporal.omega_0.item()/(2*np.pi))
                it[0] += 1; return loss
            opt.step(closure)
            if nan_flag[0]:
                print('      [NaN] 恢复最佳权重'); self.model.load_state_dict(best_state); break
            with torch.no_grad(): self.model.lambda_2.data.clamp_(min=1e-4)
            cl = self.history['loss'][-1]
            if not (np.isnan(cl) or np.isinf(cl)) and best-cl > 1e-5:
                best,pat = cl,0
                best_state = {k:v.clone() for k,v in self.model.state_dict().items()}
            else: pat += 1
            if pat >= 50: print(f'      [早停] {it[0]} iter'); break


# ════════════════════════════════════════════════════════════════
#  评估
# ════════════════════════════════════════════════════════════════

def evaluate(model, dd, device):
    model.eval()
    Ns, Nt = dd['N_space'], dd['N_time']
    t_star = dd['t_star']; N = dd['x_ref'].shape[0]
    up = np.zeros(N); vp = np.zeros(N); pp = np.zeros(N)
    with torch.enable_grad():
        u_mean, v_mean, p_mean = model.mean_velocities(dd['x_ref'][:Ns], dd['y_ref'][:Ns])
    um = u_mean.detach().cpu().numpy().squeeze()
    vm = v_mean.detach().cpu().numpy().squeeze()
    pm = p_mean.detach().cpu().numpy().squeeze()
    for ti in range(Nt):
        s, e = ti*Ns, (ti+1)*Ns
        x = dd['x_ref'][s:e].detach().requires_grad_(True)
        y = dd['y_ref'][s:e].detach().requires_grad_(True)
        t = dd['t_ref'][s:e]
        with torch.enable_grad():
            u, v, p = model.velocities(x, y, t)
        up[s:e] = u.detach().cpu().numpy().squeeze()
        vp[s:e] = v.detach().cpu().numpy().squeeze()
        pp[s:e] = p.detach().cpu().numpy().squeeze()
        if ti % 10 == 0: print(f'  eval t={t_star[ti,0]:.2f}')
    ur = dd['u_ref'].cpu().numpy().squeeze()
    vr = dd['v_ref'].cpu().numpy().squeeze()
    pr = dd['p_ref'].cpu().numpy().squeeze()
    ue = np.linalg.norm(up-ur)/(np.linalg.norm(ur)+1e-10)
    ve = np.linalg.norm(vp-vr)/(np.linalg.norm(vr)+1e-10)
    pp_z = pp-pp.mean(); pr_z = pr-pr.mean()
    pe = np.linalg.norm(pp_z-pr_z)/(np.linalg.norm(pr_z)+1e-10)
    print(f'\n{"="*50}')
    print(f'全场评估  {N_PROBES} 探针 → {N:,} 点')
    print(f'  u L2: {ue:.4%}'); print(f'  v L2: {ve:.4%}'); print(f'  p L2: {pe:.4%}')
    print(f'  λ₁={model.lambda_1.item():.4f}  λ₂={model.lambda_2.item():.6f}')
    print(f'  f₀={model.fluc_temporal.omega_0.item()/(2*np.pi):.4f} Hz')
    print(f'{"="*50}')
    return {'u_pred':up.reshape(-1,1), 'v_pred':vp.reshape(-1,1), 'p_pred':pp.reshape(-1,1),
            'u_mean':um.reshape(-1,1), 'v_mean':vm.reshape(-1,1), 'p_mean':pm.reshape(-1,1),
            'errors':{'u':ue,'v':ve,'p':pe}}


# ════════════════════════════════════════════════════════════════
#  可视化
# ════════════════════════════════════════════════════════════════

def visualize_all(dd, results, history, model):
    X_star = dd['X_star']; t_star = dd['t_star']
    Ns, Nt = dd['N_space'], dd['N_time']
    pidx = dd['probe_indices']; xp, yp = X_star[:,0], X_star[:,1]
    errors = results['errors']
    u_pred=results['u_pred']; v_pred=results['v_pred']; p_pred=results['p_pred']
    u_mean_p=results['u_mean']; v_mean_p=results['v_mean']
    u2d=u_pred.reshape(Ns,Nt); v2d=v_pred.reshape(Ns,Nt); p2d=p_pred.reshape(Ns,Nt)
    ur2d=dd['u_ref'].cpu().numpy().reshape(Ns,Nt)
    vr2d=dd['v_ref'].cpu().numpy().reshape(Ns,Nt)
    pr2d=dd['p_ref'].cpu().numpy().reshape(Ns,Nt)

    fig,ax = plt.subplots(figsize=(12,4))
    ax.scatter(xp,yp,c='lightgray',s=1,alpha=0.3)
    ax.scatter(X_star[pidx,0],X_star[pidx,1],c='red',s=100,zorder=5,marker='^',edgecolors='black',label=f'{len(pidx)} Probes')
    ax.set_xlabel('x');ax.set_ylabel('y');ax.set_title('Probe Locations (V5: Broadband+Transient+Galilean)')
    ax.legend();ax.set_aspect('equal');plt.tight_layout()
    plt.savefig('v5_01_probes.png',dpi=150);plt.close()

    fig,axes = plt.subplots(3,3,figsize=(18,12))
    fig.suptitle('Training History — V5 Broadband+Transient+Galilean',fontweight='bold')
    metrics = [('loss','Total'),('data','Data(full)'),('data_mean','Data(mean)'),
               ('phys','NS Physics'),('bc','BC'),('zero_mean','Zero-Mean'),
               ('rans','RANS'),('lambda1','λ₁'),('omega0','f₀ (Hz)')]
    for ax,(k,title) in zip(axes.flat,metrics):
        vals = history[k]
        if not vals: ax.set_title(title); continue
        iters = np.arange(len(vals))
        if k=='lambda1': ax.plot(iters,vals,'b-',alpha=0.7); ax.axhline(1.0,c='r',ls='--')
        elif k=='omega0': ax.plot(iters,vals,'b-',alpha=0.7)
        else: ax.semilogy(iters,vals,'b-',alpha=0.7)
        ax.set_title(title);ax.set_xlabel('iter');ax.grid(True,alpha=0.3)
    plt.tight_layout(); plt.savefig('v5_02_history.png',dpi=150); plt.close()

    u_ref_mean=ur2d.mean(axis=1); v_ref_mean=vr2d.mean(axis=1)
    fig,axes = plt.subplots(2,3,figsize=(18,8))
    fig.suptitle('Mean Field: Ref vs Pred vs |Err|',fontweight='bold')
    for row,(ref,pred,nm) in enumerate([(u_ref_mean,u_mean_p.squeeze(),'ū'),(v_ref_mean,v_mean_p.squeeze(),'v̄')]):
        vmin,vmax = min(ref.min(),pred.min()),max(ref.max(),pred.max())
        for col,(d,ttl) in enumerate([(ref,f'{nm} Ref'),(pred,f'{nm} Pred'),(np.abs(ref-pred),f'{nm} |Err|')]):
            ax=axes[row,col]; kw=dict(levels=50,cmap='jet') if col<2 else dict(levels=50,cmap='hot')
            if col<2: kw.update(vmin=vmin,vmax=vmax)
            sc=ax.tricontourf(xp,yp,d,**kw); plt.colorbar(sc,ax=ax,fraction=0.046)
            ax.set_title(ttl); ax.set_aspect('equal')
    plt.tight_layout(); plt.savefig('v5_03_mean.png',dpi=150); plt.close()

    tmid=Nt//2
    fig,axes = plt.subplots(2,3,figsize=(18,10))
    fig.suptitle(f'Ref vs Pred vs |Err| (t={t_star[tmid,0]:.2f})',fontweight='bold')
    for row,(ref,pred,nm) in enumerate([(ur2d[:,tmid],u2d[:,tmid],'u'),(vr2d[:,tmid],v2d[:,tmid],'v')]):
        vmin,vmax=min(ref.min(),pred.min()),max(ref.max(),pred.max())
        for col,(d,ttl) in enumerate([(ref,f'{nm} Ref'),(pred,f'{nm} Pred'),(np.abs(ref-pred),f'{nm} |Err|')]):
            ax=axes[row,col]; kw=dict(levels=50,cmap='jet') if col<2 else dict(levels=50,cmap='hot')
            if col<2: kw.update(vmin=vmin,vmax=vmax)
            sc=ax.tricontourf(xp,yp,d,**kw); plt.colorbar(sc,ax=ax,fraction=0.046)
            ax.set_title(ttl); ax.set_aspect('equal')
    plt.tight_layout(); plt.savefig('v5_04_err.png',dpi=150); plt.close()

    snaps=[0,Nt//4,Nt//2,3*Nt//4]
    fig,axes = plt.subplots(2,len(snaps),figsize=(5*len(snaps),8))
    fig.suptitle("Fluctuation u' and v'",fontweight='bold')
    for col,ti in enumerate(snaps):
        tv=t_star[ti,0]
        for row,(f,nm) in enumerate([(u2d[:,ti]-u_mean_p.squeeze(),"u'"),(v2d[:,ti]-v_mean_p.squeeze(),"v'")]):
            ax=axes[row,col]; vlim=max(abs(f.min()),abs(f.max()))
            sc=ax.tricontourf(xp,yp,f,levels=50,cmap='RdBu_r',vmin=-vlim,vmax=vlim)
            plt.colorbar(sc,ax=ax,fraction=0.046); ax.set_title(f'{nm} t={tv:.2f}');ax.set_aspect('equal')
    plt.tight_layout(); plt.savefig('v5_05_fluct.png',dpi=150); plt.close()

    fig,axes = plt.subplots(len(snaps),3,figsize=(18,5*len(snaps)))
    fig.suptitle(f'Reconstruction  u:{errors["u"]:.2%} v:{errors["v"]:.2%} p:{errors["p"]:.2%}',fontsize=14,fontweight='bold')
    for row,ti in enumerate(snaps):
        tv=t_star[ti,0]
        for col,(f,nm) in enumerate([(u2d[:,ti],'u'),(v2d[:,ti],'v'),(p2d[:,ti],'p')]):
            ax=axes[row,col]; sc=ax.tricontourf(xp,yp,f,levels=50,cmap='jet')
            plt.colorbar(sc,ax=ax,fraction=0.046)
            if col==0: ax.scatter(X_star[pidx,0],X_star[pidx,1],c='white',edgecolors='black',s=40,zorder=5,marker='^')
            ax.set_title(f't={tv:.2f} | {nm}')
    plt.tight_layout(); plt.savefig('v5_06_pred.png',dpi=150); plt.close()
    print('可视化完成: v5_01~06_*.png')


# ════════════════════════════════════════════════════════════════
#  主流程
# ════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print('\n' + '='*60)
    print(' EveryFlow-V5: Broadband + Transient Time + Galilean Convective')
    print('='*60)

    data_dict = load_cylinder_data(mat_path, N_probes=N_PROBES, device=device)

    print(f'\n[Phase 0] 几何确认:')
    print(f'  域: x∈[{data_dict["lb"][0]:.2f}, {data_dict["ub"][0]:.2f}]  '
          f'y∈[{data_dict["lb"][1]:.2f}, {data_dict["ub"][1]:.2f}]')

    f0 = extract_strouhal_frequency(data_dict)
    print(f'  Strouhal: f₀={f0:.4f} Hz')

    probe_xy = torch.cat([data_dict['x_probes'], data_dict['y_probes']], dim=1).to(device)
    probe_um = data_dict['u_mean_probes'].to(device)
    probe_vm = data_dict['v_mean_probes'].to(device)

    model = ReynoldsDecomposedPINN(
        lb=data_dict['lb'], ub=data_dict['ub'], f0=f0,
        probe_xy=probe_xy, probe_u_mean=probe_um, probe_v_mean=probe_vm
    ).to(device)

    n_mean = sum(p.numel() for p in model.mean_net.parameters())
    n_fluc = sum(p.numel() for p in model.fluc_net.parameters())
    n_gat  = sum(p.numel() for p in model.sensor_gat.parameters())
    n_attn = sum(p.numel() for p in model.phys_attn.parameters())
    n_film = sum(sum(p.numel() for p in fg.parameters()) for fg in model.fluc_net.film_gens)
    n_total = sum(p.numel() for p in model.parameters())
    print(f'\n  MeanNet:      {n_mean:>8,} 参数')
    print(f'  FlucNet(FiLM):{n_fluc:>8,} 参数 (含 FiLM gen: {n_film:,})')
    print(f'  SensorGAT:    {n_gat:>8,} 参数')
    print(f'  PhysicsAttn:  {n_attn:>8,} 参数')
    print(f'  总参数:       {n_total:>8,}')

    trainer = ReynoldsTrainer(model, data_dict, device)
    t0_all = time.time()

    try: trainer.phase_a()
    except Exception as e: print(f'  [Phase A 异常] {e}')
    try: trainer.phase_b()
    except Exception as e: print(f'  [Phase B 异常] {e}')
    try: trainer.phase_c()
    except Exception as e: print(f'  [Phase C 异常] {e}')

    total_time = time.time() - t0_all
    print(f'\n总训练时间: {total_time:.0f}s ({total_time/60:.1f}min)')

    print('\n全场评估...')
    results = evaluate(model, data_dict, device)
    visualize_all(data_dict, results, trainer.history, model)

    torch.save({
        'errors': results['errors'], 'total_time': total_time,
        'f0': model.fluc_temporal.omega_0.item()/(2*np.pi),
        'model': model.state_dict(), 'history': trainer.history,
    }, './cylinder_pinn_v5.pt')
    print(f'\n模型已保存: ./cylinder_pinn_v5.pt')
    print(f'最终: u={results["errors"]["u"]:.4%}  v={results["errors"]["v"]:.4%}  p={results["errors"]["p"]:.4%}')
