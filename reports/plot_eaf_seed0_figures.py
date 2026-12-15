"""Generate MATLAB-styled 300-DPI publication figures for EAF Seed-0 report."""
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / 'eaf_seed0_data_20261210.json'
OUT_DIR = ROOT / 'figures_eaf_seed0_20261210'
OUT_DIR.mkdir(parents=True, exist_ok=True)

D = json.loads(DATA_PATH.read_text(encoding='utf-8'))

# MATLAB-style visual defaults + Windows CJK fonts
plt.rcParams.update({
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'font.size': 10.5,
    'axes.titlesize': 12,
    'axes.titleweight': 'bold',
    'axes.labelsize': 11,
    'axes.linewidth': 1.0,
    'axes.grid': True,
    'grid.linestyle': '--',
    'grid.alpha': 0.45,
    'legend.framealpha': 0.92,
    'legend.edgecolor': '#CCCCCC',
    'lines.linewidth': 2.2,
    'lines.markersize': 6.5,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

C_GRAY = '#737373'
C_BLUE = '#0072BD'    # MATLAB default blue  (E_s0)
C_ORANGE = '#D95319'  # MATLAB default orange (A_s0)
C_GREEN = '#228B22'   # Forest green          (F_s0)
C_PURPLE = '#7E2F8E'  # MATLAB default purple (F_s0 L2/L3)
C_AMBER = '#EDB120'   # MATLAB default amber  (Smoke 5e-5)

# -------------------- Fig 1: 274-Task Blind Eval --------------------
fig, ax = plt.subplots(figsize=(9.8, 5.1))
keys = ['0k', 'E_s0@128', 'A_s0@128', 'F_s0@128']
labels = ['0k 基线\n(未训练)', 'E@128\n(纯 Root-GRPO)', 'A@128\n(盲分叉 + 反向OPD)', 'F@128\n(2v2教师干预 + 对比OPD)']
es = D['eval_summary']
all_r = [100 * es[k]['all_won'] / es[k]['all_n'] for k in keys]
seen_r = [100 * es[k]['seen_won'] / es[k]['seen_n'] for k in keys]
unseen_r = [100 * es[k]['unseen_won'] / es[k]['unseen_n'] for k in keys]

x = np.arange(len(keys))
w = 0.25
b1 = ax.bar(x - w, all_r, w, label='总集 All (274题)', color='#2E5B9A', edgecolor='black', linewidth=0.6)
b2 = ax.bar(x, seen_r, w, label='valid_seen (140题)', color='#5DA5DA', edgecolor='black', linewidth=0.6)
b3 = ax.bar(x + w, unseen_r, w, label='valid_unseen OOD (134题)', color=C_ORANGE, edgecolor='black', linewidth=0.6)

for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f'{h:.1f}%',
                ha='center', va='bottom', fontsize=8.8, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 80)
ax.set_ylabel('贪心盲评胜率 (%)')
ax.set_title('ALFWorld 274 题确定性盲评对比（Seed 0，等样本 128 森林，lr = 1e-4）')
ax.legend(loc='upper left', frameon=True, fontsize=9.2)

callout = (
    '配对 McNemar 精确检验 (274题):\n'
    '• A vs E: +10.22 pp (p = 3.1e-4)\n'
    '• F vs E: +19.71 pp (p < 1e-9)\n'
    '• F vs A:  +9.49 pp (p = 8.6e-4)\n'
    '• Unseen F vs A: +14.93 pp (p = 3.2e-4)'
)
ax.text(0.985, 0.965, callout, transform=ax.transAxes, ha='right', va='top', fontsize=8.6,
        bbox=dict(boxstyle='round,pad=0.45', facecolor='#F8F9FA', edgecolor='#AAAAAA'))

fig.savefig(OUT_DIR / 'fig1_blind_eval_274_seen_unseen.png')
plt.close(fig)

# -------------------- Fig 2: Training Win-Rate & Rescue/Mixed Curves --------------------
xQ = np.array([16, 48, 80, 112])
qLabels = ['F 1-32\n(upd 1-8)', 'F 33-64\n(upd 9-16)', 'F 65-96\n(upd 17-24)', 'F 97-128\n(upd 25-32)']
eUps = D['E_s0']['updates'][:32]
aUps = D['A_s0']['updates']
fUps = D['F_s0']['updates']

eLeafQ, aTrunkQ, fTrunkQ, fTLeafQ = [], [], [], []
aResQ, fResQ, aMixQ, fMixQ = [], [], [], []
for q in range(4):
    blk_e = eUps[q*8:(q+1)*8]
    blk_a = aUps[q*8:(q+1)*8]
    blk_f = fUps[q*8:(q+1)*8]
    eLeafQ.append(100 * mean(u['leaf_success_rate'] for u in blk_e))
    afms = [fm for u in blk_a for fm in u['forest_metrics']]
    ffms = [fm for u in blk_f for fm in u['forest_metrics']]
    aTrunkQ.append(100 * mean(fm['rewards'][0] for fm in afms))
    fTrunkQ.append(100 * mean(fm['rewards'][0] for fm in ffms))
    fTLeafQ.append(100 * mean((fm['rewards'][2] + fm['rewards'][3]) / 2 for fm in ffms))
    aMixQ.append(100 * mean(len(set(fm['rewards'])) > 1 for fm in afms))
    fMixQ.append(100 * mean(len(set(fm['rewards'])) > 1 for fm in ffms))
    aq = sum(fm['qualifying'] for fm in afms)
    ar = sum(fm['rescued'] for fm in afms)
    fq = sum(fm['qualifying'] for fm in ffms)
    fr = sum(fm['rescued'] for fm in ffms)
    aResQ.append(100 * ar / max(1, aq))
    fResQ.append(100 * fr / max(1, fq))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7))

ax1.plot(xQ, eLeafQ, '-s', color=C_BLUE, label='E_s0 盲叶胜率 (纯GRPO)')
ax1.plot(xQ, aTrunkQ, '-^', color=C_ORANGE, label='A_s0 盲主干胜率 (盲分叉+OPD)')
ax1.plot(xQ, fTrunkQ, '-o', color=C_GREEN, label='F_s0 盲主干胜率 (2v2教师干预)')
ax1.plot(xQ, fTLeafQ, '--d', color=C_PURPLE, label='F_s0 教师干预叶 L2/L3 胜率')
for xi, yi in zip(xQ, fTLeafQ):
    ax1.annotate(f'{yi:.1f}%', (xi, yi), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=8.5, color=C_PURPLE, fontweight='bold')
for xi, yi in zip(xQ, eLeafQ):
    ax1.annotate(f'{yi:.1f}%', (xi, yi), textcoords='offset points', xytext=(0, -13), ha='center', fontsize=8.3, color=C_BLUE)
ax1.set_xticks(xQ)
ax1.set_xticklabels(qLabels)
ax1.set_ylim(18, 76)
ax1.set_xlabel('训练阶段（同任务流，每段 32 森林 / 8 Updates）')
ax1.set_ylabel('On-Policy 胜率 (%)')
ax1.set_title('(a) 训练胜率爬坡与教师分支收益曲线')
ax1.legend(loc='upper left', fontsize=8.8)

ax2.plot(xQ, fResQ, '-o', color=C_GREEN, label='F_s0 全输救回率 (K_S=0 → mixed)')
ax2.plot(xQ, aResQ, '-^', color=C_ORANGE, label='A_s0 全输救回率 (盲分支对照)')
ax2.plot(xQ, fMixQ, '--s', color=C_PURPLE, label='F_s0 4叶混合森林率')
ax2.plot(xQ, aMixQ, ':d', color=C_GRAY, label='A_s0 4叶混合森林率')
ax2.axhline(25, color='#C62828', linestyle='--', linewidth=1.3, label='25% 救回率目标线')
for idx_q, (xi, yi) in enumerate(zip(xQ, fResQ)):
    dy = -15 if idx_q >= 2 else 8
    ax2.annotate(f'{yi:.1f}%', (xi, yi), textcoords='offset points', xytext=(0, dy),
                 ha='center', fontsize=8.5, color=C_GREEN, fontweight='bold')
for idx_q in (2, 3):
    ax2.annotate(f'{fMixQ[idx_q]:.1f}%', (xQ[idx_q], fMixQ[idx_q]), textcoords='offset points',
                 xytext=(0, 8), ha='center', fontsize=8.4, color=C_PURPLE, fontweight='bold')
ax2.set_xticks(xQ)
ax2.set_xticklabels(qLabels)
ax2.set_ylim(-3, 52)
ax2.set_xlabel('训练阶段（每段 32 森林 / 8 Updates）')
ax2.set_ylabel('比例 (%)')
ax2.set_title('(b) 全输救回率与 4 叶混合率轨迹')
ax2.legend(loc='upper left', fontsize=8.4)

fig.tight_layout()
fig.savefig(OUT_DIR / 'fig2_training_and_rescue_curves.png')
plt.close(fig)

# -------------------- Fig 3: Probe KL & Entropy Trajectory --------------------
ePm = [x for x in D['E_s0']['probe'] if x['forests'] <= 128]
aPm = D['A_s0']['probe']
fPm = D['F_s0']['probe']
s5Pm = D['smoke_lr_5e5']['probe']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))

ax1.plot([x['forests'] for x in ePm], [x['kl_from_init'] for x in ePm], '-s', color=C_BLUE, label='E_s0 (1e-4 纯GRPO)')
ax1.plot([x['forests'] for x in s5Pm], [x['kl_from_init'] for x in s5Pm], ':v', color=C_AMBER, label='Smoke 5e-5 (纯GRPO)')
ax1.plot([x['forests'] for x in aPm], [x['kl_from_init'] for x in aPm], '-^', color=C_ORANGE, label='A_s0 (盲分叉+OPD)')
ax1.plot([x['forests'] for x in fPm], [x['kl_from_init'] for x in fPm], '-o', color=C_GREEN, label='F_s0 (2v2教师干预)')
ax1.set_xlim(-4, 134)
ax1.set_xlabel('累计训练森林数 (Forests)')
ax1.set_ylabel('Probe KL(π_θ || π_0)')
ax1.set_title('(a) 固定探针集策略移动幅度 KL 折线图')
ax1.legend(loc='upper left', fontsize=8.8)

ax2.semilogy([x['forests'] for x in ePm], [x['action_entropy'] for x in ePm], '-s', color=C_BLUE, label='E_s0 (1e-4 纯GRPO)')
ax2.semilogy([x['forests'] for x in aPm], [x['action_entropy'] for x in aPm], '-^', color=C_ORANGE, label='A_s0 (纯反向KL: 跌至 7.6e-6)')
ax2.semilogy([x['forests'] for x in fPm], [x['action_entropy'] for x in fPm], '-o', color=C_GREEN, label='F_s0 (前向+反向KL: 2.77e-4, 36.4× A)')
ax2.axhline(ePm[0]['action_entropy'], color='#333333', linestyle='--', linewidth=1.1, label='0k 初始熵 (1.49e-4)')
ax2.annotate('36.4× 更高熵\n避免模式坍塌', xy=(128, fPm[-1]['action_entropy']), xytext=(82, 7.5e-4),
             arrowprops=dict(arrowstyle='->', color=C_GREEN, lw=1.4), fontsize=8.8, color=C_GREEN, fontweight='bold')
ax2.annotate('熵坍塌至\n初始 5%', xy=(128, aPm[-1]['action_entropy']), xytext=(82, 1.3e-5),
             arrowprops=dict(arrowstyle='->', color=C_ORANGE, lw=1.4), fontsize=8.8, color=C_ORANGE, fontweight='bold')
ax2.set_xlim(-4, 134)
ax2.set_ylim(3e-6, 1.0e-2)
ax2.set_xlabel('累计训练森林数 (Forests)')
ax2.set_ylabel('Probe Action 熵 H(π_θ) [对数坐标]')
ax2.set_title('(b) 固定探针集动作策略熵轨迹（对数坐标）')
ax2.legend(loc='lower left', fontsize=8.2)

fig.tight_layout()
fig.savefig(OUT_DIR / 'fig3_probe_kl_and_entropy_dynamics.png')
plt.close(fig)

# -------------------- Fig 4: 6-Family Breakdown --------------------
short_fam = ['look_in_light', 'pick_simple', 'pick_clean', 'pick_cool', 'pick_heat', 'pick_two']
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
for ax, sp_key, title in [
    (ax1, 'all', '(a) 总集 274 题六大任务族胜率 (%)'),
    (ax2, 'valid_unseen', '(b) valid_unseen 134 题 OOD 六大任务族胜率 (%)'),
]:
    fr = D['family_rates'][sp_key]
    x = np.arange(len(short_fam))
    w = 0.20
    ax.bar(x - 1.5*w, fr['0k'], w, label='0k 基线', color=C_GRAY, edgecolor='black', linewidth=0.5)
    ax.bar(x - 0.5*w, fr['E_s0@128'], w, label='E@128', color=C_BLUE, edgecolor='black', linewidth=0.5)
    ax.bar(x + 0.5*w, fr['A_s0@128'], w, label='A@128', color=C_ORANGE, edgecolor='black', linewidth=0.5)
    ax.bar(x + 1.5*w, fr['F_s0@128'], w, label='F@128', color=C_GREEN, edgecolor='black', linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(short_fam, rotation=20, ha='right')
    ax.set_ylim(0, 105)
    ax.set_ylabel('胜率 (%)')
    ax.set_title(title)
    if sp_key == 'all':
        ax.legend(loc='upper right', fontsize=8.8)

fig.tight_layout()
fig.savefig(OUT_DIR / 'fig4_family_breakdown_unseen_and_all.png')
plt.close(fig)

print('Rendered 4 figures in', OUT_DIR)
