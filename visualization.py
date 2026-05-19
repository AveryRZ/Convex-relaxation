import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import rcParams
from matplotlib.patches import FancyArrowPatch

# ── LaTeX-style font settings ─────────────────────────────────────────────────
rcParams.update({
    'text.usetex': False,
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'legend.fontsize': 9,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.edgecolor': 'black',
    'axes.linewidth': 0.8,
    'grid.color': '#CCCCCC',
    'grid.linewidth': 0.5,
    'grid.linestyle': '-',
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 4,
    'ytick.major.size': 4,
})

fig = plt.figure(figsize=(16, 9))
fig.patch.set_facecolor('white')

# ── subtitle helper ───────────────────────────────────────────────────────────
def panel_label(ax, text, x=0.5, y=1.13):
    ax.set_title(text, pad=6, fontsize=11, fontweight='normal',
                 fontfamily='serif')

# ══════════════════════════════════════════════════════════════════════════════
# ROW 1 — Three non-convex sources
# ══════════════════════════════════════════════════════════════════════════════

# ── (a) Bilinear voltage product  |Vi|·|Vj|  ─────────────────────────────────
ax1 = fig.add_subplot(2, 3, 1, projection='3d')

vi = np.linspace(0.90, 1.10, 45)
vj = np.linspace(0.90, 1.10, 45)
VI, VJ = np.meshgrid(vi, vj)
Z = VI * VJ

from matplotlib.colors import Normalize
from matplotlib.cm import cool
norm = Normalize(vmin=Z.min(), vmax=Z.max())
facecolors = cool(norm(Z))

ax1.plot_surface(VI, VJ, Z, facecolors=facecolors,
                 linewidth=0.25, edgecolor='white',
                 alpha=0.92, rstride=2, cstride=2)

# chord (non-convex evidence)
vi_c = np.linspace(0.90, 1.10, 40)
vj_c = np.linspace(1.10, 0.90, 40)
ax1.plot(vi_c, vj_c, vi_c * vj_c,
         color='#CC0000', lw=1.8, ls='--', zorder=10, label='chord')

ax1.set_xlabel('$|V_i|$', labelpad=1)
ax1.set_ylabel('$|V_j|$', labelpad=1)
ax1.set_zlabel('$|V_i||V_j|$', labelpad=1)
ax1.set_xticks([0.9, 1.0, 1.1]); ax1.set_yticks([0.9, 1.0, 1.1])
ax1.set_zticks([0.96, 1.00, 1.04])
ax1.tick_params(labelsize=7.5, pad=0.5)
ax1.view_init(elev=28, azim=-50)
ax1.xaxis.pane.fill = ax1.yaxis.pane.fill = ax1.zaxis.pane.fill = False
for pane in [ax1.xaxis.pane, ax1.yaxis.pane, ax1.zaxis.pane]:
    pane.set_edgecolor('#BBBBBB')
ax1.grid(True, linewidth=0.35)
panel_label(ax1, '(a) Non-convex: bilinear $|V_i||V_j|$\n'
                  r'(AC branch power flow)')

# ── (b) PST: P_ij(alpha) non-convex ──────────────────────────────────────────
ax2 = fig.add_subplot(2, 3, 2)

alpha_deg = np.linspace(-30, 30, 400)
alpha_rad = np.deg2rad(alpha_deg)
g, b, Vi_v, Vj_v, t, theta0 = 1.0, 3.0, 1.0, 1.0, 1.0, 0.05

Pij = (g*(Vi_v/t)**2
       - g*(Vi_v/t)*Vj_v*np.cos(theta0 - alpha_rad)
       - b*(Vi_v/t)*Vj_v*np.sin(theta0 - alpha_rad))

P_ends   = np.interp([-30, 30], alpha_deg, Pij)
chord_y  = np.interp(alpha_deg, [-30, 30], P_ends)

ax2.plot(alpha_deg, Pij, color='#1A3A8F', lw=2.0, label='$P_{ij}(\\alpha)$')
ax2.plot([-30, 30], P_ends, color='#CC0000', lw=1.6, ls='--', label='chord')
ax2.fill_between(alpha_deg, Pij, chord_y,
                 where=(Pij > chord_y),
                 color='#FFCCCC', alpha=0.55, label='non-convex gap')

ax2.set_xlabel('$\\alpha$ (deg)')
ax2.set_ylabel('$P_{ij}$ (pu)')
ax2.set_xticks([-30, -15, 0, 15, 30])
ax2.legend(loc='lower left', framealpha=0.9, edgecolor='#AAAAAA')
ax2.grid(True)
panel_label(ax2, '(b) Non-convex: PST angle coupling\n'
                  r'$P_{ij}(\alpha)$ — bilinear in $t_{ij},\alpha_{ij}$')

# ── (c) Converter loss equality (non-convex) ──────────────────────────────────
ax3 = fig.add_subplot(2, 3, 3)

phi = np.linspace(0, 2*np.pi, 500)
a_l, b_l, c_l = 0.01, 0.02, 0.05
I_op   = 0.85
loss   = a_l + b_l*I_op + c_l*I_op**2
P_nc   = (1.0 - loss*(1 + 0.3*np.cos(phi))) * np.cos(phi)
Q_nc   = (1.0 - loss*(1 + 0.3*np.cos(phi))) * np.sin(phi)
P_circ = np.cos(phi); Q_circ = np.sin(phi)

ax3.plot(P_circ, Q_circ, color='#AAAAAA', lw=1.2, ls=':', label='unit circle')
ax3.plot(P_nc, Q_nc, color='#CC0000', lw=2.0, ls='--',
         label='loss equality\n(non-convex)')
ax3.fill(P_nc, Q_nc, color='#FFE0E0', alpha=0.45)

ax3.set_xlabel('$P^{ac}$'); ax3.set_ylabel('$Q^{ac}$')
ax3.set_aspect('equal')
ax3.set_xlim(-1.35, 1.35); ax3.set_ylim(-1.35, 1.35)
ax3.set_xticks([-1, 0, 1]); ax3.set_yticks([-1, 0, 1])
ax3.legend(loc='lower right', framealpha=0.9, edgecolor='#AAAAAA')
ax3.grid(True)
panel_label(ax3, '(c) Non-convex: converter loss equality\n'
                  r'$P^{ac}_c + P^{dc}_c = P^{loss}_c$')

# ══════════════════════════════════════════════════════════════════════════════
# ROW 2 — Three convexifications & their solution-space impact
# ══════════════════════════════════════════════════════════════════════════════

# ── (d) SOC relaxation: equality → inequality in (W^R, W^I) plane ─────────────
ax4 = fig.add_subplot(2, 3, 4)

theta_s = np.linspace(0, 2*np.pi, 500)
r_eq    = 1.0   # fixed W_i·W_j = 1

# original equality: circle boundary only
ax4.plot(r_eq*np.cos(theta_s), r_eq*np.sin(theta_s),
         color='#CC0000', lw=2.2, ls='-',
         label='Equality $(W^R)^2+(W^I)^2=W_iW_j$\n(non-convex, 1-D manifold)')

# SOC relaxation: filled disk
ax4.fill(r_eq*np.cos(theta_s), r_eq*np.sin(theta_s),
         color='#C8DCFF', alpha=0.55)
ax4.plot(r_eq*np.cos(theta_s), r_eq*np.sin(theta_s),
         color='#1A3A8F', lw=2.2,
         label='SOC inequality $\\leq$ (convex, 2-D disk)')

# extra interior points gained by relaxation
rng = np.random.default_rng(42)
for _ in range(18):
    r_pt = rng.uniform(0.0, 0.88)
    t_pt = rng.uniform(0, 2*np.pi)
    ax4.scatter(r_pt*np.cos(t_pt), r_pt*np.sin(t_pt),
                color='#1A3A8F', s=22, zorder=5, alpha=0.7)

ax4.annotate('Extra feasible\npoints (relaxation)',
             xy=(0.35, 0.38), xytext=(0.62, 0.70),
             fontsize=8.5, color='#1A3A8F',
             arrowprops=dict(arrowstyle='->', color='#1A3A8F', lw=1.1))

ax4.set_xlabel('$W^R_{ij} = |V_i||V_j|\\cos\\theta_{ij}$')
ax4.set_ylabel('$W^I_{ij} = |V_i||V_j|\\sin\\theta_{ij}$')
ax4.set_aspect('equal')
ax4.set_xlim(-1.45, 1.45); ax4.set_ylim(-1.45, 1.45)
ax4.set_xticks([-1, 0, 1]); ax4.set_yticks([-1, 0, 1])
ax4.legend(loc='lower right', framealpha=0.92,
           edgecolor='#AAAAAA', fontsize=8.5)
ax4.grid(True)
panel_label(ax4, '(d) SOC relaxation (AC branch)\n'
                  r'Equality $\to$ Inequality: solution space expands')

# ── (e) McCormick + lifted cuts for PST bilinear  z = t·W^R ──────────────────
ax5 = fig.add_subplot(2, 3, 5)

t_vals  = np.linspace(0.5, 1.5, 400)
WR_val  = 1.0
z_exact = t_vals * WR_val          # true bilinear (non-convex)

# McCormick envelope bounds (t in [0.5,1.5], W^R in [0.8,1.2])
t_lo, t_hi   = 0.5, 1.5
WR_lo, WR_hi = 0.8, 1.2

mc_upper1 = t_hi  * WR_val + t_vals * WR_hi - t_hi  * WR_hi   # MC upper 1
mc_upper2 = t_lo  * WR_val + t_vals * WR_lo - t_lo  * WR_lo   # MC upper 2
mc_lower1 = t_lo  * WR_val + t_vals * WR_hi - t_lo  * WR_hi   # MC lower 1
mc_lower2 = t_hi  * WR_val + t_vals * WR_lo - t_hi  * WR_lo   # MC lower 2

mc_upper = np.minimum(mc_upper1, mc_upper2)
mc_lower = np.maximum(mc_lower1, mc_lower2)

# lifted-cut tighter bounds from Eq.(29-30) of the paper
lift_upper = t_hi  * WR_val * np.ones_like(t_vals)   # W_i / t_min (proxy)
lift_lower = t_lo  * WR_val * np.ones_like(t_vals)   # W_i / t_max (proxy)

ax5.plot(t_vals, z_exact,
         color='#CC0000', lw=2.2, label='Bilinear $z=t_{ij}\\cdot W^R_{ij}$ (non-convex)')
ax5.fill_between(t_vals, mc_lower, mc_upper,
                 color='#C8FFD8', alpha=0.55, label='McCormick envelope (convex)')
ax5.plot(t_vals, mc_upper, color='#1A7A40', lw=1.4, ls='--')
ax5.plot(t_vals, mc_lower, color='#1A7A40', lw=1.4, ls='--',
         label='McCormick bounds')
ax5.fill_between(t_vals, lift_lower, lift_upper,
                 color='#9B59B6', alpha=0.18,
                 label='Lifted cuts — tighter region')
ax5.plot(t_vals, lift_upper, color='#6C3483', lw=1.4, ls=':')
ax5.plot(t_vals, lift_lower, color='#6C3483', lw=1.4, ls=':',
         label='Lifted-cut bounds (Eq. 29–32)')

ax5.set_xlabel('Tap ratio $t_{ij}$')
ax5.set_ylabel('$z = t_{ij}\\cdot W^R_{ij}$')
ax5.set_xlim(0.48, 1.52)
ax5.legend(loc='upper left', framealpha=0.92,
           edgecolor='#AAAAAA', fontsize=8.2)
ax5.grid(True)
panel_label(ax5, '(e) McCormick + lifted cuts (PST)\n'
                  r'Bilinear $\to$ convex envelope: solution space shrinks toward exact')

# ── (f) Converter SOC reformulation: disk vs distorted loss curve ─────────────
ax6 = fig.add_subplot(2, 3, 6)

phi = np.linspace(0, 2*np.pi, 500)

# non-convex loss equality (same as panel c)
P_nc = (1.0 - loss*(1 + 0.3*np.cos(phi))) * np.cos(phi)
Q_nc = (1.0 - loss*(1 + 0.3*np.cos(phi))) * np.sin(phi)

# SOC convex disk  (P^ac)^2 + (Q^ac)^2 <= S_rated^2
S_r  = 1.0
P_soc = S_r * np.cos(phi)
Q_soc = S_r * np.sin(phi)

ax6.fill(P_soc, Q_soc, color='#C8DCFF', alpha=0.45, zorder=1)
ax6.plot(P_soc, Q_soc, color='#1A3A8F', lw=2.2,
         label='SOC disk (convex)\n$(P^{ac})^2+(Q^{ac})^2\\leq S^2$', zorder=3)
ax6.plot(P_nc, Q_nc, color='#CC0000', lw=1.8, ls='--',
         label='Loss equality (non-convex)', zorder=4)
ax6.fill(P_nc, Q_nc, color='white', alpha=1.0, zorder=2)  # white-out interior
ax6.fill(P_nc, Q_nc, color='#FFE0E0', alpha=0.50, zorder=2)

# arrow showing "relaxation gap"
ax6.annotate('', xy=(0.72, 0.62), xytext=(0.88, 0.45),
             arrowprops=dict(arrowstyle='<->', color='#555555', lw=1.2))
ax6.text(0.78, 0.68, 'relaxation\ngap', fontsize=8, color='#555555', ha='center')

ax6.set_xlabel('$P^{ac}$'); ax6.set_ylabel('$Q^{ac}$')
ax6.set_aspect('equal')
ax6.set_xlim(-1.35, 1.35); ax6.set_ylim(-1.35, 1.35)
ax6.set_xticks([-1, 0, 1]); ax6.set_yticks([-1, 0, 1])
ax6.legend(loc='lower right', framealpha=0.92,
           edgecolor='#AAAAAA', fontsize=8.5)
ax6.grid(True)
panel_label(ax6, '(f) SOC reformulation (converter)\n'
                  r'Loss equality $\to$ convex disk: solution space expands')

# ── row labels ────────────────────────────────────────────────────────────────
fig.text(0.01, 0.74, 'Non-convex\nexpressions',
         fontsize=10, fontweight='bold', color='#CC0000',
         va='center', ha='left', rotation=90)
fig.text(0.01, 0.27, 'Convexification\n& impact',
         fontsize=10, fontweight='bold', color='#1A3A8F',
         va='center', ha='left', rotation=90)

# ── dividing line between rows ────────────────────────────────────────────────
fig.add_artist(plt.Line2D([0.04, 0.98], [0.50, 0.50],
                           transform=fig.transFigure,
                           color='#AAAAAA', lw=1.0, ls='--'))

plt.tight_layout(rect=[0.04, 0.0, 1.0, 1.0], pad=1.6,
                 h_pad=3.2, w_pad=2.2)
plt.savefig('task2_convexification_clean.png', dpi=180,
            bbox_inches='tight', facecolor='white')
plt.show()
print("Saved → task2_convexification_clean.png")
