"""Generate the 4G figures for the slides (section 4).

Creates PDF files in presentation/images/section-4:
  lte-papr-ccdf.pdf          PAPR CCDF of OFDMA vs. SC-FDMA (localized), QPSK and 16-QAM
  lte-freq-scheduling.pdf    two users' channel gains over the resource blocks and the
                             resulting frequency-selective assignment
  mimo-diversity.pdf         CDF of the combined channel gain for 1, 2 and 4 branches
  mimo-capacity.pdf          ergodic MIMO capacity vs. SNR (i.i.d. Rayleigh and correlated)
  column-array-pattern.pdf   elevation pattern of a vertical sector-antenna column with tilt
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "presentation/images/section-4"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.grid": True,
        "grid.linestyle": ":",
        "grid.alpha": 0.6,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

C_OFDM = "#1f5fa8"
C_SC = "#d9822b"
rng = np.random.default_rng(4)


def save(fig, name):
    fig.savefig(OUT / name, metadata={"CreationDate": None})
    plt.close(fig)


def qam(order, n):
    """Unit-power square QAM symbols (order 4 = QPSK, 16 = 16-QAM)."""
    m = int(np.sqrt(order))
    levels = np.arange(-(m - 1), m, 2)
    s = rng.choice(levels, n) + 1j * rng.choice(levels, n)
    return s / np.sqrt(np.mean(np.abs(levels) ** 2) * 2)


def rayleigh(*shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


# ---------------------------------------------------------------------------
# 1) PAPR CCDF: OFDMA vs. SC-FDMA with localized mapping
#    N = 512 point IFFT, M = 120 used subcarriers (10 RBs), 4x oversampling
# ---------------------------------------------------------------------------
N, M, OS, N_SYM = 512, 120, 4, 20000
FIRST = 100  # first used subcarrier (localized block)


def papr_db(order, spread):
    papr = np.empty(N_SYM)
    for i in range(N_SYM):
        d = qam(order, M)
        x_f = np.fft.fft(d) / np.sqrt(M) if spread else d
        grid = np.zeros(N * OS, complex)
        grid[FIRST : FIRST + M] = x_f
        x = np.fft.ifft(grid)
        p = np.abs(x) ** 2
        papr[i] = p.max() / p.mean()
    return 10 * np.log10(papr)


fig, ax = plt.subplots(figsize=(4.2, 2.6))
thr = np.linspace(0, 12, 241)
for order, ls, name in [(4, "-", "QPSK"), (16, "--", "16-QAM")]:
    for spread, col, label in [(False, C_OFDM, "OFDMA"), (True, C_SC, "SC-FDMA")]:
        p = papr_db(order, spread)
        ccdf = [(p > t).mean() for t in thr]
        ax.semilogy(thr, ccdf, ls, color=col, label=f"{label}, {name}")
        print(f"PAPR at CCDF 1e-3: {label:8s} {name:7s} {np.quantile(p, 0.999):5.2f} dB")
ax.set_ylim(1e-3, 1)
ax.set_xlim(0, 12)
ax.set_xlabel(r"PAPR threshold $\gamma$ [dB]")
ax.set_ylabel(r"$P(\mathrm{PAPR} > \gamma)$")
ax.legend(fontsize=7, loc="lower left")
save(fig, "lte-papr-ccdf.pdf")

# ---------------------------------------------------------------------------
# 2) Frequency-selective scheduling: two users, 25 RBs (5 MHz)
# ---------------------------------------------------------------------------
N_RB = 25
f = np.arange(N_RB * 12) * 15e-3  # subcarrier frequency in MHz


def selective_gain(delays_us, powers_db, seed):
    g = np.random.default_rng(seed)
    p = 10 ** (np.asarray(powers_db) / 10)
    a = np.sqrt(p / p.sum()) * (g.standard_normal(len(p)) + 1j * g.standard_normal(len(p))) / np.sqrt(2)
    H = (a[None, :] * np.exp(-2j * np.pi * f[:, None] * np.asarray(delays_us)[None, :])).sum(1)
    return 20 * np.log10(np.abs(H) + 1e-6)


delays = [0, 0.3, 0.7, 1.1, 1.7, 2.5]
pdp = [0, -1, -3, -5, -8, -12]
hA = selective_gain(delays, pdp, 11) + 2
hB = selective_gain(delays, pdp, 23)
rbA = hA.reshape(N_RB, 12).mean(1)
rbB = hB.reshape(N_RB, 12).mean(1)
userA = rbA >= rbB

fig, ax = plt.subplots(figsize=(4.6, 2.3))
ax.plot(f, hA, color=C_OFDM, label="user A")
ax.plot(f, hB, color=C_SC, label="user B")
ylo = min(hA.min(), hB.min()) - 6
for r in range(N_RB):
    ax.add_patch(
        plt.Rectangle(
            (r * 0.18, ylo), 0.18, 3, color=C_OFDM if userA[r] else C_SC, alpha=0.8, linewidth=0
        )
    )
ax.set_xlim(0, N_RB * 0.18)
ax.set_ylim(ylo, max(hA.max(), hB.max()) + 2)
ax.set_xlabel(r"$f$ [MHz] (25 resource blocks of 180 kHz)")
ax.set_ylabel(r"$|H(f)|^2$ [dB]")
ax.legend(fontsize=7, loc="upper right", ncol=2)
save(fig, "lte-freq-scheduling.pdf")

# ---------------------------------------------------------------------------
# 3) Diversity: CDF of the combined gain (MRC over L independent branches)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.8, 2.5))
x_db = np.linspace(-30, 10, 400)
for L, col in [(1, "black"), (2, C_OFDM), (4, C_SC)]:
    g = (np.abs(rayleigh(200000, L)) ** 2).sum(1) / L  # normalized to the same mean
    g_db = 10 * np.log10(g)
    ax.semilogy(x_db, [(g_db < x).mean() for x in x_db], color=col, label=f"{L} branch" + ("es" if L > 1 else ""))
    print(f"P(gain < -10 dB), L={L}: {(g_db < -10).mean():.4f}")
ax.set_ylim(1e-4, 1)
ax.set_xlim(-30, 8)
ax.set_xlabel("combined channel gain [dB]")
ax.set_ylabel("probability (gain $<$ abscissa)")
ax.legend(fontsize=7, loc="lower right")
save(fig, "mimo-diversity.pdf")

# ---------------------------------------------------------------------------
# 4) Ergodic MIMO capacity vs. SNR
# ---------------------------------------------------------------------------
def capacity(nt, nr, snr_db, rho=0.0, n=4000):
    """Ergodic capacity with equal power per transmit antenna, Kronecker correlation."""
    snr = 10 ** (snr_db / 10)
    def corr(k):
        R = rho ** np.abs(np.subtract.outer(np.arange(k), np.arange(k)))
        return np.linalg.cholesky(R + 1e-12 * np.eye(k))
    Lr, Lt = corr(nr), corr(nt)
    H = Lr @ rayleigh(n, nr, nt) @ Lt.T
    G = np.eye(nr) + snr / nt * H @ np.conj(np.transpose(H, (0, 2, 1)))
    return np.mean(np.log2(np.real(np.linalg.det(G))))


snr_axis = np.arange(-5, 31, 2.5)
fig, ax = plt.subplots(figsize=(4.0, 2.7))
for nt, nr, rho, col, ls, lab in [
    (1, 1, 0, "black", "-", r"$1\times1$"),
    (1, 2, 0, "gray", "--", r"$1\times2$"),
    (2, 2, 0, C_OFDM, "-", r"$2\times2$"),
    (2, 2, 0.95, C_OFDM, ":", r"$2\times2$, $\rho=0.95$"),
    (4, 4, 0, C_SC, "-", r"$4\times4$"),
]:
    c = [capacity(nt, nr, s, rho) for s in snr_axis]
    ax.plot(snr_axis, c, ls, color=col, label=lab)
    print(f"C at 20 dB {lab:28s}: {capacity(nt, nr, 20, rho):5.2f} bit/s/Hz")
ax.set_xlabel("SNR [dB]")
ax.set_ylabel("capacity [bit/s/Hz]")
ax.set_xlim(-5, 30)
ax.legend(fontsize=7, loc="upper left")
save(fig, "mimo-capacity.pdf")

# ---------------------------------------------------------------------------
# 5) Vertical column of a sector antenna: 10 elements, d = 0.8 lambda, tilt
# ---------------------------------------------------------------------------
N_EL, D_EL = 10, 0.8
theta = np.radians(np.linspace(-90, 90, 3601))  # elevation, positive = below horizon


def column_af(tilt_deg):
    n = np.arange(N_EL)
    psi = 2 * np.pi * D_EL * (np.sin(theta)[:, None] - np.sin(np.radians(tilt_deg)))
    af = np.abs(np.exp(1j * psi * n[None, :]).sum(1)) / N_EL
    elem = np.cos(theta) ** 1.5  # simple element (dipole + reflector) pattern
    return 20 * np.log10(af * elem + 1e-6)


fig, ax = plt.subplots(figsize=(4.2, 2.4))
for tilt, col in [(0, "gray"), (6, C_OFDM)]:
    ax.plot(np.degrees(theta), column_af(tilt), color=col, label=f"electrical tilt {tilt}$^\\circ$")
ax.set_xlim(-30, 40)
ax.set_ylim(-40, 2)
ax.set_xlabel(r"elevation below horizon [$^\circ$]")
ax.set_ylabel("gain [dB]")
ax.legend(fontsize=7, loc="lower right")
g_lin = 10 ** (column_af(0) / 10)
hp = np.degrees(theta)[g_lin >= 0.5]
print(f"column: vertical HPBW = {hp.max() - hp.min():.1f} deg, array gain = {10*np.log10(N_EL):.1f} dB")
save(fig, "column-array-pattern.pdf")
