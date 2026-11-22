"""Generate the OFDM figures for the slides (section 3).

Creates PDF files in presentation/images/section-3:
  ofdm-cir.pdf             idealized four-path channel impulse response
  ofdm-bpsk-streams.pdf    two BPSK streams with short and long symbol duration
  ofdm-isi-stream1.pdf     path contributions and received signal, short symbols
  ofdm-isi-stream2.pdf     path contributions and received signal, long symbols
  ofdm-pdp.pdf             exponential power delay profile (COST 207 TU like)
  ofdm-freq-interp-*.pdf   symbol duration vs. occupied part of |H(f)|^2
  ofdm-mc-solution.pdf     single carrier vs. multicarrier on a selective channel
  ofdm-subcarriers.pdf     orthogonal sinc^2 subcarrier spectra
  ofdm-psd.pdf             total OFDM power spectral density
  ofdm-subcarrier-zeros.pdf amplitude spectra: each carrier sits on the zeros of the others
  ofdm-sync-cp-corr.pdf    CP autocorrelation: peaks at symbol starts, phase gives the CFO
  ofdm-papr-envelope.pdf   time-domain power of OFDM vs. DFT-spread OFDM
  ofdm-ad-samples.pdf      subcarriers, continuous OFDM symbol and IFFT samples
  ofdm-ad-dac-spectrum.pdf periodic spectrum at the DAC, N = K vs. N > K
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "presentation/images/section-3"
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

# Idealized multipath channel: delays in us, real amplitudes
DELAYS = np.array([0.0, 5.0, 34.0, 58.0])
GAINS = np.array([1.0, 0.8, -0.7, 0.25])
PATH_COLORS = ["#000000", "#5c3a21", "#a0603a", "#e8935a"]

DT = 0.25  # time resolution in us
rng = np.random.default_rng(7)


def save(fig, name):
    fig.savefig(OUT / name, metadata={"CreationDate": None})
    plt.close(fig)


def bpsk(bits, ts, t):
    """BPSK with half-sine pulses of duration ts, bit 1 -> +1, bit 0 -> -1."""
    idx = np.minimum((t // ts).astype(int), len(bits) - 1)
    sym = 2 * np.asarray(bits)[idx] - 1
    return sym * np.sin(np.pi * (t % ts) / ts)


def delayed(x, delay):
    n = int(round(delay / DT))
    return np.concatenate([np.zeros(n), x[: len(x) - n]])


# 1) Channel impulse response
fig, ax = plt.subplots(figsize=(4.2, 1.6))
for d, g, c in zip(DELAYS, GAINS, PATH_COLORS):
    ax.plot([d, d], [0, g], color=c, linewidth=2.5)
    ax.plot(d, g, "o", color=c, markersize=5, markerfacecolor="white", markeredgewidth=2)
ax.axhline(0, color="gray", linewidth=0.8)
ax.set_xlim(-2, 100)
ax.set_ylim(-1.1, 1.1)
ax.set_xlabel(r"$t$ [$\mu$s]")
ax.set_ylabel(r"$h(t)$")
save(fig, "ofdm-cir.pdf")

# 2) Two BPSK streams
T_END = 1530.0
t = np.arange(0, T_END, DT)
TS1, TS2 = 15.0, 510.0
bits1 = rng.integers(0, 2, int(np.ceil(T_END / TS1)))
bits2 = np.array([1, 0, 0])
x1 = bpsk(bits1, TS1, t)
x2 = bpsk(bits2, TS2, t)

fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.6, 2.6), sharex=True)
a1.plot(t, x1, color="#1a9988", linewidth=0.8)
a1.set_ylabel(r"$x_1(t)$")
a2.plot(t, x2, color="#3aaee0", linewidth=1.5)
for k, b in enumerate(bits2):
    a2.text((k + 0.5) * TS2, -0.5 if b == 0 else 0.5, str(b), ha="center", va="center")
a2.set_ylabel(r"$x_2(t)$")
a2.set_xlabel(r"$t$ [$\mu$s]")
for a in (a1, a2):
    a.set_xlim(0, T_END)
    a.set_ylim(-1.2, 1.2)
save(fig, "ofdm-bpsk-streams.pdf")


# 3) ISI on both streams: individual path contributions and their sum
def isi_figure(x, t_max, name, label):
    n = int(t_max / DT)
    tt = t[:n]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.6, 2.8), sharex=True)
    y = np.zeros_like(x)
    for d, g, c in zip(DELAYS, GAINS, PATH_COLORS):
        contrib = g * delayed(x, d)
        y += contrib
        a1.plot(tt, contrib[:n], color=c, linewidth=1.2)
    a1.set_ylim(-1.2, 1.2)
    a1.set_ylabel("paths")
    a2.plot(tt, x[:n], color="#7fd4c8", linewidth=1.0, label=rf"$x_{label}(t)$")
    a2.plot(tt, y[:n], color="#1f3fd0", linewidth=1.5, label=rf"$y_{label}(t)$")
    a2.set_ylim(-2.6, 2.6)
    a2.set_xlim(0, t_max)
    a2.set_xlabel(r"$t$ [$\mu$s]")
    a2.legend(loc="upper right", fontsize=7, ncol=2)
    save(fig, name)


isi_figure(x1, 100.0, "ofdm-isi-stream1.pdf", 1)
isi_figure(x2, T_END, "ofdm-isi-stream2.pdf", 2)

# 4) Power delay profile and a frequency-selective channel realization
TAU_RMS = 1.0  # us, exponential profile as in COST 207 Typical Urban
tau = np.arange(0, 8, 0.05)
pdp_db = 10 * np.log10(np.exp(-tau / TAU_RMS))
fig, ax = plt.subplots(figsize=(3.4, 2.0))
ax.plot(tau, pdp_db, color="black", linewidth=2)
ax.set_xlim(0, 8)
ax.set_ylim(-30, 1)
ax.set_xlabel(r"$\tau$ [$\mu$s]")
ax.set_ylabel("PDP [dB]")
save(fig, "ofdm-pdp.pdf")

# Channel realization: Rayleigh taps every 0.5 us with exponential power,
# seed chosen for about 10 dB of variation within +-330 kHz
taps_tau = np.arange(0, 7.01, 0.5)
taps_pow = np.exp(-taps_tau / TAU_RMS)
ch_rng = np.random.default_rng(32)
taps = np.sqrt(taps_pow / 2) * (
    ch_rng.standard_normal(len(taps_tau)) + 1j * ch_rng.standard_normal(len(taps_tau))
)
f_khz = np.linspace(-450, 450, 2001)
H = (taps[None, :] * np.exp(-2j * np.pi * f_khz[:, None] * 1e3 * taps_tau[None, :] * 1e-6)).sum(1)
H_db = 20 * np.log10(np.abs(H)) + 50
H_db -= H_db[np.abs(f_khz) <= 330].mean() - 50  # center around 50 dB


def freq_interp(ts_us, name):
    """Symbol train with ISI tail (top) and occupied band on |H(f)|^2 (bottom)."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.6, 2.6), gridspec_kw={"height_ratios": [1, 1.2]})
    for k in range(int(75 // ts_us) + 1):
        a1.plot([k * ts_us] * 2 + [(k + 1) * ts_us] * 2, [0, 1, 1, 0], color="#a0003a", linewidth=1.2)
    a1.plot([0, 0, ts_us, ts_us + 7.0], [0, 1, 1, 0], color="#3050d0", linewidth=2)
    a1.set_xlim(-4, 75)
    a1.set_ylim(0, 1.2)
    a1.set_yticks([])
    a1.set_xlabel(r"$t$ [$\mu$s]")
    a1.set_ylabel(r"$y(t)$")
    a1.grid(False)
    bw = 1e3 / ts_us  # main lobe half width in kHz is 1/Ts
    m = np.abs(f_khz) <= 330
    a2.plot(f_khz[m], H_db[m], color="black", linewidth=0.8)
    sel = np.abs(f_khz) <= bw
    a2.plot(f_khz[sel], H_db[sel], color="#3050d0", linewidth=2.5)
    for s in (-bw, bw):
        a2.axvline(s, color="#3050d0", linewidth=2)
    a2.set_xlim(-330, 330)
    a2.set_xlabel(r"$f$ [kHz] around $f_\mathrm{c}$")
    a2.set_ylabel(r"$|H(f)|^2$ [dB]")
    fig.tight_layout(h_pad=0.3)
    save(fig, name)


for i, ts in enumerate([3.0, 17.5, 32.0], start=1):
    freq_interp(ts, f"ofdm-freq-interp-{i}.pdf")

# 5) Multicarrier solution: one wide carrier vs. ten narrow subcarriers
fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.6, 2.8), sharex=True)
for a in (a1, a2):
    a.plot(f_khz, H_db, color="gray", linewidth=0.6)
B = 330
sel = np.abs(f_khz) <= B
a1.plot(f_khz[sel], H_db[sel], color="#3050d0", linewidth=2.2)
for s in (-B, B):
    a1.axvline(s, color="#3050d0", linewidth=2)
a1.set_ylabel(r"$|H(f)|^2$ [dB]")
a1.set_title("single carrier", fontsize=8)
edges = np.linspace(-B, B, 11)
cmap = plt.get_cmap("hsv")
for k in range(10):
    c = cmap(k / 10)
    s = (f_khz >= edges[k]) & (f_khz <= edges[k + 1])
    a2.plot(f_khz[s], H_db[s], color=c, linewidth=2.2)
    a2.axvline(edges[k], color=c, linewidth=1.2)
a2.axvline(edges[-1], color=cmap(0.0), linewidth=1.2)
a2.set_ylabel(r"$|H(f)|^2$ [dB]")
a2.set_title("$K = 10$ subcarriers", fontsize=8)
a2.set_xlabel(r"$f$ [kHz] around $f_\mathrm{c}$")
a2.set_xlim(-450, 450)
fig.tight_layout(h_pad=0.3)
save(fig, "ofdm-mc-solution.pdf")

# 6) Orthogonal subcarrier spectra (sinc^2), spacing 1/Ts
TS = 1 / 80  # spacing 80 Hz, arbitrary units as in the original slide
f = np.linspace(0, 800, 4001)
centers = 180 + 80 * np.arange(5)
colors = ["#7a0000", "#ff8000", "#80e060", "#1090ff", "#000090"]
fig, ax = plt.subplots(figsize=(3.4, 1.9))
for fc, c in zip(centers, colors):
    ax.plot(f, np.sinc((f - fc) * TS) ** 2, color=c, linewidth=1.3)
for fc in centers[1:3]:
    ax.axvline(fc, color="black", linestyle=":", linewidth=0.8)
ax.set_xticks([0, centers[1], centers[2], 600, 800])
ax.set_xticklabels(["0", r"$f_k$", r"$f_{k+1}$", "600", "800"])
ax.set_xlim(0, 800)
ax.set_ylim(0, 1.05)
ax.set_xlabel(r"$f$")
ax.set_ylabel(r"$|G(f - f_k)|^2$")
save(fig, "ofdm-subcarriers.pdf")

# 6b) Amplitude spectra: subcarrier k' is zero at every other center frequency f_k
fz = np.linspace(-3.4, 3.4, 3001)  # (f - f_0) / Delta_f
ks_z = np.arange(-2, 3)
cols_z = ["#7a0000", "#ff8000", "#1f3fd0", "#1090ff", "#000090"]
fig, ax = plt.subplots(figsize=(3.6, 2.1))
ax.axhline(0, color="black", linewidth=0.6)
for k, c in zip(ks_z, cols_z):
    lw = 1.8 if k == 0 else 0.9
    ax.plot(fz, np.sinc(fz - k), color=c, linewidth=lw)
    ax.axvline(k, color="gray", linestyle=":", linewidth=0.6)
ax.plot(ks_z, np.ones_like(ks_z), "o", color="black", markersize=3.5, zorder=5)
ax.plot(ks_z[ks_z != 0], np.zeros(4), "o", markerfacecolor="white", markeredgecolor="#1f3fd0", markersize=4.5, markeredgewidth=1.4, zorder=6)
ax.annotate("", xy=(1, 1.12), xytext=(0, 1.12), arrowprops=dict(arrowstyle="<->", linewidth=0.8))
ax.text(0.5, 1.16, r"$\Delta_f = 1/T_\mathrm{s}$", ha="center", va="bottom", fontsize=8)
ax.set_xticks(ks_z)
ax.set_xticklabels([r"$f_{k-2}$", r"$f_{k-1}$", r"$f_k$", r"$f_{k+1}$", r"$f_{k+2}$"])
ax.set_xlim(-3.4, 3.4)
ax.set_ylim(-0.35, 1.38)
ax.set_yticks([0, 1])
ax.set_ylabel(r"$X_{k'}(f) / T_\mathrm{s}$")
ax.grid(False)
save(fig, "ofdm-subcarrier-zeros.pdf")

# 7) Total PSD of K = 29 subcarriers, frequency normalized to the spacing
K = 29
fn = np.linspace(-30, 30, 6001)
ks = np.arange(K) - (K - 1) / 2
psd_k = np.sinc(fn[None, :] - ks[:, None]) ** 2
total = psd_k.sum(0)
fig, ax = plt.subplots(figsize=(4.6, 2.3))
with np.errstate(divide="ignore"):
    ax.plot(fn, 10 * np.log10(psd_k[0]), "--", color="blue", linewidth=0.6)
    ax.plot(fn, 10 * np.log10(psd_k[2]), "--", color="green", linewidth=0.6)
    ax.plot(fn, 10 * np.log10(total / total.max()), color="black", linewidth=1.3)
ax.set_xlim(-30, 30)
ax.set_ylim(-60, 3)
ax.set_xlabel(r"$f / \Delta_f$")
ax.set_ylabel("PSD [dB]")
save(fig, "ofdm-psd.pdf")

# 8) Analog vs. digital: the IFFT output samples the continuous OFDM symbol
N_AD = 8
T_AD = 1.0  # useful symbol duration (normalized)
qpsk = np.array([1 + 1j, -1 + 1j, 1 - 1j, -1 - 1j]) / np.sqrt(2)
s_ad = qpsk[np.random.default_rng(3).integers(0, 4, N_AD)]
tc = np.linspace(0, T_AD, 1601)
n_ad = np.arange(N_AD)
x_n = N_AD * np.fft.ifft(s_ad)  # x[n] = sum_k s_k exp(j 2 pi k n / N)


def ofdm_wave(freqs, t):
    """Continuous OFDM symbol with subcarrier k at frequency freqs[k] / T."""
    return (s_ad[:, None] * np.exp(2j * np.pi * np.asarray(freqs)[:, None] * t[None, :] / T_AD)).sum(0)


fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.6, 2.9), sharex=True)
cols = plt.get_cmap("viridis")(np.linspace(0, 0.9, N_AD))
for k in range(N_AD):
    a1.plot(tc, np.real(s_ad[k] * np.exp(2j * np.pi * k * tc / T_AD)), color=cols[k], linewidth=0.9)
a1.set_ylabel(r"$\Re\{s_k \mathrm{e}^{\mathrm{j}2\pi k \Delta_f t}\}$", fontsize=8)
a1.set_ylim(-1.1, 1.1)
a2.plot(tc, np.real(ofdm_wave(np.arange(N_AD), tc)), color="black", linewidth=1.2, label=r"$\Re\{x(t)\}$")
a2.stem(n_ad * T_AD / N_AD, np.real(x_n), linefmt="C3-", markerfmt="C3o", basefmt=" ", label=r"$\Re\{x[n]\}$ (IFFT)")
a2.set_xticks(n_ad * T_AD / N_AD)
a2.set_xticklabels([f"{n}" for n in n_ad])
a2.set_xlabel(r"$t / \Delta_t$")
a2.set_xlim(-0.02, T_AD)
a2.set_ylim(-4.5, 6.0)
a2.legend(loc="upper left", fontsize=7, ncol=2)
save(fig, "ofdm-ad-samples.pdf")

# 9) Spectrum at the DAC: periodic replicas, zero-order hold, reconstruction filter
def dac_panel(ax, n_fft, k_used, title):
    """Frequencies normalized to fs = N * Delta_f. Each replica is drawn as the
    K individual sinc^2 subcarrier spectra plus their sum (power spectrum)."""
    fq = np.linspace(-2.5, 2.5, 8001)
    half = k_used / (2 * n_fft)  # edge of the used band in units of fs
    ks = np.arange(k_used) - (k_used - 1) / 2  # used subcarriers, centered
    digital = np.zeros_like(fq)
    for m in range(-3, 4):  # replicas at multiples of fs
        sub = np.sinc(n_fft * (fq[None, :] - m) - ks[:, None]) ** 2
        psd = sub.sum(0)
        digital += psd
        if m == 0:
            col, fill = "#3050d0", 0.3
        elif abs(m) == 1:  # first aliases: the ones the filter has to remove
            col, fill = "#d04040", 0.25
        else:
            col, fill = "0.55", 0.2
        for row in sub:
            ax.plot(fq, row, color=col, linewidth=0.4, alpha=0.7)
        ax.fill_between(fq, 0, psd, color=col, alpha=fill, linewidth=0)
        ax.plot(fq, psd, color=col, linewidth=0.9, label=r"spectrum of $x[n]$" if m == 0 else None)
    ax.text(0, 1.1, "wanted", ha="center", va="bottom", fontsize=6.5, color="#3050d0")
    for m in (-1, 1):
        ax.text(m, 1.1, "alias", ha="center", va="bottom", fontsize=6.5, color="#d04040")
    zoh = np.sinc(fq) ** 2
    ax.plot(fq, digital * zoh, color="black", linewidth=1.0, label="after DAC")
    ax.plot(fq, zoh, color="black", linewidth=0.6, linestyle=":", label=r"hold: $\mathrm{sinc}^2(f/f_\mathrm{s})$")
    if n_fft > k_used:
        fc = 0.5  # cutoff in the middle of the transition band
        filt = 1 / (1 + (fq / fc) ** 16)
        ax.plot(fq, filt, color="C3", linewidth=1.3, linestyle="--", label="reconstruction filter")
        for sgn in (-1, 1):
            ax.axvspan(sgn * half, sgn * (1 - half), color="orange", alpha=0.3, linewidth=0)
    else:
        ax.plot([-2.5, -0.5, -0.5, 0.5, 0.5, 2.5], [0, 0, 1, 1, 0, 0], color="C3", linewidth=1.3, linestyle="--", label="reconstruction filter")
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(0, 1.35)
    ax.set_yticks([])
    ax.set_title(title, fontsize=8)


fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.6, 3.4), sharex=True)
dac_panel(a1, 12, 12, r"$N = K$: replicas touch, no room for a filter")
dac_panel(a2, 16, 12, r"$N > K$: unused subcarriers leave a transition band (orange)")
a2.set_xticks([-2, -1, 0, 1, 2])
a2.set_xticklabels([r"$-2f_\mathrm{s}$", r"$-f_\mathrm{s}$", "0", r"$f_\mathrm{s}$", r"$2f_\mathrm{s}$"])
a2.set_xlabel(r"$f$")
handles = {}
for ax in (a1, a2):
    for h, lbl in zip(*ax.get_legend_handles_labels()):
        handles.setdefault(lbl, h)
fig.tight_layout(h_pad=0.4, rect=(0, 0.04, 1, 1))
fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=4, fontsize=5.5, frameon=False, handlelength=1.8, columnspacing=1.0)
save(fig, "ofdm-ad-dac-spectrum.pdf")

# 10) Synchronization: correlation of the CP with the end of the symbol
N_S, CP_S, SYMS = 64, 16, 5
sync_rng = np.random.default_rng(11)
blocks = []
for _ in range(SYMS):
    d = qpsk[sync_rng.integers(0, 4, N_S)]
    d[0] = 0  # DC unused
    u = np.fft.ifft(d) * np.sqrt(N_S)
    blocks.append(np.concatenate([u[-CP_S:], u]))
tx = np.concatenate([np.zeros(40, complex)] + blocks + [np.zeros(40, complex)])
h_s = np.array([1.0, 0.5j, 0.25])  # short channel, well inside the CP
rx = np.convolve(tx, h_s)[: len(tx)]
eps = 0.2  # CFO in multiples of the subcarrier spacing
rx = rx * np.exp(2j * np.pi * eps * np.arange(len(rx)) / N_S)
rx += 0.1 * (sync_rng.standard_normal(len(rx)) + 1j * sync_rng.standard_normal(len(rx)))
d_axis = np.arange(len(rx) - N_S - CP_S)
gamma = np.array([np.sum(rx[d:d + CP_S] * np.conj(rx[d + N_S:d + N_S + CP_S])) for d in d_axis])
energy = np.array([0.5 * np.sum(np.abs(rx[d:d + CP_S]) ** 2 + np.abs(rx[d + N_S:d + N_S + CP_S]) ** 2) for d in d_axis])
metric = np.abs(gamma) / np.maximum(energy, 1e-12)
starts = 40 + np.arange(SYMS) * (N_S + CP_S)

fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.6, 2.6), sharex=True)
a1.plot(np.arange(len(rx)), np.real(rx), color="0.3", linewidth=0.7)
for st in starts:
    a1.axvspan(st, st + CP_S, color="orange", alpha=0.35, linewidth=0)
    a1.axvspan(st + N_S, st + N_S + CP_S, color="orange", alpha=0.15, linewidth=0)
a1.set_ylabel(r"$\Re\{y[n]\}$")
a1.set_yticks([])
a2.plot(d_axis, metric, color="#1f3fd0", linewidth=1.2)
for st in starts:
    a2.axvline(st, color="C3", linestyle="--", linewidth=0.8)
a2.set_ylabel("correlation")
a2.set_ylim(0, 1.1)
a2.set_xlabel(r"sample index $n$")
a2.set_xlim(0, len(rx))
save(fig, "ofdm-sync-cp-corr.pdf")

# 11) PAPR: same QPSK symbols placed in frequency (OFDM) or in time (DFT-s-OFDM)
N_P, M_P = 64, 16  # localized mapping onto M of N subcarriers
d_p = qpsk[np.random.default_rng(8).integers(0, 4, M_P)]


def tx_power(freq_data):
    grid = np.zeros(N_P, complex)
    grid[:M_P] = freq_data
    x = np.fft.ifft(grid)
    p = np.abs(x) ** 2
    return p / p.mean()


p_ofdm = tx_power(d_p)  # symbols directly on the subcarriers
p_dfts = tx_power(np.fft.fft(d_p))  # DFT first: IFFT returns the symbols in time
n_p = np.arange(N_P)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.4, 2.5), sharex=True, sharey=True)
for ax, pw, title, c in [
    (a1, p_ofdm, "OFDM", "black"),
    (a2, p_dfts, "DFT-s-OFDM", "#1f3fd0"),
]:
    ax.plot(n_p, pw, color=c, linewidth=1.2)
    ax.axhline(1, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title(rf"{title}, PAPR = {10 * np.log10(pw.max()):.1f} dB", fontsize=8)
    ax.set_ylabel(r"$|x[n]|^2$ / mean", fontsize=8)
a2.set_xlabel(r"sample index $n$")
a2.set_xlim(0, N_P - 1)
a1.set_ylim(0, max(p_ofdm.max(), p_dfts.max()) * 1.15)
fig.tight_layout(h_pad=0.4)
save(fig, "ofdm-papr-envelope.pdf")

print("figures written to", OUT)
