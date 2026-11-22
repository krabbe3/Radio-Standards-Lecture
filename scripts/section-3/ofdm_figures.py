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
    fig.savefig(OUT / name)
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

print("figures written to", OUT)
