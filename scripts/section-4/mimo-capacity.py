"""Interactive MIMO capacity demo (section 4).

Channel model per subcarrier: y = H x + n with
  H = sqrt(K/(K+1)) H_LOS + sqrt(1/(K+1)) R_r^(1/2) H_w R_t^(1/2)
  H_w    i.i.d. Rayleigh entries (rich scattering)
  R_t/r  exponential antenna correlation rho^|i-j| (small angular spread, tight spacing)
  H_LOS  rank-one line-of-sight component, K = Rician K-factor

Shown:
  left   eigenvalues lambda_i of H H^H / N_t (averaged, sorted): the parallel
         "spatial channels" from the SVD
  right  ergodic capacity C = E{log2 det(I + SNR/N_t H H^H)} vs. SNR for the chosen
         configuration, compared with SISO and the i.i.d. Rayleigh case
"""

import numpy as np
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

N_REAL = 1000  # channel realizations for the averages
SNR_AXIS = np.arange(-5, 31, 1.0)
rng = np.random.default_rng(1)
W = (rng.standard_normal((N_REAL, 8, 8)) + 1j * rng.standard_normal((N_REAL, 8, 8))) / np.sqrt(2)


def corr_sqrt(n, rho):
    R = rho ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    w, V = np.linalg.eigh(R)
    return V @ np.diag(np.sqrt(np.maximum(w, 0))) @ V.T


def channel(nt, nr, rho, k_db):
    Hw = corr_sqrt(nr, rho) @ W[:, :nr, :nt] @ corr_sqrt(nt, rho)
    if k_db <= -20:
        return Hw
    k = 10 ** (k_db / 10)
    a_r = np.exp(1j * np.pi * np.arange(nr) * np.sin(0.3))  # lambda/2 ULA, fixed directions
    a_t = np.exp(1j * np.pi * np.arange(nt) * np.sin(-0.2))
    H_los = np.outer(a_r, a_t.conj())
    return np.sqrt(k / (k + 1)) * H_los[None] + np.sqrt(1 / (k + 1)) * Hw


def eigenvalues(H, nt):
    G = H @ np.conj(np.transpose(H, (0, 2, 1))) / nt
    return np.sort(np.linalg.eigvalsh(G), axis=1)[:, ::-1]  # (N_REAL, nr)


def capacity(lam, snr_db):
    snr = 10 ** (np.asarray(snr_db)[:, None, None] / 10)
    return np.log2(1 + snr * lam[None]).sum(-1).mean(-1)


fig, (ax_eig, ax_cap) = plt.subplots(1, 2, figsize=(12, 6))
plt.subplots_adjust(bottom=0.32, wspace=0.3)


def update(_=None):
    nt, nr = int(s_nt.val), int(s_nr.val)
    rho, k_db, snr_db = s_rho.val, s_k.val, s_snr.val
    s_k.valtext.set_text("off" if k_db <= -20 else f"{k_db:.0f} dB")

    lam = eigenvalues(channel(nt, nr, rho, k_db), nt)
    lam_iid = eigenvalues(channel(nt, nr, 0.0, -30), nt)
    lam_siso = eigenvalues(channel(1, 1, 0.0, -30), 1)
    n_min = min(nt, nr)

    ax_eig.clear()
    idx = np.arange(1, n_min + 1)
    ax_eig.bar(idx - 0.2, 10 * np.log10(lam_iid.mean(0)[:n_min]), 0.4, color="lightgray", label="i.i.d. Rayleigh")
    ax_eig.bar(idx + 0.2, 10 * np.log10(lam.mean(0)[:n_min]), 0.4, color="tab:blue", label="selected channel")
    ax_eig.set_xticks(idx)
    ax_eig.set_xlabel(r"spatial channel $i$ (singular value index)")
    ax_eig.set_ylabel(r"mean eigenvalue $\lambda_i$ of $\mathbf{H}\mathbf{H}^H/N_t$ [dB]")
    ax_eig.set_ylim(-40, 15)
    ax_eig.axhline(0, color="black", linewidth=0.8)
    ax_eig.legend(loc="upper right")
    ax_eig.set_title(f"{nt} x {nr}: up to {n_min} parallel channels")
    ax_eig.grid(True, linestyle=":")

    ax_cap.clear()
    c_sel = capacity(lam, SNR_AXIS)
    ax_cap.plot(SNR_AXIS, capacity(lam_siso, SNR_AXIS), "k-", label="SISO")
    c_iid = capacity(lam_iid, SNR_AXIS)
    ax_cap.plot(SNR_AXIS, c_iid, "--", color="gray", label=f"{nt} x {nr}, i.i.d. Rayleigh")
    ax_cap.plot(SNR_AXIS, c_sel, "-", color="tab:blue", linewidth=2, label=f"{nt} x {nr}, selected channel")
    c_now = capacity(lam, [snr_db])[0]
    c_siso = capacity(lam_siso, [snr_db])[0]
    ax_cap.plot(snr_db, c_now, "o", color="tab:red")
    ax_cap.set_title(f"SNR {snr_db:.0f} dB: C = {c_now:.1f} bit/s/Hz ({c_now / c_siso:.1f} x SISO)")
    ax_cap.set_xlabel("SNR [dB]")
    ax_cap.set_ylabel("ergodic capacity [bit/s/Hz]")
    ax_cap.set_xlim(SNR_AXIS[0], SNR_AXIS[-1])
    ax_cap.set_ylim(0, 1.1 * max(c_iid.max(), c_sel.max()))
    ax_cap.legend(loc="upper left")
    ax_cap.grid(True, linestyle=":")
    fig.canvas.draw_idle()


s_nt = Slider(plt.axes([0.15, 0.20, 0.3, 0.03]), r"$N_t$", 1, 8, valinit=2, valstep=1)
s_nr = Slider(plt.axes([0.15, 0.15, 0.3, 0.03]), r"$N_r$", 1, 8, valinit=2, valstep=1)
s_snr = Slider(plt.axes([0.15, 0.10, 0.3, 0.03]), "SNR [dB]", -5, 30, valinit=20, valstep=1)
s_rho = Slider(plt.axes([0.6, 0.20, 0.3, 0.03]), r"correlation $\rho$", 0.0, 0.99, valinit=0.0)
s_k = Slider(plt.axes([0.6, 0.15, 0.3, 0.03]), "LOS K-factor", -20, 20, valinit=-20, valstep=1)
fig.text(
    0.6, 0.03,
    "Correlation: small angular spread at the base station,\n"
    "tight antenna spacing. K-factor: strength of a rank-one\n"
    "line-of-sight path (off = pure scattering).",
    fontsize=9,
)
for s in (s_nt, s_nr, s_snr, s_rho, s_k):
    s.on_changed(update)

update()
plt.show()
