# Radio Standards

Lecture materials for the course **Radio Standards** at the Technical University of Ilmenau.

## Course Information

- **Instructors:** Lorenz Mohr, Dr.-Ing. Alexander Ihlow, Prof. Thomas Dallmann
- **Institute:** Fachgebiet Elektronische Messtechnik und Signalverarbeitung (EMS)

## Course Overview

This course provides a comprehensive introduction to radio communication standards, their technical foundations, and the standardization process. Students will learn how to read, understand, and work with technical standards used in modern wireless systems.

### Topics

- Technical preliminaries (LTI channels, Fourier analysis, spatial processing)
- Radio wave propagation
- Standardization fundamentals (spectrum allocation, patents, standardization bodies)
- Evolution of cellular standards (0G through 5G)
- Deep dive into OFDM
- Comparison of WiFi, Bluetooth, and cellular technologies
- DVB standards (practical standard reading)
- Business models and commercialization of standards
- Future trends: 6G and beyond

## Repository Structure

```
radio-standards/
├── presentation/       # Beamer presentation slides (LaTeX)
│   ├── RS.tex          # Main presentation file
│   ├── sections/       # Individual lecture sections
│   ├── images/         # Figures and diagrams
│   └── references.bib  # Bibliography
├── scripts/            # Python demonstration scripts
│   ├── section-1/      # Preliminaries (Fourier, beamforming)
│   ├── section-2/      # Evolution of cellular standards (reuse, modulation)
│   ├── section-3/      # OFDM figures
│   └── section-4/      # 4G figures and MIMO demo
```

## Prerequisites

- Signal and system theory
- Basic engineering mathematics

## Building the Presentation

Install LaTeX with Beamer support, then compile:

```bash
cd presentation
pdflatex RS
```

## Python Environment

### Install Miniconda

If you don't have Conda installed, download and install Miniconda:

```bash
# Download installer (Linux x86_64)
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

# Run installer (follow prompts, accept defaults)
bash Miniconda3-latest-Linux-x86_64.sh

# Re-source shell or log out/in
source ~/.bashrc
```

For macOS and Windows, see the official installer: https://docs.conda.io/en/latest/miniconda.html

### Create the Environment

```bash
conda create -n radio-standards python=3.11 -y
conda activate radio-standards
conda install numpy matplotlib -y
pip install sounddevice
```

On Linux, `sounddevice` requires the PortAudio library. Install it via your package manager (e.g., `sudo apt install libportaudio2`).

## Demo Scripts

The `scripts/` directory contains interactive Python demonstrations, grouped by lecture section.

### `scripts/section-1/` (Preliminaries)

- `live-spectrogram.py` - Real-time FFT visualization from microphone input
- `bartlett.py` - Bartlett beamformer visualization
- `bartlett-multi-doa.py` - Multiple direction-of-arrival estimation
- `rect_sinc.py` - Rectangular pulse and sinc function demonstration

### `scripts/section-2/` (Evolution of Cellular Standards)

- `cellular-sir.py` - Co-channel SIR and channels per cell versus cluster size
- `cdma-spreading.py` - CDMA spreading and despreading: Walsh vs. random codes, scrambling, multiple access interference, and spectrum, with adjustable spreading factor, users, power, and Eb/N0
- `pulse-shapes.py` - Rectangular, triangular, Gaussian, and root-raised-cosine pulses: time domain, spectrum, 99 % bandwidth, and intersymbol interference, with adjustable roll-off, BT, and truncation
- `raised_cosine.py` - Generates the raised-cosine figure (time and frequency domain) for the slides
- `gmsk-8psk.py` - GMSK vs. 8-PSK (EDGE) at the GSM symbol rate: constellation, envelope, spectrum, and bit error rate, with adjustable SNR and amplifier backoff

### `scripts/section-3/` (OFDM)

- `ofdm_figures.py` - Generates the OFDM figures for the slides: multipath channel, ISI on short and long symbols, frequency interpretation, multicarrier split, subcarrier spectra, OFDM PSD, the analog/digital view (IFFT samples on the continuous symbol, DAC spectrum), subcarrier zero crossings, CP-based synchronization, and the time-domain power of OFDM vs. DFT-spread OFDM

### `scripts/section-4/` (4G and 4G+)

- `lte_figures.py` - Generates the 4G figures for the slides: PAPR CCDF of OFDMA vs. SC-FDMA, frequency-selective scheduling of two users, diversity (CDF of the combined channel gain), ergodic MIMO capacity vs. SNR, and the elevation pattern of a sector-antenna column with downtilt
- `mimo-capacity.py` - Interactive MIMO capacity demo: eigenvalues of H H^H and ergodic capacity with adjustable number of antennas, SNR, antenna correlation, and line-of-sight K-factor
