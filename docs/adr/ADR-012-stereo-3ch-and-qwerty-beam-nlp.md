# ADR-012: 3-Channel Stereo 48 kHz Tensors, Acoustic IPI Ablation & QWERTY Beam NLP

- **Status:** Accepted (v2.0)
- **Context:** Earlier drafts referenced 44.1 kHz mono slices, 300 ms windows, OS-hook-only timing, and stochastic Top-p decoding.
- **Decision:** Standardize Brick 1 slices strictly to 250 ms (30 ms pre-peak, 220 ms post-peak) at 48,000 Hz stereo with 100 Hz HPF and canonical 37 keys (`a-z`, `0-9`, `space`). Represent stereo features as 3 channels `[log1p(L_mag), log1p(R_mag), cos(IPD)]`. Evaluate both Pure-Audio Acoustic Inter-Peak Intervals (IPI) and Hybrid OS-Hook timing in Brick 1B, and replace Top-p sampling with deterministic QWERTY-weighted log-linear beam search across temperatures `[0.0, 0.2, 0.7, 1.2]`.