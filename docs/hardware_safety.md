# Project CHIMERA — Hardware Safety, ALSA Revert & Responsible Disclosure

## 1. Brick 3 Degraded-Transducer Capture Policy
- **Primary Safe Path (Windows & Linux):** Use `capture_mode: "degraded_sim"` (controlled LPF roll-off + 50 Hz hum + AWGN on `16 kHz` mono derived stream) or a `$3` external USB audio adapter with passive 3.5 mm TRS earbuds (never mutating Brick 1's 48 kHz stereo path).
- **Optional Linux ALSA `hdajackretask` Path:** Laptop TRRS combo jacks with firmware-locked audio DSP (e.g., HP Poly Studio) may reject pin retasking. Only run `hdajackretask` on an explicit Linux dual-boot session, never persist unverified pin overrides, and revert immediately via:
  1. Open `hdajackretask` -> click **Remove boot override** -> click **Apply now** (or reboot).
  2. Delete `/lib/firmware/hda-jack-retask.fw` and `/etc/modprobe.d/hda-jack-retask.conf` if created.

## 2. Privacy & Scope Guardrails
- Raw personal keyboard recordings (`data/brick1_audio/slices/*.npz` and `slices_session_*.parquet`) are excluded from public Git commits.
- Brick 1B Typist ID, Brick 1D Desk-Tap TDOA, and Brick 2 POS rPPG are framed strictly as safety-bounded research benchmarks with explicit `ABSTAIN_STATIONARY` / `BIO_FREEZE` fallbacks, never unvalidated production security claims.
