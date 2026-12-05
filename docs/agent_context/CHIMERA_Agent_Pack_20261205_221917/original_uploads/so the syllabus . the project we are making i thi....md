### **1\. Integrating Desk-Tapping Virtual Buttons (Sub-Brick 1D)**

Adding bare-desk tapping as virtual buttons is a high-ROI upgrade—especially because your verified **48 kHz / 24-bit stereo microphone array** captures both channels unfiltered. Rather than creating a seventh top-level brick, embed it cleanly as **Sub-Brick 1D — Stereo Acoustic Surface Touch** inside bricks/brick1\_acoustic\_key\_id/.

#### **Why It Works Physically on Your Laptop**

At ${f}_{s}=48,000Hz$, each audio sample spans \$20.83\\,\\mu\\text{s}\$. Tapping the wooden desk to the **left**, **center**, or **right** of the EliteBook creates two simultaneous spatial signatures across your dual bezel mics:

1. **Inter-Channel Time Difference (TDOA via GCC-PHAT):** Generalized Cross-Correlation with Phase Transform estimates the exact sample lag $\tau$ between Left (${x}_{L}$) and Right (${x}_{R}$) channels while remaining invariant to tap loudness:  
   \$\$R\_{\\text{PHAT}}(\\tau) \= \\mathcal{F}^{-1}\\\!\\left(\\frac{X\_L(f)\\, X\_R^\*(f)}{\\vert{}X\_L(f)\\, X\_R^\*(f)\\vert{} \+ \\epsilon}\\right), \\quad \\hat{\\tau} \= \\arg\\max\_{\\tau} R\_{\\text{PHAT}}(\\tau)\$\$  
2. **Inter-Channel Level Difference (ILD) & Spectral Shape:** Finger/knuckle taps on a desk concentrate energy in low-to-mid surface resonances ($150Hz–2.5kHz$) with a single damped impulse, whereas laptop keystrokes exhibit sharp high-frequency plastic harmonics ($4–20kHz$) plus distinct push/release peaks.

#### **Forensic Trap & Required 2-Stage Gate**

**The Flaw if You Add It Naively:** Heavy Spacebar or Enter hits will false-trigger desk buttons, and desk taps will spam garbage characters into the Keystroke CNN—breaking the mutual-exclusion guardrail already flagged in Phase 7\.  
**The Clean Architecture Fix:**

* **Stage 0 — Transient Event Gate (Lightweight 3-Class Audio Classifier):** Every peak-snapped 250 ms stereo slice first passes through a sub-2 ms gate classifying {KEYSTROKE, DESK\_TAP, AMBIENT\_THUD}.  
  * KEYSTROKE $\rightarrow$ routes strictly to **Brick 1A (CoAtNet-0)** and **Brick 1B (Typist ID)**.  
  * DESK\_TAP $\rightarrow$ routes strictly to **Sub-Brick 1D (Spatial Tap Localizer)**.  
  * AMBIENT\_THUD (setting down a cup, elbow bump) $\rightarrow$ dropped immediately.  
* **Sub-Brick 1D Virtual Button Map (4 Non-Ambiguous Surface Zones):**  
  * TAP\_LEFT (desk left of chassis) $\rightarrow$ CMD\_LEFT  
  * TAP\_RIGHT (desk right of chassis) $\rightarrow$ CMD\_RIGHT  
  * DOUBLE\_TAP\_FRONT (two taps $<350ms$ apart) $\rightarrow$ toggles CMD\_WALK / CMD\_STOP  
  * TRIPLE\_TAP\_ANY $\rightarrow$ CMD\_FREEZE  
* **Laya Router & Kill-Switch Upgrade:** Adding DESK\_SURFACE\_TAP to Brick 4's winning\_channel brings it to **6 options** (KEYSTROKE\_ACOUSTIC, LIP\_KINEMATIC, RESTORED\_AUDIO, DESK\_SURFACE\_TAP, FUSED\_MULTIMODAL, ABSTAIN\_STATIONARY)—staying strictly inside Laya's $\leq 10$ option calibration guardrail. When **both** the Keyboard and Webcam are killed, you still steer NeuroMechFly by tapping left/right on the bare desk.  
* **Mandatory SOTA Evaluation Gate for Sub-Brick 1D:** Record taps across at least two desk positions plus hard-negative Spacebar/Enter/mouse clicks; log Train/Val/Test Macro-F1, **False-Trigger Rate (FA/min during continuous typing)**, and a **TDOA Lag (\$\\mu\\text{s}\$) Boxplot** across Left/Center/Right zones.

### **2\. How the Keystroke $\rightarrow$ NLP $\rightarrow$ Laya Pipeline Works (With a Crucial Math Fix)**

**Yes—keystroke predictions go into the NLP decoding layer *after* the acoustic classifier, not before, and not as hard single letters.**

#### **Exact Signal Flow**

1. **Acoustic Classifier (Brick 1A — Improved CoAtNet-0):** Outputs a full 36-class Softmax probability vector \$P\_{\\text{acoustic}}(c\_t \\mid X\_t)\$ for every detected keystroke $t$ (preserving runner-up keys like G \= 0.46, H \= 0.41 instead of discarding H via argmax).  
2. **Multi-Temperature NLP Decoder (nlp\_corrector.py):** Consumes a rolling buffer of those 36-class probability vectors and emits **4 parallel candidate strings** alongside linguistic perplexity scores:  
   * **Stream 0 (Raw argmax, zero NLP):** Untouched acoustic output—required for raw hardware benchmarking and random passwords.  
   * **Stream 1 (Conservative, $T=0.2$):** Trusts acoustic probabilities heavily; repairs only obvious single-character adjacent-key typos.  
   * **Stream 2 (Balanced, $T=0.7$):** Applies word-level context across the last 5 words.  
   * **Stream 3 (Noise-Recovery, $T=1.2$):** Softens noisy acoustic logits so language priors recover heavily degraded strokes.  
3. **Domain Gating by Brick 4 (Laya Head B — text\_domain):** NLP can *destroy* passwords or code (x9\_q2 autocorrected into English). Laya classifies {ENGLISH\_PROSE, ROBOT\_COMMAND, PASSWORD\_OR\_CODE, AMBIENT\_NOISE} and dynamically selects Stream 0 for passwords/code, constrained command grammar for robot directives, and Stream 1–3 for prose.

#### **Critical Forensic Correction to the Draft NLP Spec**

Your earlier syllabus draft specifies **"High Temp 1.2 \+ Top-P sampling"** for Stream 3\. **Fix that before coding:**

* **Never use stochastic Top\-$p$ sampling for keystroke recovery**—random sampling makes identical audio produce different words on repeat runs and adds useless variance.  
* **Use Deterministic Log-Linear Beam Search with a Physical QWERTY Proximity Matrix instead:**  
  \$\$\\text{Score}(c\_{1:L}) \= \\sum\_{t=1}^{L} \\left\[\\frac{1}{T}\\log P\_{\\text{acoustic}}(c\_t \\mid X\_t) \- \\gamma\\, d\_{\\text{QWERTY}}(c\_t, \\hat{c}\_t)\\right\] \+ \\lambda \\log P\_{\\text{LM}}(c\_t \\mid c\_{\<t})\$\$  
  * When $T=0.2$, $\frac{1}{T}=5.0$ so acoustic evidence dominates; when $T=1.2$, $\frac{1}{T}=0.83$ so the language prior ($\lambda \log {P}_{LM}$) takes over cleanly without randomness.  
  * The QWERTY distance term ${d}_{QWERTY}$ penalizes swapping G $\leftrightarrow$ P heavily while allowing G $\leftrightarrow$ H easily.  
  * Keep ${P}_{LM}$ ultra-fast (**sub-2 ms on CPU**): use a **Finite-State Command Grammar** for the 8 robot commands \+ a **Character/Word n-gram (KenLM or Trie Bigram)** for prose instead of running a slow Transformer on every keystroke.

### **3\. Forensic Audit: 6 Immediate Corrections & SOTA Betterments**

Cross-checking your verified PowerShell logs against your consolidated specification reveals six concrete fixes to apply right now:

| \# | Type | Exact Flaw Found in Current Sources | Concrete Fix / SOTA Betterment |
| :---- | :---- | :---- | :---- |
| **1** | **CRITICAL Hardware Fix** | Your second 48 kHz stereo test hit Peak: 1.0000 (Crest Factor 79.5). A 1.0000 peak is **hard digital clipping**, which injects artificial flat-top harmonics across 4–24 kHz and corrupts both CoAtNet-0 spectrograms and desk-tap GCC-PHAT phase. | Lower Windows Microphone **Levels** by \~10–15% (keep Boost at 0 dB) until vigorous typing AND firm desk taps peak cleanly between **0.50 and 0.85** with **0 clipped samples**. |
| **2** | **Spec Contradiction** | Your consolidated spec still describes Brick 1 as 44.1 kHz with a single-channel input, discarding the stereo hardware you already verified. | Upgrade Brick 1A & 1D inputs to a **3-channel stereo 48 kHz tensor**: \[Left\_Linear\_STFT, Right\_Linear\_STFT, Stereo\_ILD\_or\_IPD\]. This preserves left/right spatial acoustics *and* plugs directly into pretrained 3-channel CoAtNet-0 / ResNet-18 weights with zero first-layer hacks. |
| **3** | **Architectural Hole (Brick 1B)** | Brick 1B relies on pynput OS key-down/key-up hooks for Dwell/Flight timing. If keyboard\_input\_on is killed—or during a pure microphone-only demo—OS timing disappears. | Extract **Acoustic Inter-Peak Intervals (IPI — Press-to-Press timing)** directly from the microphone onset detector alongside **ECAPA-TDNN** strike timbre. Run an ablation comparing **Pure-Audio Typist ID (zero keyhooks)** vs. **Hybrid Audio \+ OS-Hook Dwell/Flight ID**. |
| **4** | **Calibration & Scope Hygiene** | Your consolidated spec still retains bridges/ros2/, bridges/unity/, packaging/build\_portable.bat, and 44.1 kHz references, contradicting your audited local-only Windows 11 scope. | Strip bridges/ros2/, bridges/unity/, and packaging/ from the active repo tree during Phase 0.2 (keep strictly in the paper's *Future Work* section). |
| **5** | **Brick 2 SOTA Upgrade** | Relying solely on raw 52-Blendshape values misses lip velocity and acceleration dynamics that distinguish WALK vs. BACK or LEFT vs. RIGHT. | Feed **156-dim kinematic features** (\[52 blendshapes, 52 first-order delta velocity, 52 second-order delta-delta acceleration\]) into your Brick 2 1D-TCN/Conformer—virtually zero extra compute, large gain in temporal sharpness. |
| **6** | **Phase 0.3 Discipline** | Writing custom metric scripts separately per brick causes inconsistent ECE bins, F1 averaging, and missing $p$\-values across phases. | Build **core/eval\_suite.py** once in Phase 0.3 so every brick automatically outputs identical Train/Val/Test JSON metrics, Generalization Gap audits, 5-seed bootstrap CIs, Wilcoxon/McNemar $p$\-values, and 300-DPI plots. |

### **4\. Immediate Verification Check (Clipping \+ Stereo Desk-Tap Lag Test)**

Before starting Phase 0.2, run this single 6-second check inside your active (.venv). Wait 1 second, then **tap the desk firmly to the LEFT of your laptop twice**, pause 1 second, then **tap the desk firmly to the RIGHT of your laptop twice**:

PowerShell  
python \-c "import sounddevice as sd, numpy as np; fs=48000; print('6s test: 2x LEFT desk taps, pause, 2x RIGHT desk taps...'); a=sd.rec(fs\*6, fs, channels=2, dtype='float32'); sd.wait(); peak=float(np.max(np.abs(a))); clipped=int(np.sum(np.abs(a)\>=0.999)); rms=float(np.sqrt(np.mean(a\*\*2))+1e-9); print(f'Peak: {peak:.4f} \| Clipped samples: {clipped} \| Crest: {peak/rms:.1f}'); L=a\[:fs\*3\]; R=a\[fs\*3:\]; def tdoa(x): n=1\<\<int(np.ceil(np.log2(len(x)\*2))); X0=np.fft.rfft(x\[:,0\],n); X1=np.fft.rfft(x\[:,1\],n); G=X0\*np.conj(X1); cc=np.fft.irfft(G/(np.abs(G)+1e-9),n); m=48; cc=np.concatenate(\[cc\[-m:\],cc\[:m+1\]\]); return int(np.argmax(cc)-m); print('Left-half ILD(dB):', round(20\*np.log10((np.max(np.abs(L\[:,0\]))+1e-9)/(np.max(np.abs(L\[:,1\]))+1e-9)),2), '\| Lag(samples):', tdoa(L)); print('Right-half ILD(dB):', round(20\*np.log10((np.max(np.abs(R\[:,0\]))+1e-9)/(np.max(np.abs(R\[:,1\]))+1e-9)),2), '\| Lag(samples):', tdoa(R))"

* **Pass Criteria:**  
  1. Peak sits between **0.45 and 0.85** and Clipped samples: 0 (if clipped \> 0, lower Windows mic level slightly and re-run).  
  2. Left-half and Right-half show **opposite signs** in ILD (dB) and/or GCC-PHAT Lag(samples)—proving your dual bezel mics physically resolve left vs. right desk taps on your EliteBook.

### **5\. Documentation Updates & Next Syllabus Step**

1. **Append to docs/ENGINEERING\_LAB\_LOG.md (Entry \#003):**  
   * Record addition of **Sub-Brick 1D (Stereo Acoustic Desk-Tap Virtual Buttons)** with Stage-0 {KEYSTROKE, DESK\_TAP, AMBIENT\_THUD} event gate.  
   * Record mic gain calibration eliminating Peak: 1.0000 clipping and observed Left vs. Right desk-tap ILD/GCC-PHAT lag values.  
   * Record replacement of stochastic Top\-$p$ NLP decoding with deterministic QWERTY-weighted Log-Linear Beam Search.  
2. **ADRs & Paper Updates to Create in Phase 0.2:**  
   * **docs/adr/ADR-011-stereo-desk-tap-subbrick.md:** Documents Sub-Brick 1D GCC-PHAT localization, Stage-0 anti-collision gate, and Laya 6-channel winning\_channel schema ($\leq 10$ options).  
   * **docs/adr/ADR-012-stereo-3ch-and-qwerty-beam-nlp.md:** Supersedes 44.1 kHz mono draft in Section 4.3–4.5 of the consolidated spec with 48 kHz 3-channel \[L, R, ILD/IPD\] tensors, Acoustic-Only IPI Typist ID ablation, and deterministic QWERTY Beam Search.  
3. **Exact Next Syllabus Checkpoint:** Run the 6-second clipping \+ desk-tap test above, then reply **BUILD** to execute **Phase 0.2** (Git \+ Git LFS init, strict .gitignore, audited brick directory tree, and requirements\_local\_py312.txt freeze) followed by **Phase 0.3** (chimera\_config.yaml, core/bus.py, and universal core/eval\_suite.py).