**Project CHIMERA** is a local **multimodal sensor-fusion and bio-inspired robotics benchmark**. Running exclusively on your laptop, it demonstrates how a simulated 3D biological agent (NeuroMechFly) maintains stable perception and control when standard inputs degrade or get switched off—combining acoustic signal classification, visual speech geometry, neural audio denoising, calibrated decision routing, and a real fruit fly connectome spiking neural network.  
Reframed purely for machine learning engineering and technical interviews, every module maps cleanly to an established ML sub-discipline rather than security exploitation:

* **Brick 1 (Acoustic Key & Cadence ML):** Time-frequency audio classification \+ metric-learning behavioral biometrics.  
* **Brick 2 (Visual Lip-Reading & Vitals):** Spatiotemporal computer vision \+ signal-processing physiological liveness.  
* **Brick 3 (Low-SNR Audio Restoration):** Supervised 1D waveform denoising for damaged or heavily degraded transducers.  
* **Brick 4 (Laya System 1 Router):** Non-autoregressive calibrated decision fusion \+ selective abstention under uncertainty.  
* **Brick 5 (Drosophila Connectome SNN):** Neuromorphic computing \+ backprop-free local synaptic plasticity.  
* **Brick 6 (NeuroMechFly / FlyGym 2.x):** Embodied biomechanical sensorimotor simulation in MuJoCo.

## **1\. Full Critical Forensic Audit: 8 Real Flaws Caught & Fixed**

Auditing the Phase 0–9 draft against current 2026 package specifications, hardware architecture, and ML failure modes exposes **eight critical flaws** that would have broken your build mid-way.

| \# | Severity | Flaw in Draft Syllabus | Forensic Reality (Verified) | Exact Architectural Fix |
| :---- | :---- | :---- | :---- | :---- |
| **1** | **CRITICAL (Blocker)** | Step 0.1.7 mandated **Python 3.10 or 3.11**. | flygym 2.x strictly requires **Python 3.12** (greater than or equal to 3.12 and less than 3.13). Installing 3.10/3.11 breaks FlyGym 2.x on Day 1\. | Lock the entire local environment strictly to **Python 3.12.x**, which also runs mediapipe Tasks API, laya, snnTorch, and fly-brain. |
| **2** | **CRITICAL (Blocker)** | Phase 2 relied on legacy MediaPipe Face Mesh (mp.solutions.face\_mesh). | Legacy Face Mesh is deprecated and replaced by the **MediaPipe Tasks API (FaceLandmarker)**. | Migrate immediately to FaceLandmarker (.task model). Bonus: it outputs **52 real-time facial Blendshapes** (jaw/lip kinematics) alongside 478 3D landmarks. |
| **3** | **HIGH (Hardware)** | Phase 3 assumed Linux hdajackretask works reliably on your laptop's 3.5mm port. | The **HP EliteBook 6 G1a** uses an **Audio by Poly Studio** subsystem with a **TRRS combo jack** and hardware DSP. Modern commercial combo jacks frequently lock output-to-input pin routing in codec firmware. | Treat ALSA retasking strictly as an optional Linux physics check. Build Brick 3 around a **guaranteed reproducible ML pipeline**: either a cheap \$3 passive piezo/earbud plugged into a USB mic adapter OR controlled heavy-diaphragm impulse-response degradation on real mic audio. |
| **4** | **HIGH (Overfitting)** | Phase 2 proposed training a 3D-CNN on **16 commands × 50 clips** (\~800 clips). | A 3D-CNN trained on \~800 single-speaker clips memorizes shirt color, background shadows, and clip duration rather than lip motion. | Shrink to **8 maximally distinct viseme commands** (WALK, STOP, LEFT, RIGHT, BACK, FORAGE, GROOM, FREEZE). Make a lightweight **Blendshape \+ Landmark Trajectory 1D-TCN** your primary model, and benchmark the 96×96 pixel 3D-CNN against it. |
| **5** | **HIGH (Calibration)** | Phase 4 gave Head D **17 Choice options** and didn't distinguish Laya confidence fields. | In Laya, Choice heads with **11 or more options** trigger different temperature-clamping behavior between Python and ONNX bundles, and temperature scaling calibrates answer\_confidence (max(p)), *not* entropy-based confidence. Also Laya 0.5+ defaults to a **0.8B VegaML** reader rather than the classic 421M encoder. | Keep every Choice head at **10 options or fewer** (aligning perfectly with the 8 commands \+ NO\_OP). Explicitly pin convaiinnovations/laya (fast ONNX encoder) vs. VegaML, and calibrate exclusively on answer\_confidence. |
| **6** | **HIGH (Latency)** | Phase 5 implied running the full 166k-neuron fly brain in real time alongside MuJoCo. | Whole-brain LIF simulations run in **several seconds per stimulus** on CPU—simulated milliseconds do not equal real-time wall-clock milliseconds. Also, PyTorch .to\_sparse\_csr() remains beta and can fail on some CPUs. | Split Brick 5 into two explicit runtimes: **(A) Live Interactive Sub-Connectome** (2k–5k neurons, COO/CSR sparse, under 15 ms/step) driving FlyGym live, and **(B) Full 127k–166k Whole-Brain Offline Benchmark** generating your research plots. |
| **7** | **MEDIUM (Leakage)** | Phase 1 recorded Authorized User and Impostors in separate sessions without background controls. | Audio Triplet Networks easily cheat by memorizing room AC hum, fan pitch, or mic gain differences between sessions rather than typing rhythm. | Record Genuine User and Impostors **interleaved in the exact same sitting on the same desk**, strip DC/low-frequency room hum, and run a mandatory **Silence-Only Control Test** (empty room audio must yield \~50% random chance). |
| **8** | **MEDIUM (Scope Bloat)** | Phases 6 & 8 included **Unity Engine** AND **PyInstaller/Nuitka .exe packaging**. | Since this runs **only on your laptop for interviews** and will never be ported or hosted, compiling MuJoCo \+ MediaPipe \+ ONNX \+ Laya into a .exe and building a Unity C\# bridge wastes 30–50 hours for zero ML interview credit. | **Cut PyInstaller .exe and Unity completely.** Use a single local start\_chimera.bat / start\_chimera.sh launcher inside your Python 3.12 venv running FastAPI \+ a clean local browser/desktop dashboard \+ native FlyGym MuJoCo viewer. |

## **2\. High-ROI Upgrades, Betterments & Interview Add-Ons**

### **Hardware Superpower You Missed on Your Laptop**

Your **HP EliteBook 6 G1a** runs on an **AMD Ryzen AI / Ryzen 200 series processor** with **DDR5-5600 RAM**, integrated **AMD Radeon graphics**, a **5MP IR webcam**, and an **integrated AMD Ryzen AI NPU (16 to 50 TOPS depending on exact SKU)**.

* **Upgrade 1 (Hardware-Accelerated ONNX):** Instead of pure slow CPU execution, benchmark **ONNX Runtime CPU vs. DirectML (Radeon iGPU)** on Windows—reporting both latencies in a boxplot immediately signals systems-level ML competence.  
* **Upgrade 2 (Linear/Log-STFT vs. Mel-Spectrogram Ablation):** Mel-spectrograms compress frequencies above 4 kHz because human speech energy sits low. Mechanical keyboard clicks and plastic chassis resonances carry massive discriminating energy between **4 kHz and 16 kHz**.

Look at how differently the same audio energy appears across Mel, Logarithmic, and Linear frequency scales below:  
In the top panel (**Mel**), high frequencies between 5,000 Hz and 10,000 Hz are squeezed into a narrow band, whereas the bottom panel (**Linear**) preserves wide vertical separation across upper frequencies. Running a controlled **Mel vs. Linear STFT vs. CQT (Constant-Q Transform)** ablation on Brick 1 is an easy, high-impact research betterment.

### **Four Additional ML Upgrades Worth Adding**

> 1. **Dual-Stream Visual Lip-Reading (Blendshapes \+ Pixels):** Feed MediaPipe FaceLandmarker's 52 ARKit Blendshapes (jawOpen, mouthFunnel, mouthPucker, mouthPressLeft/Right) into a tiny 1D-TCN alongside your 96×96 pixel model. Prove quantitatively that kinematic geometry resists dim lighting while pixels capture subtle tongue/teeth cues.  
> 2. **Statistical Significance Testing on Every Ablation:** Never report a single accuracy number. Run **5-seed or 5-fold session cross-validation** and compute **paired t-tests / Wilcoxon signed-rank p-values** between Real *Drosophila* Connectome vs. Shuffled Null Graph, and between Raw CNN vs. Laya-Routed Fusion.  
> 3. **Zero-Shot vs. Fine-Tuned Calibration Audit:** Measure Laya's Expected Calibration Error (ECE) and Brier Score across three stages: (a) Base Uncalibrated, (b) Fine-Tuned on Multi-Sensor Conflicts, and (c) Post-Hoc Temperature Scaled on answer\_confidence.  
> 4. **Deterministic Replay Mode (Anti-Demo-Curse Safety Net):** Add a single **"Live Sensors / Recorded Replay"** toggle to your dashboard. If an interview room has deafening construction noise or poor lighting, you can still demonstrate every kill-switch failover, boxplot, and NeuroMechFly freeze cleanly using pre-recorded real laptop sessions without faking outputs.

## **3\. Comprehensive Statistical Visualization & Plot Blueprint**

To make your GitHub repository and interview slide deck look like a rigorous ML engineering paper, generate every plot below automatically via a reproducible scripts/generate\_all\_plots.py pipeline (using matplotlib \+ seaborn saved as crisp 300 DPI PNGs and SVGs).

| Plot Type | Exact Brick(s) | What It Plots (X, Y, Grouping) | Why Interviewers Respect It |
| :---- | :---- | :---- | :---- |
| **Boxplots (with overlaid jittered points)** | **All Bricks (1–6)** | **1\.** Brick 1: Per-user Dwell & Flight timing distributions (ms) across Genuine User vs. Impostors 1–4. **2\.** Brick 3: Output $\Delta$SI-SDR (dB) distribution across SNR bins (-10 to \+10 dB) comparing Wiener Filter vs. 1D U-Net. **3\.** Brick 4/System: End-to-end latency (ms) distribution across CPU vs. DirectML across 500 ticks. **4\.** Brick 5: Accuracy spread over 10 random seeds for Real Connectome vs. Shuffled Graph vs. MLP. | Single mean numbers hide variance and outliers. Boxplots immediately expose tail latency spikes, interquartile stability, and non-overlapping distributions. |
| **Scatter Plots** | **Bricks 1, 2, 4, 5** | **1\.** Brick 1: 2D **t-SNE / UMAP scatter** of 128-dim Triplet embeddings colored by Typist ID. **2\.** Brick 1/2: **Input SNR (dB) vs. Prediction Confidence** scatter colored by Correct (green) vs. Wrong (red) to inspect calibration failures. **3\.** Brick 4: **Accuracy vs. Latency Pareto Scatter** comparing Laya ONNX, VegaML 0.8B, and local small LLM. **4\.** Brick 6: **2D Arena X-Y Trajectory Scatter** colored by instantaneous walking speed (mm/s). | Reveals cluster separability, failure boundaries, Pareto optimality, and exact physical spatial paths. |
| **Confusion Matrices (Normalized % \+ Raw Counts)** | **Bricks 1, 2, 4** | **1\.** Brick 1: 36×36 Keystroke Classification Matrix. **2\.** Brick 2: 9×9 Silent Command Matrix (8 commands \+ IDLE). **3\.** Brick 4: 5×5 Channel-Routing Matrix (KEYSTROKE, LIPS, RESTORED, FUSED, ABSTAIN). | Instantly diagnoses structural errors (e.g., physically adjacent keys G/H or visual homophenes) rather than hiding them behind overall accuracy. |
| **Heatmaps (Non-Confusion)** | **Bricks 1, 2, 3, 5** | **1\.** Brick 1: **Physical QWERTY Keyboard Accuracy Heatmap** (keys shaded by Top-1 accuracy). **2\.** Brick 1/3: **2D Time-Frequency Spectrogram Heatmaps** (Mel vs. Linear STFT; Degraded vs. Restored). **3\.** Brick 2: **52-Blendshape Feature Correlation Heatmap** \+ **Grad-CAM Lip Saliency Heatmap**. **4\.** Brick 5: **Connectome Synaptic Connectivity Sub-Matrix Heatmap** (Sensory → KC → MBON → Descending). | Turns high-dimensional physical, anatomical, and spatial relationships into 3-second visual insights. |
| **Violin & KDE Density Plots** | **Bricks 1 & 4** | Overlapping Cosine Distance density curves (Genuine User vs. Impostors) with vertical EER decision boundary; Confidence histogram split by Correct vs. Incorrect predictions. | Visually justifies exact decision thresholds and shows overlap risk directly. |
| **ROC, DET & Precision-Recall Curves** | **Bricks 1 & 2** | Typist Biometric ROC (AUC) \+ DET curve marking exact Equal Error Rate (EER %); rPPG Live vs. Spoof ROC; V-VAD Trigger Precision-Recall curve. | Industry-standard biometric and imbalanced-event evaluation curves. |
| **Reliability & Risk-Coverage Curves** | **Brick 4** | 10-bin Reliability Diagram (Before vs. After Temperature Scaling with ECE gap shading) \+ Selective Risk vs. Coverage curve showing error drop as abstention rises. | Proves mathematical understanding of uncertainty quantification and safe robotics gating. |
| **Biological & Physical Time-Series** | **Bricks 5, 6, 7** | Multi-layer **Spike Raster Plot**, **6-Leg Tripod Gait Stance Raster**, **Dopamine KC→MBON Weight Evolution**, and **Multi-Track Kill-Switch Failover Timeline**. | Connects ML decisions directly to biological dynamics and physical robot execution. |

## **4\. Full Ways to Gain, Synthesize & Validate Data (Zero Shortcuts)**

Every brick uses a **3-Layer Data Strategy**: (1) Public Pre-Training Data → (2) Controlled Synthetic Augmentation → (3) Tight Local Laptop Calibration Data.

| Brick | 1\. Public Datasets (Free Download) | 2\. Synthetic Data Generation | 3\. Custom Local Laptop Collection | Minimum Viable Target Size & Anti-Leakage Rule |
| :---- | :---- | :---- | :---- | :---- |
| **Brick 1A (Keystroke Audio)** | **Keystroke Acoustic Dataset (KAD)** (spatam/kad, Zenodo) — 36 classes (a–z, 0–9). | Mix real clicks with **DEMAND** room noise (SNR \+20 dB down to 0 dB), SpecAugment time/freq masking, ±10 ms shift, ±6 dB gain jitter. | Local Python script (sounddevice \+ pynput) flashing randomized prompts while capturing unfiltered 44.1 kHz PCM. | **50 strikes/key** (1,800 isolated clicks) \+ **15 min continuous typing** across 3 separate sittings. **Rule:** Split strictly by sitting (Session 3 \= blind test). |
| **Brick 1B (Typist ID)** | **CMU Keystroke Dynamics** (DSL-StrongPasswordData.txt, 51 subjects × 400 reps) for timing pre-validation. | Time-warping (±5% speed jitter) and random single-stroke dropout on training windows only. | Record **yourself \+ 4 friends** typing the exact same 20 sentences **interleaved in the same room/session** on your laptop. | **200 sliding windows** (20 keys/window) for you \+ **100 windows per friend**. **Rule:** Run Silence-Only Control Test to confirm zero room-hum cheating. |
| **Brick 2 (Silent Lips \+ Vitals)** | **GRID Corpus** (constrained grammar) or **LRW** subset (500 words) for visual transfer learning; **UBFC-rPPG** / **PURE** for pulse verification. | Horizontal flip, ±8% affine crop zoom, brightness/contrast jitter, temporal speed stretch (±15%), simulated 10% frame drop. | Prompt-driven 30 FPS recorder using FaceLandmarker saving **both** 52-Blendshape .npy vectors and 96×96 grayscale lip crops \+ 200 IDLE clips (blinking/yawning/resting) \+ 30 smartphone-photo spoof clips. | **60 clips × 8 commands** (480 clips) \+ **200 idle clips** across bright/dim lighting and ±15° yaw. **Rule:** Split by recording block, never frame-shuffle. |
| **Brick 3 (Audio Restorer)** | **VoiceBank-DEMAND** (paired clean VCTK \+ 10 noise types) \+ **Microsoft DNS Challenge** noise/RIR subset. | Apply measured heavy-diaphragm LPF roll-off (above 3.5 kHz) \+ 50 Hz India AC mains hum \+ thermal white floor to clean VoiceBank/KAD audio. | Simultaneously record Clean Mic (target) \+ Degraded Transducer / Retasked Headphones (input) playing commands and typing; align lag via cross-correlation to under 1 ms. | **10–15 minutes paired audio** (\~600–900 overlapping 1-second frames) for Stage-2 fine-tuning after Stage-1 VoiceBank pre-training. |
| **Brick 4 (Laya Router)** | Zero external dataset needed—uses Laya open weights as base. | Programmatically perturb saved JSON outputs from Bricks 1–3 across all 6 failure regimes (kill-switches, low SNR, homophene ties, impostor spikes, total blackout). | Record **300–500 genuinely live** multi-sensor conflict & failover snapshots on your laptop strictly reserved for validation, temperature calibration, and blind testing. | **3,000 synthetic train rows** \+ **500 genuine live val/test rows**. **Rule:** Never fit temperature $T$ on training rows or report ECE on the calibration split. |
| **Brick 5 & 6 (Fly Brain \+ FlyGym)** | **FlyWire v783** (Completeness\_783.csv, Connectivity\_783.parquet), **MaleCNS v1.0**, and **FlyGym 2.x** micro-CT assets (auto-downloaded from S3 on first run). | Generate Maslov-Sneppen degree-preserving rewired null graphs (10 seeds) \+ synthetic Poisson spike dropout sweeps (0–50%) for statistical ablations. | Closed-loop MuJoCo rollout telemetry logged automatically during live and replay runs. | 10 random seeds × 6 noise levels for every ablation boxplot so error bars are statistically tight. |

## **5\. Complete Prerequisites & What to Prepare Before Day 1**

### **A. Conceptual & Mathematical Prerequisites (What You Must Be Ready to Explain in Interviews)**

You do not need a PhD, but you must be fluent in these eight concepts because interviewers *will* ask "why this math?":

> 1. **Audio DSP Basics:** Sampling rate (Nyquist limit), Short-Time Fourier Transform (STFT), windowing, Mel vs. Linear frequency scales, and Scale-Invariant Signal-to-Distortion Ratio (SI-SDR).  
> 2. **Metric Learning:** Cosine similarity vs. Euclidean distance, **Triplet Margin Loss**, Hard Negative Mining, and biometric **FAR / FRR / EER** trade-offs.  
> 3. **Spatiotemporal Deep Learning:** Difference between 2D CNNs, 3D Convolutions, Temporal Convolutional Networks (1D-TCN), and Bidirectional GRUs; preventing overfitting via transfer learning and regularization.  
> 4. **Probability Calibration:** Why standard Softmax outputs are overconfident, **Expected Calibration Error (ECE)**, **Brier Score**, Post-Hoc **Temperature Scaling**, and **Risk-Coverage Abstention**.  
> 5. **Spiking Neural Networks (SNNs):** Leaky Integrate-and-Fire (LIF) differential equation (membrane decay $\tau$, threshold, reset, refractory period), rate vs. latency coding, sparse matrix multiplication (COO/CSR), and three-factor **Dopamine Eligibility Traces** (why it learns without backprop).  
> 6. **Biomechanical Control Basics:** Central Pattern Generators (CPGs), alternating tripod gait, and descending/ascending CNS pathways.  
> 7. **Experimental Rigor:** Data leakage traps (session-level vs. window-level splits), ablation design, null-model controls (degree-preserving graph rewiring), and non-parametric significance testing.  
> 8. **ML Systems Engineering:** ONNX graph export, numerical parity verification, FP32 vs. INT8 quantization trade-offs, and asynchronous ring-buffer concurrency.

### **B. Software, Accounts & Physical Hardware Preparation Checklist**

* **OS & Drivers:**  
  * Windows 11 \+ Linux (optional dual-boot solely if testing ALSA hdajackretask on Brick 3; everything else runs cleanly on Windows 11 or Linux).  
  * Disable **HP Poly Studio / Windows Audio Enhancements** (AI Noise Removal, Echo Cancellation, Beamforming) before recording a single Brick 1 audio sample.  
  * Install **Python 3.12.x** (exact minor version required by flygym 2.x), **Git**, **Git LFS**, **Audacity** (for waveform visual checks), and **VS Code**.  
* **Cloud Training Accounts:**  
  * Set up **1 primary Google Drive Hub** (CHIMERA\_CLOUD\_HUB/) shared across 2–3 Google accounts for Colab T4 rotation \+ **1–2 Kaggle accounts** (30 hrs/week free Dual-T4 GPUs—Kaggle is generally more reliable than Colab free tier for multi-hour training).  
  * Prepare one reusable **Resumable Checkpoint Template** saving epoch, model\_state\_dict, optimizer\_state\_dict, scheduler\_state\_dict, best\_metric, and csv\_history.  
* **Physical Room & Hardware Prep:**  
  * One consistent flat wooden desk \+ stable front lighting (avoid strong backlight behind your chair for FaceLandmarker and rPPG).  
  * One pair of cheap **passive wired 3.5mm earbuds/headphones without an inline mic** (plus an optional \$3 USB audio dongle if your EliteBook's combo jack locks ALSA retasking).  
  * Recruit **4 classmates/friends** for one 20-minute interleaved typing session so your Typist Biometric dataset is genuinely multi-user and leak-free.

### **C. Realistic Interview-First Execution Order (So You Always Have a Demo Ready)**

Do not wait until Week 8 to have something showable. Build in **demoable vertical slices**:

> 1. **Milestone 1 (MVP Interview Ready — Weeks 1–2):** **Brick 1 (Typist ID \+ Acoustic Keystroke \+ Linear vs. Mel Ablation) \+ Brick 4 (Laya Domain/Trust Router)** → You already have a killer live demo ("Impostor Handover" \+ calibrated probability dashboard \+ boxplots/ROC/confusion matrices).  
> 2. **Milestone 2 (Cross-Sensor Fusion — Weeks 3–4):** Add **Brick 2 (FaceLandmarker 52-Blendshape \+ Lip-Crop 8-Command Silent Reader \+ rPPG Liveness)** \+ **Mic/Cam Kill-Switches** → Now you demonstrate live zero-audio failover\!  
> 3. **Milestone 3 (Embodied Bio-Robotics — Weeks 5–6):** Add **Brick 5 (Sub-Connectome SNN \+ Offline Full-Brain Ablation)** \+ **Brick 6 (FlyGym 2.x 3D Walking Fly \+ Bio-Freeze)** → Now you have the show-stopping 3D robotics centerpiece.  
> 4. **Milestone 4 (Sensor-Failure Recovery Polish — Week 7):** Add **Brick 3 (1D U-Net Low-SNR Audio Restorer)** \+ generate the full 300-DPI statistical plot gallery and rehearse your 5-minute demo.

## **6\. Audited Phase 0 Skeleton (Ready to Initialize Locally)**

Applying every forensic fix above (Python 3.12, FaceLandmarker Tasks API, 8 commands, no .exe/Unity bloat, DirectML/CPU ONNX, and clean local launcher), here is your exact audited folder structure and core configuration template:

### **Audited Repository Tree**

Plaintext  
project-chimera/  
├── README.md                           \# Hero GIF, architecture, master metrics table, ethics/scope note  
├── .gitignore                          \# Excludes raw .wav/.mp4/.npy/.pth, caches, .venv  
├── chimera\_config.yaml                 \# Master PnC switches, hardware kill-switches, thresholds  
├── start\_chimera.bat                   \# One-click Windows local launcher (activates .venv \+ UI)  
├── start\_chimera.sh                    \# One-click Linux local launcher  
├── requirements\_local\_py312.txt        \# Lean Python 3.12 local runtime (ONNX, FlyGym 2.x, Laya, MediaPipe)  
├── requirements\_cloud\_train.txt        \# Heavy Kaggle/Colab CUDA training dependencies  
├── assets/  
│   ├── face\_landmarker.task            \# Official MediaPipe Tasks FaceLandmarker model bundle  
│   └── connectome/                     \# FlyWire v783 CSV/Parquet & extracted live sub-connectome  
├── core/  
│   ├── bus.py                          \# AsyncIO / ring-buffer JSON telemetry contract  
│   ├── kill\_switch.py                  \# Hard software circuit-breakers (Mic, Cam, Transducer, Keyboard)  
│   ├── fsm.py                          \# Anti-interference finite state machine & Bio-Freeze gate  
│   ├── onnx\_runner.py                  \# Unified CPU / DirectML ONNX loader \+ latency profiler  
│   └── replay.py                       \# Deterministic session recorder & backup demo replayer  
├── bricks/  
│   ├── brick1\_acoustic\_key\_id/         \# Collector, Mel vs Linear STFT, CNN, Triplet Net, Silence Control  
│   ├── brick2\_visual\_lips\_rppg/        \# FaceLandmarker 52-Blendshape TCN, 96x96 Lip CNN, rPPG POS, Gaze  
│   ├── brick3\_low\_snr\_restorer/        \# Degradation simulator, optional ALSA guide, 1D U-Net Autoencoder  
│   ├── brick4\_laya\_router/             \# \<=10-option schemas, conflict generator, temp calibration on max(p)  
│   ├── brick5\_flybrain\_snn/            \# Live sub-connectome \+ full-brain offline snnTorch/NumPy ablations  
│   └── brick6\_neuromechfly/            \# FlyGym 2.x arena, Brain-to-VNC bridge, Bio-Freeze controller  
├── ui/  
│   ├── server.py                       \# Local FastAPI \+ WebSocket telemetry & frame streamer  
│   └── dashboard/                      \# Modular 7-panel Mission Control HTML/JS/CSS \+ layout presets  
├── notebooks/                          \# Numbered Kaggle/Colab training notebooks with full checkpointing  
│   ├── 01\_brick1\_acoustic\_cnn\_and\_triplet.ipynb  
│   ├── 02\_brick2\_blendshape\_and\_lip\_vision.ipynb  
│   ├── 03\_brick3\_1d\_unet\_denoiser.ipynb  
│   ├── 04\_brick4\_laya\_finetune\_calibration.ipynb  
│   └── 05\_brick5\_full\_connectome\_ablations.ipynb  
├── scripts/  
│   ├── check\_hardware.py               \# Verifies Python 3.12, unfiltered mic spikes, 30fps cam, FlyGym  
│   └── generate\_all\_plots.py           \# Auto-generates all boxplots, scatter plots, heatmaps, ROC, ECE  
└── experiments/                        \# Auto-saved CSV metrics, p-values, and 300-DPI PNG/SVG figures

### **Audited requirements\_local\_py312.txt (Core Pinned Stack)**

Plaintext  
\# Requires Python 3.12.x (mandatory for flygym 2.x)  
numpy\>=2.0.2  
scipy\>=1.14.0  
pandas\>=2.2.0  
pyyaml\>=6.0.2  
onnxruntime-directml\>=1.20.0; sys\_platform \== "win32"  
onnxruntime\>=1.20.0; sys\_platform \!= "win32"  
torch\>=2.8.0  
snntorch\>=0.9.4  
fastparquet\>=2024.11.0  
flygym\>=2.0.1  
laya\>=0.5.0  
mediapipe\>=0.10.21  
opencv-python\>=4.10.0  
sounddevice\>=0.5.0  
librosa\>=0.10.2  
pynput\>=1.7.7  
fastapi\>=0.115.0  
uvicorn\>=0.32.0  
matplotlib\>=3.9.4  
seaborn\>=0.13.2  
scikit-learn\>=1.5.2

### **Audited chimera\_config.yaml Template**

YAML  
project:  
  name: "Project CHIMERA"  
  mode: "live"                        \# "live" \| "replay" (deterministic backup demo)  
  replay\_session\_path: "experiments/sessions/demo\_backup.jsonl"  
  onnx\_provider: "DmlExecutionProvider"  \# Auto-falls back to "CPUExecutionProvider"

hardware\_kill\_switches:  
  internal\_mic\_on: true  
  webcam\_on: true  
  degraded\_transducer\_on: false       \# Enable when testing Brick 3 recovery  
  keyboard\_input\_on: true  
  synthetic\_noise\_level: 0.0          \# 0.0 to 0.8 live interview stress slider

bricks:  
  brick1\_acoustic\_key\_id:  
    enabled: true  
    feature\_mode: "linear\_stft"       \# "mel" \| "linear\_stft" \| "cqt"  
    eer\_threshold: 0.34               \# Populated from validation DET curve  
    silence\_control\_verified: false  
  brick2\_visual\_lips\_rppg:  
    enabled: true  
    backend: "blendshape\_tcn"         \# "blendshape\_tcn" \| "lip\_3dcnn" \| "hybrid"  
    commands: \["WALK", "STOP", "LEFT", "RIGHT", "BACK", "FORAGE", "GROOM", "FREEZE"\]  
    rppg\_liveness\_threshold: 0.45  
  brick3\_low\_snr\_restorer:  
    enabled: false  
    capture\_mode: "degraded\_sim"      \# "alsa\_retask" \| "usb\_piezo" \| "degraded\_sim"  
  brick4\_laya\_router:  
    enabled: true  
    model\_id: "convaiinnovations/laya"  \# Classic fast ONNX encoder (\<10 choices/head)  
    confidence\_metric: "answer\_confidence"  \# max(p), strictly matched to temp scaling  
    abstain\_threshold: 0.72  
    impostor\_lockout\_threshold: 0.30  
  brick5\_flybrain\_snn:  
    enabled: true  
    runtime\_profile: "live\_subconnectome"  \# "live\_subconnectome" \| "full\_offline\_benchmark"  
    sparse\_format: "coo"              \# Safe fallback if PyTorch CSR beta fails on CPU  
    ablation\_mode: "real\_connectome"  \# "real\_connectome" \| "shuffled\_null" \| "mlp\_baseline"  
    dopamine\_plasticity: true  
  brick6\_neuromechfly:  
    enabled: true  
    viewer: "mujoco\_native"           \# "mujoco\_native" \| "headless\_stream"  
    bio\_freeze\_on\_lockout: true

## **Interactive Forensic Audit & Risk-Mitigation Explorer**

Step through the four critical architectural risk clusters uncovered in this audit—or click any brick node to inspect its verified flaws, data strategy, mandatory statistical plots, and upgraded design: