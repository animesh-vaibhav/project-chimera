# **PROJECT CHIMERA: MASTER ENGINEERING SYLLABUS & RECONSTRUCTION MANUAL**

**Version:** 1.0 (Draft for Assessment)  
**Scope:** End-to-End Modular Bio-Silicon Cyber-Physical ML Framework (Zero-Code Procedural Specification)  
**Target Runtime Hardware:** Local Laptop (32 GB RAM, CPU / Integrated Graphics, Windows \+ Linux Dual-Boot)  
**Target Training Hardware:** Free Cloud GPUs (Google Colab T4 & Kaggle Dual-T4) via Shared Google Drive Rotation  
**Distribution Target:** Single Self-Contained Portable Folder with One-Click Launcher (CHIMERA.exe on Windows / chimera on Linux)

## **DOCUMENT OVERVIEW & ARCHITECTURAL DECISIONS**

### **1\. System Philosophy: Modular "Lego-Brick" Design \+ PnC Interconnectivity**

Every core machine learning module in this syllabus is engineered as a **strictly independent brick** with its own folder, dataset pipeline, training notebook, evaluation plots, ONNX weights, and standalone test mode. Every brick communicates using one unified JSON/shared-memory message contract so that:

> 1. Any single brick can be launched, benchmarked, and demonstrated alone.  
> 2. Any permutation or combination (2, 3, 4, 5, or all 6 bricks) can be snapped together dynamically via configuration switches without modifying model internals.  
> 3. Hardware kill-switches (disabling Camera, Internal Mic, Headphones, or Keyboard) trigger **Cross-Sensor Recovery**, where the System 1 Executive Router automatically shifts sensing to surviving modalities so the simulated biological agent keeps functioning.

### **2\. Visualization & Showcase Engine Verdict: Unity vs. MuJoCo \+ Local Web/Desktop Mission Control**

Before building, lock in the rendering architecture so the laptop's 32 GB RAM and integrated GPU are never bottlenecked:

| Architecture Option | How It Works | Pros | Cons on 32 GB CPU Laptop | Verdict |
| :---- | :---- | :---- | :---- | :---- |
| **Option A: MuJoCo (FlyGym 2.x) \+ FastAPI \+ Local React/Three.js or PySide6 UI (Recommended)** | Physics and 3D fly run natively in Python via MuJoCo. Live video frames, sensor kill-switches, spectrograms, and probability gauges stream into one sleek local Mission Control window. | Zero cross-engine serialization lag; runs smoothly on CPU; packages cleanly into a single portable folder via PyInstaller or Nuitka; total RAM under 10 GB. | Lighting looks scientific/robotics-grade rather than AAA cinematic game graphics. | **PRIMARY ENGINE (Build This First)** |
| **Option B: Unity Engine Front-End Bridge (Optional Upgrade)** | Python runs all ML models \+ MuJoCo physics headlessly and streams 60+ leg joint angles over local UDP/WebSockets at 60 Hz to a Unity 3D scene. | Cinematic shadows, custom lab arenas, dramatic camera angles, flashy exhibition visuals. | Doubles build size; requires maintaining two separate codebases (Python \+ C\#); integrated graphics can stutter when rendering Unity \+ OpenCV \+ ONNX simultaneously. | **OPTIONAL ADD-ON (Phase 8 Extension)** |

### **3\. Pre-Built Open-Source Assets, Datasets & Simulators to Integrate (Web Research Inventory)**

To avoid reinventing wheels and ensure academic credibility during technical interviews, integrate these verified public resources directly into the respective phases:

| Target Brick | Pre-Built Resource / Dataset | Technical Role & Why to Integrate |
| :---- | :---- | :---- |
| **Brick 1A (Keystroke Audio)** | **Keystroke Acoustic Dataset (KAD)** (spatam/kad, IEEE Access 2025, Zenodo DOI 10.5281/zenodo.14809537) | Provides 36-class (a–z, 0–9) segmented keystroke .wav recordings (based on Harrison et al. methodology) for pre-training before fine-tuning on your own laptop's keyboard. |
| **Brick 1B (Typist Identity)** | **CMU Keystroke Dynamics Benchmark Dataset** (DSL-StrongPasswordData.txt) | Contains timing rhythms (dwell/flight) from 51 typists across 400 repetitions each; ideal for pre-training and validating your Triplet Network anomaly detector. |
| **Brick 2 (Lip-Reading)** | **GRID Corpus** & **LRW (Lip Reading in the Wild)** | GRID provides clean constrained-grammar video clips ideal for high-accuracy command pre-training; LRW provides 500 word classes for transfer learning. |
| **Brick 3 (Audio Restorer)** | **VoiceBank-DEMAND** & **Microsoft DNS Challenge** | Paired clean speech (CSTR VCTK / LibriSpeech) \+ 10 to 150+ real environmental noise profiles and room impulse responses for pre-training your 1D denoising autoencoder before adapting to retasked headphone static. |
| **Brick 4 (System 1 Router)** | **Laya (convaiinnovations/laya, Apache 2.0)** \+ **@receptron/laya ONNX Runtime** \+ **TypeSafe Jev** | Laya runs locally via ONNX (\~1.7 GB fp32) or Python (pip install laya, laya\[onnx\], laya\[serve\]), supports text/image/audio/video in v0.5, fine-tunes on Kaggle's free 2× T4 GPUs, and updates online in 34 seconds on 8 CPU threads (6.4 GB RAM). Jev (API) serves as an optional zero-shot benchmark reference. |
| **Brick 5 (Fly Brain SNN)** | **Neuromorphicism/fly-brain-snntorch** \+ **philshiu/Drosophila\_brain\_model** (FlyWire v783) \+ **flyconnectome/2025malecns** (MaleCNS, Sept 2026\) | Sparse snnTorch / Brian2 leaky integrate-and-fire models of the real *Drosophila* connectome with ready-made sensory experiments (vision, auditory, olfactory, taste) that run even on 4–8 GB RAM laptops. |
| **Brick 6 (3D Embodied Fly)** | **NeuroMechFly v2 & FlyGym** (NeLy-EPFL, MuJoCo) | Standardized biomechanical fruit fly digital twin running in MuJoCo with compound eyes, antennae, and separate Brain/Ventral Nerve Cord interfaces. |
| **Packaging** | **PyInstaller** or **Nuitka** (--standalone one-folder mode) | Bundles Python, ONNX Runtime, MuJoCo, and UI into a single portable folder with zero external installation needed. |

## **PHASE 0: FOUNDATION, HARDWARE PREP, VERSION CONTROL & CLOUD WORKFLOW**

### **Topic 0.1: Dual-Environment & Local System Preparation**

> 1. **Partition & OS Role Assignment**  
   * **Step 0.1.1:** Designate **Linux** as your primary hardware-experimentation and ALSA jack-retasking environment (required for Brick 3 speaker-to-mic pin overrides).  
   * **Step 0.1.2:** Designate **Windows** (or Linux) as your primary showcase and final packaging environment, keeping all Python code strictly cross-platform (using OS-agnostic file paths and conditional hardware drivers).  
> 2. **Audio Hardware Unfiltering (Mandatory for Bricks 1 & 3\)**  
   * **Step 0.1.3 (Windows):** Open classic Sound Control Panel → Recording tab → Microphone Array Properties → Advanced tab → disable "Enable audio enhancements." Open vendor audio control software (HP Audio Control / Realtek Audio Console) → Microphone settings → turn OFF AI Noise Removal, Noise Suppression, Acoustic Echo Cancellation, and Beamforming.  
   * **Step 0.1.4 (Linux):** Install ALSA utilities and PulseAudio/PipeWire volume control (pavucontrol). Verify raw uncompressed PCM capture at 44,100 Hz / 16-bit mono and stereo channels without software noise-gate filters active.  
   * **Step 0.1.5 (Hardware Verification Test):** Record a 10-second ambient test in Audacity while typing 5 keys slowly and tapping the desk 5 times. Visually inspect the waveform to confirm sharp vertical amplitude spikes above the noise floor for every strike. If spikes are flat or muffled, an OS noise filter is still active—resolve before continuing.  
> 3. **Webcam Verification (Mandatory for Brick 2\)**  
   * **Step 0.1.6:** Verify your built-in webcam delivers a consistent 30 FPS at 640×480 or 1280×720 resolution in standard room lighting with auto-exposure locked or stable so frame timestamps do not drift.  
> 4. **Isolated Python Environment Setup**  
   * **Step 0.1.7:** Install Python 3.10 or 3.11 (avoid bleeding-edge versions that lag behind PyTorch/MediaPipe/MuJoCo pre-compiled wheels).  
   * **Step 0.1.8:** Create a clean project-specific virtual environment inside the repository root and maintain two separate dependency manifests:  
     * requirements\_train.txt (heavy training tools: PyTorch CUDA, timm, transformers, wandb/TensorBoard, datasets — used on Colab/Kaggle).  
     * requirements\_local.txt (lean local runtime: onnxruntime, numpy, scipy, librosa, sounddevice, opencv-python, mediapipe, snntorch, flygym, fastapi, uvicorn, laya — used on the 32 GB laptop).

### **Topic 0.2: Professional Git & GitHub Version Control Architecture**

> 1. **Repository Initialization & Directory Blueprint**  
   * **Step 0.2.1:** Create a public GitHub repository named project-chimera-bio-silicon-hri (with an MIT or Apache 2.0 license and a strict Python \+ ML .gitignore).  
   * **Step 0.2.2:** Establish the exact modular folder structure on Day 1 so every brick stays isolated:  
     * bricks/brick1\_acoustic\_keystroke/ (Keystroke CNN \+ Typist Triplet Net \+ Privacy Masker)  
     * bricks/brick2\_visual\_lipreader/ (Lip 3D-CNN \+ Optional Gaze/rPPG)  
     * bricks/brick3\_transducer\_denoiser/ (ALSA Retask Guide \+ 1D Autoencoder)  
     * bricks/brick4\_system1\_router/ (Laya/Jev Schemas \+ Calibration \+ Conflict Simulator)  
     * bricks/brick5\_flybrain\_snn/ (Connectome Graph \+ snnTorch LIF \+ Dopamine Loop \+ Ablations)  
     * bricks/brick6\_embodied\_fly/ (FlyGym 2.x MuJoCo Arena \+ Brain-to-VNC Bridge)  
     * core/ (Shared JSON Bus, Kill-Switch Controller, Finite State Machine, ONNX Loader)  
     * ui/ (Mission Control Dashboard \+ Customizable Layout Configs)  
     * notebooks/ (Clean Kaggle & Colab Training Pipelines, numbered serially)  
     * experiments/ (All generated CSV logs, plots, confusion matrices, ECE charts, and benchmark tables)  
     * packaging/ (PyInstaller/Nuitka spec files and single-folder build scripts)  
     * docs/ (This Master Syllabus, Architecture Diagrams, Hardware Safety & Revert Guides)  
> 2. **Large File & Weight Management (Never Bloat Git)**  
   * **Step 0.2.3:** Add \*.wav, \*.mp4, \*.npy, \*.pth, \*.onnx, and data/raw/ to .gitignore so GitHub never rejects pushes over the 100 MB limit.  
   * **Step 0.2.4:** Use **Git LFS** (or **DVC** linked to Google Drive / Hugging Face Hub) exclusively for versioned production .onnx weights and final evaluation plots, storing a lightweight model\_manifest.json (containing SHA-256 checksums, training hyperparameters, and download URLs) inside standard Git.  
> 3. **Branching, Commit & Tagging Discipline**  
   * **Step 0.2.5:** Protect the main branch so only verified, working milestones enter main.  
   * **Step 0.2.6:** Create one feature branch per brick (feat/brick1-acoustic-keylogger, feat/brick2-lip-reader, etc.) and one integration branch per PnC tier (feat/pnc-tier2-ghost-logger, feat/pnc-full-chimera).  
   * **Step 0.2.7:** Enforce **Conventional Commits** (feat:, fix:, data:, exp:, docs:, build:) so your GitHub commit history reads like a senior engineering team's log.  
   * **Step 0.2.8:** Create an annotated Git Release Tag after every completed phase (v0.1-brick1-solo, v0.2-brick2-solo, ..., v1.0-chimera-portable).

### **Topic 0.3: The Shared Interconnect Contract (JSON Telemetry Bus)**

To guarantee that every brick works both solo and in any PnC combination without rewriting code, define this contract before building Brick 1:

> 1. **Standardized Packet Schema**  
   * **Step 0.3.1:** Every perception brick publishes a uniform dictionary/JSON packet on every inference tick containing seven mandatory fields:  
     * timestamp\_ms (high-precision monotonic UTC/local clock for audio-video synchronization).  
     * brick\_id (unique identifier, e.g., brick1\_key\_id, brick2\_lips, brick3\_denoiser).  
     * hardware\_status (ACTIVE, DEGRADED, KILLED\_BY\_SWITCH, HARDWARE\_MISSING).  
     * signal\_quality\_snr (normalized 0.0 to 1.0 health metric of raw sensor input).  
     * top\_k\_predictions (list of top-3 predicted tokens/commands with raw probabilities).  
     * biometric\_vector\_score (cosine distance or liveness confidence when applicable, else null).  
     * inference\_latency\_ms (exact local execution time for live dashboard profiling).  
> 2. **Solo vs. Connected Runner Wrapper**  
   * **Step 0.3.2:** Design a universal configuration file (chimera\_config.yaml) listing boolean flags for every brick (enabled: true/false) and every physical sensor (mic\_on, cam\_on, retask\_jack\_on, keyboard\_on).  
   * **Step 0.3.3:** When only one brick is enabled: true, the runner launches that brick's lightweight CLI/window test harness directly. When two or more bricks are enabled, the runner spins up the in-memory AsyncIO/ZeroMQ telemetry bus and routes packets automatically according to the PnC matrix.

### **Topic 0.4: Multi-Account Cloud GPU Training & Rotation Protocol (Colab & Kaggle)**

Because heavy training (3D-CNNs, ResNets, Autoencoders, Laya fine-tuning) runs on free cloud tiers with session and weekly GPU limits, standardize this zero-data-loss rotation workflow:

> 1. **Shared Drive Hub Setup**  
   * **Step 0.4.1:** Create one dedicated master folder in Google Drive (CHIMERA\_CLOUD\_HUB/) with subfolders: datasets\_preprocessed/, checkpoints/, logs/, and exported\_onnx/.  
   * **Step 0.4.2:** Share CHIMERA\_CLOUD\_HUB/ with "Editor" permissions across 2–3 secondary accounts (for Colab) and upload preprocessed .npy / .npz datasets as private Kaggle Datasets (shared across Kaggle accounts if needed).  
> 2. **Strict Pre-Upload Compression Rule**  
   * **Step 0.4.3:** Never upload raw .mp4 videos or thousands of tiny loose .wav files to Google Drive—Drive I/O throttling will stall GPU utilization below 5%. Always preprocess locally into packed binary shards (.npz, .hdf5, or PyTorch .pt tensor chunks of 100–250 MB each).  
> 3. **Resumable Full-State Checkpointing Rule**  
   * **Step 0.4.4:** Every training notebook MUST save a complete checkpoint file (latest\_checkpoint.pth) after every epoch (or every 5 minutes) containing six items:  
     1. Current epoch and global\_step  
     2. model\_state\_dict (learned weights)  
     3. optimizer\_state\_dict (Adam/AdamW momentum buffers—omitting this causes loss spikes when switching accounts)  
     4. scheduler\_state\_dict (learning rate decay position)  
     5. best\_val\_metric (so best\_model.pth is only overwritten on genuine improvement)  
     6. history\_log (all epoch train/val losses and metrics appended to a CSV on Drive so plots remain continuous across account switches)  
   * **Step 0.4.5:** At the start of every notebook cell, automatically check if latest\_checkpoint.pth exists; if found, load all six items and resume from epoch \+ 1 seamlessly on the new account.

## **PHASE 1: BRICK 1 — ACOUSTIC KEYSTROKE INFERENCE, TYPIST IDENTIFICATION & DEFENSIVE PRIVACY SHIELD**

**Brick Objective:** Transform raw internal laptop microphone audio into three simultaneous outputs: (A) predicted characters/commands, (B) continuous biometric verification of *who* is typing, and (C) an optional defensive privacy shield that audits and jams acoustic leakage.

### **Topic 1.1: Pre-Built Datasets & Custom Local Data Collection Protocol**

> 1. **External Pre-Training Data Acquisition**  
   * **Step 1.1.1:** Download the **Keystroke Acoustic Dataset (KAD)** (spatam/kad) to pre-train your spectrogram CNN feature extractor on standardized 36-class (a–z, 0–9) key clicks.  
   * **Step 1.1.2:** Download the **CMU Keystroke Dynamics Dataset** (DSL-StrongPasswordData.txt) to validate your timing-based biometric authentication metrics and threshold calibration.  
> 2. **Custom Laptop Keystroke Audio Collection (Domain Adaptation)**  
   * **Step 1.1.3:** Build a local synchronous data-collector utility that listens simultaneously to OS keyboard events (key-down timestamp, key-up timestamp, key label) and the unfiltered 44.1 kHz microphone stream.  
   * **Step 1.1.4 (Isolated Key Corpus):** Record 36 target classes (a–z, 0–9, Space, Enter, Backspace). Press each key 50–75 times in randomized order (not aaaaa...—randomized prompts prevent the model from cheating on rhythmic repetition). Keep natural finger posture and slight typing-force variation.  
   * **Step 1.1.5 (Natural Typing & Command Corpus):** Record 10–15 minutes of continuous typing across three distinct text domains: (a) natural English prose, (b) robot command strings (WALK, TURN\_LEFT, FORAGE, HALT, LOCK), and (c) randomized password/code strings.  
   * **Step 1.1.6 (Multi-User Impostor Corpus for Typist ID):** Record 5–10 minutes of natural typing from **yourself (Authorized User, Label \= 0\)** across 3 different sessions (morning/evening, relaxed/fast) and recruit **3 to 5 friends/society teammates (Impostors, Labels \= 1..N)** typing the exact same prompt sentences on your exact same laptop. This guarantees the model learns *who* is typing rather than *which keyboard* is used.

### **Topic 1.2: Signal Preprocessing, Slicing & Data Augmentation**

> 1. **Transient Peak Detection & Slicing**  
   * **Step 1.2.1:** Apply a gentle high-pass filter (cutoff \~100 Hz) to strip low-frequency laptop fan hum and AC electrical buzz without touching crisp keystroke transients.  
   * **Step 1.2.2:** Use an energy-threshold / Fast Fourier Transform (FFT) onset detector (comparing short-time energy against a rolling noise floor) aligned with ground-truth key-down timestamps to extract an exact fixed window around each keystroke (e.g., 30 ms before peak to 220 ms after peak \= 250 ms slice).  
   * **Step 1.2.3:** Verify peak alignment visually on 20 random slices; misaligned peaks destroy CNN spatial invariance.  
> 2. **Feature Representation Dual-Extraction**  
   * **Step 1.2.4 (For Acoustic CNN & Audio Biometrics):** Convert each 250 ms slice into a 2D Log-Mel Spectrogram (e.g., 64 or 128 Mel frequency bins × 64 time frames, normalized zero-mean unit-variance per sample).  
   * **Step 1.2.5 (For Timing Biometrics):** For every consecutive keystroke pair $({k}_{i},{k}_{i+1})$, compute four canonical keystroke dynamics features:  
     * **Dwell Time (Hold):** Time from key-down to key-up of key ${k}_{i}$.  
     * **Flight Time (UD):** Time from key-up of ${k}_{i}$ to key-down of ${k}_{i+1}$.  
     * **Press-to-Press (DD):** Time from key-down of ${k}_{i}$ to key-down of ${k}_{i+1}$.  
     * **Release-to-Release (UU):** Time from key-up of ${k}_{i}$ to key-up of ${k}_{i+1}$.  
     * Group consecutive strokes into sliding windows of 15–20 keystrokes to form fixed-shape timing sequences.  
> 3. **Leakage-Free Splitting & Augmentation**  
   * **Step 1.2.6:** Split datasets strictly by **recording session** (never random-shuffle overlapping sliding windows across train and test, which causes artificial 99% data leakage). Reserve Session 3 exclusively as your blind test set.  
   * **Step 1.2.7:** Apply training-only augmentations: **SpecAugment** (random time masking and frequency masking bars on Mel-spectrograms), slight time-shifting (±10 ms), gain jitter (±6 dB), and synthetic room-noise injection (mixing DEMAND/office noise at SNR levels from \+20 dB down to 0 dB).  
   * **Step 1.2.8:** Pack preprocessed train/val/test tensors into compressed .npz shards and upload to CHIMERA\_CLOUD\_HUB/datasets\_preprocessed/brick1/.

### **Topic 1.3: Model 1A — Acoustic Keystroke Decoder (CNN \+ Multi-Temperature NLP Corrector)**

> 1. **Acoustic Classifier Architecture & Training (Cloud GPU)**  
   * **Step 1.3.1:** Train two competing vision backbones on the Mel-spectrograms to compare in your portfolio:  
     * **Baseline:** Lightweight **ResNet-18** (modified for 1-channel spectrogram input).  
     * **Upgrade:** **CoAtNet-0 / MobileViT** (hybrid convolutional \+ attention architecture proven top-performing in acoustic keystroke literature).  
   * **Step 1.3.2:** Train using Cross-Entropy Loss with Label Smoothing (0.1), AdamW optimizer, Cosine Annealing learning rate schedule, and full-state checkpointing.  
   * **Step 1.3.3:** Output full Softmax probability vectors across all 36+ classes rather than hard single-letter guesses.  
> 2. **Multi-Temperature NLP Error-Correction Layer**  
   * **Step 1.3.4:** Build a sequence post-processor that ingests a rolling buffer of raw acoustic probability distributions and produces **4 parallel candidate outputs** per typed word/command:  
     * **Output 0 (Raw Baseline):** Pure acoustic argmax (zero linguistic correction; essential for passwords and raw hardware benchmarking).  
     * **Output 1 (Strict / Low Temp 0.2):** Beam Search \+ character-level language model / distilled Transformer snapping adjacent-key errors (e.g., g↔h, k↔l) to nearest valid English/command words.  
     * **Output 2 (Balanced / Medium Temp 0.7):** Context-aware sentence correction across the last 5 words.  
     * **Output 3 (Exploratory / High Temp 1.2 \+ Top-P):** Aggressive inference recovery when severe noise drops raw acoustic certainty below 50%.  
   * **Step 1.3.5:** Tag every candidate with its linguistic perplexity/confidence score and pass all 4 to the shared JSON bus (where Brick 4 Laya decides whether the user is typing English, Code, or a Password).

### **Topic 1.4: Model 1B — Biometric Typist Identifier ("Who Is Typing?")**

> 1. **Hybrid Acoustic \+ Cadence Triplet Network**  
   * **Step 1.4.1:** Construct a dual-branch encoder that fuses (a) a 1D-CNN/GRU encoding the 20-keystroke Dwell/Flight timing window and (b) the penultimate acoustic embedding vector of how heavily/sharply the user strikes keys.  
   * **Step 1.4.2:** Project the fused vector into a normalized 128-dimensional L2 hypersphere embedding.  
   * **Step 1.4.3:** Train using **Batch-Hard Triplet Margin Loss**: every training triplet consists of an **Anchor** (Authorized User window), a **Positive** (different session from Authorized User), and a **Hard Negative** (the impostor sample currently closest in embedding space).  
> 2. **Enrollment & Live Verification Thresholding**  
   * **Step 1.4.4:** Compute the Authorized User's **Master Centroid Vector** by averaging 50 clean enrollment windows from Session 1\.  
   * **Step 1.4.5:** During live inference, compute the **Cosine Distance** between the live 20-keystroke window embedding and the Master Centroid.  
   * **Step 1.4.6:** Determine the exact operating threshold on the validation set using the **Equal Error Rate (EER)** point (where False Acceptance Rate \= False Rejection Rate). Store the threshold and centroid in brick1\_profile.json.

### **Topic 1.5: Defensive Cybersecurity Add-On — Acoustic Privacy Shield**

> 1. **Leakage Auditor & Active Jammer**  
   * **Step 1.5.1:** Create a toggleable defensive module that plays subtle, psychoacoustically masked pink noise or randomized synthetic key-click jitter through the laptop speakers when activated.  
   * **Step 1.5.2:** Measure your own Acoustic Keystroke CNN accuracy with the Privacy Shield **OFF** vs. **ON** across volume levels (10%, 25%, 50%) to prove defensively how easily acoustic side-channels can be neutralized.

### **Topic 1.6: Solo Execution, ONNX Export & Git Milestone**

> 1. **Optimization & Standalone Test**  
   * **Step 1.6.1:** Export both the Keystroke CNN and Typist Triplet Encoder to .onnx (FP32 and INT8 dynamic quantization) and verify numerical parity against PyTorch outputs (tolerance $<1{0}^{-4}$).  
   * **Step 1.6.2:** Run Brick 1 in standalone mode: type live on the laptop, watch real-time character recovery \+ Typist Cosine Distance meter, then let a friend type to verify the distance spikes past the EER threshold.  
   * **Step 1.6.3:** Commit metrics, plots, and manifest to feat/brick1-acoustic-keylogger, merge to main, and tag v0.1-brick1-solo.

### **Topic 1.7: Mandatory Graphs, Plots, Tables & Charts for Brick 1**

Every artifact below must be auto-generated into experiments/brick1/ and embedded in the GitHub README:

> 1. **Raw vs. Filtered Waveform & Onset Detection Plot:** Time-domain amplitude trace showing raw hum, high-pass filtered click, and exact red vertical slice markers.  
> 2. **Per-Key Mel-Spectrogram Comparison Grid:** Side-by-side 2D heatmaps of distant keys (e.g., Q vs. P) vs. adjacent keys (G vs. H) proving structural chassis resonance differences.  
> 3. **Training & Validation Curves:** Loss and Top-1 / Top-3 Accuracy vs. Epoch across ResNet-18 and CoAtNet-0 (showing seamless cloud checkpoint resumption).  
> 4. **36×36 Normalized Confusion Matrix Heatmap:** Highlighting bright clusters along physically adjacent QWERTY keys.  
> 5. **Physical Keyboard Error Spatial Heatmap:** A visual QWERTY keyboard layout colored by per-key accuracy (green \= \>95%, red \= \<75%) so judges instantly see spatial acoustics.  
> 6. **NLP Temperature Ablation Bar Chart:** Comparing Character Error Rate (CER) and Word Error Rate (WER) across Raw, Temp 0.2, Temp 0.7, and Temp 1.2 on English Prose, Robot Commands, Code, and Passwords.  
> 7. **Typist Biometrics Embedding Space (t-SNE / UMAP 2D Scatter Plot):** Visually separating the Authorized User cluster from Impostors 1–5.  
> 8. **Biometric ROC Curve & DET (Detection Error Tradeoff) Curve:** Marking exact AUC-ROC and Equal Error Rate (EER %) with FAR vs. FRR intersection plot.  
> 9. **Cosine Distance Distribution Histogram:** Overlapping bell curves of Genuine User distances vs. Impostor distances with a vertical dashed decision threshold line.  
> 10. **Defensive Privacy Shield Impact Chart:** Line graph plotting Keystroke CNN Accuracy (%) vs. Masking Noise Volume (dB) (Shield OFF vs. ON).  
> 11. **Summary Benchmark Table:** Model parameters, ONNX disk size (MB), CPU inference latency (ms), Top-1/Top-3 Accuracy, EER %, and SNR degradation resilience (+20 dB to 0 dB).

## **PHASE 2: BRICK 2 — SPATIOTEMPORAL SILENT LIP-READING & OPTIONAL VISUAL CROSS-SENSORS**

**Brick Objective:** Extract silent spoken commands purely from webcam pixels (zero audio required) so the system continues operating seamlessly when microphones are killed, jammed, or drowned out by exhibition-hall noise—plus optional toggles for visual liveness (rPPG heart-rate pulse) and gaze targeting.

### **Topic 2.1: Pre-Built Datasets & Custom Command Video Collection**

> 1. **External Pre-Training Data Acquisition**  
   * **Step 2.1.1:** Acquire a subset of the **GRID Corpus** (or **LRW**) to pre-train your 3D spatiotemporal feature extractor on diverse speakers and mouth shapes.  
> 2. **Constrained Robot Command Vocabulary Definition (Crucial for \>90% Live Accuracy)**  
   * **Step 2.1.2:** Lock a clean, acoustically and visually distinct 16-command vocabulary (avoiding homophene pairs like pat/bat inside the command set):  
     * Locomotion: WALK, STOP, LEFT, RIGHT, BACK, FAST, SLOW, SPIN.  
     * Fly Behaviors: FORAGE, GROOM, FREEZE, EXPLORE.  
     * System/Mode: LOCK, UNLOCK, MUTE, RESET.  
> 3. **Custom Local Video Collection Protocol**  
   * **Step 2.1.3:** Build a local prompt-driven webcam recorder locked strictly to 30 FPS. Each prompt flashes a command for 2.0 seconds (60 frames) while you mouth it silently (or softly) in normal lighting.  
   * **Step 2.1.4:** Record 40–60 repetitions per command across varied conditions: front-facing, slight 15° head turn, bright room vs. dim room, and speaking silently vs. whispering. Also record a dedicated **Class 0 (SILENCE / IDLE / MOUTH\_CLOSED)** dataset of 200 clips (yawning, blinking, looking around, resting) so the model does not hallucinate commands when you are not speaking.

### **Topic 2.2: MediaPipe Landmark Extraction & Memory-Safe Preprocessing**

> 1. **Dynamic Lip Region-of-Interest (ROI) Tracking**  
   * **Step 2.2.1:** Run **Google MediaPipe Face Mesh** (468 3D facial landmarks) on every frame locally on your laptop.  
   * **Step 2.2.2:** Extract the exact outer-lip contour indices, compute the bounding-box centroid, and apply **affine rotational alignment** using the eye corners so tilting your head does not rotate the mouth crop.  
   * **Step 2.2.3:** Crop a tight square ROI around the lips with a 20% margin, resize to **96×96 pixels**, convert to single-channel **grayscale**, and apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to normalize shadows and lighting changes.  
> 2. **Temporal Normalization & Tensor Packing**  
   * **Step 2.2.4:** Resample or pad every command clip to a fixed length of **30 frames** (1.0 second) or **45 frames** (1.5 seconds), producing a compact 4D tensor per clip: \[1, Time, 96, 96\].  
   * **Step 2.2.5:** Calculate the **Lip-Aperture Motion Velocity** (vertical distance between upper/lower inner lip landmarks frame-to-frame) to act as an ultra-fast zero-ML **Visual Voice Activity Detector (V-VAD)**—only firing the heavy 3D-CNN when mouth movement exceeds the idle threshold.  
   * **Step 2.2.6:** Apply training-only video augmentations: horizontal random flip (50%), slight spatial zoom/shift (±8%), random brightness/contrast jitter, temporal speed jitter (±15% frame resampling), and random frame dropout (simulating webcam lag).  
   * **Step 2.2.7:** Save strictly the preprocessed .npz lip-crop tensors (never raw .mp4 videos\!) to CHIMERA\_CLOUD\_HUB/datasets\_preprocessed/brick2/.

### **Topic 2.3: Spatiotemporal Model Architecture & Homophene Decoding**

> 1. **Model Backbone Options (Train & Compare on Kaggle 2× T4)**  
   * **Step 2.3.1 (Primary Efficient Architecture — 3D-CNN \+ BiGRU / Temporal ConvNet):**  
     * Front-end: 1 lightweight 3D Convolutional stem (kernel size 5×7×7 across Time × Height × Width) to capture immediate frame-to-frame lip deformation.  
     * Spatial backbone: 2D ResNet-18 or MobileNetV3 applied frame-wise to compress each 96×96 lip map into a compact spatial feature vector.  
     * Temporal back-end: 2-layer Bidirectional GRU or Multi-Scale Temporal Convolutional Network (MS-TCN) modeling the full sequence trajectory into class logits.  
   * **Step 2.3.2 (Baseline Comparison):** Pure shallow 3D-CNN (R3D-18) to benchmark speed vs. accuracy trade-offs on CPU.  
> 2. **Training & Calibration Protocol**  
   * **Step 2.3.3:** Train with AdamW, Cosine Annealing, MixUp (alpha 0.2), and full-state checkpointing across sessions.  
   * **Step 2.3.4:** Emit top-3 command probabilities plus the raw 256-dim temporal embedding vector on every trigger so Brick 4 (Laya) can resolve ambiguous homophenes using context and Brick 5 (Fly Brain) can ingest optical motion patterns.

### **Topic 2.4: Optional Visual Cross-Sensor Toggles (Independent Sub-Bricks)**

Build these as lightweight toggleable plugins inside Brick 2 using the exact same MediaPipe webcam stream (zero extra camera overhead):

> 1. **Sub-Brick 2B — Invisible Vitals / Hemodynamic Liveness Gate (rPPG)**  
   * **Step 2.4.1:** Using MediaPipe cheek and forehead ROIs, extract mean RGB pixel intensities over a rolling 8-second window (240 frames).  
   * **Step 2.4.2:** Apply the **POS (Plane-Orthogonal-to-Skin)** or **CHROM** rPPG signal-processing algorithm with a 0.7–3.0 Hz bandpass filter (42–180 BPM) to isolate blood volume pulse from ambient light flicker.  
   * **Step 2.4.3:** Compute peak FFT heart rate (BPM) and Signal-to-Noise Ratio (SNR). Output a liveness\_score (0.0 to 1.0): printed photos and static deepfakes yield flat noise near 0.0, triggering an anti-spoof warning in Brick 4\.  
> 2. **Sub-Brick 2C — Gaze-Zone Intent Estimator**  
   * **Step 2.4.4:** Use MediaPipe Iris landmarks relative to eye-corner anchors to classify screen gaze into 5 coarse, calibration-free zones (CENTER\_ARENA, LEFT\_CONTROLS, RIGHT\_LOGS, LOOKING\_AT\_KEYBOARD, AWAY\_FROM\_SCREEN).  
   * **Step 2.4.5:** Use LOOKING\_AT\_KEYBOARD vs. CENTER\_ARENA as a free context cue for Brick 4 (telling the router whether the user intends to type or issue a visual command).

### **Topic 2.5: Solo Execution, ONNX Export & Git Milestone**

> 1. **Optimization & Standalone Test**  
   * **Step 2.5.1:** Export the 3D-CNN+MS-TCN model to ONNX (INT8/FP16), verify CPU inference finishes in under 60 ms per 1-second clip on the 32 GB laptop.  
   * **Step 2.5.2:** Test Brick 2 solo with the microphone physically muted: mouth all 16 commands live and confirm V-VAD triggering, top-3 bar rendering, and rPPG pulse waveform readout.  
   * **Step 2.5.3:** Commit to feat/brick2-visual-lipreader, merge to main, and tag v0.2-brick2-solo.

### **Topic 2.6: Mandatory Graphs, Plots, Tables & Charts for Brick 2**

> 1. **MediaPipe ROI Alignment & CLAHE Filmstrip:** 8-frame sequence strip showing raw webcam frame → 468-landmark mesh → rotated/cropped 96×96 grayscale lip sequence for two distinct commands (WALK vs. STOP).  
> 2. **Visual Voice Activity Detector (V-VAD) Trace:** Line plot of Lip-Aperture Velocity over time highlighting exact start/end trigger zones vs. idle breathing.  
> 3. **Training & Validation Convergence Curves:** Loss, Top-1 Accuracy, and Top-3 Accuracy comparing Pure 3D-CNN vs. 3D-FrontEnd \+ MS-TCN/BiGRU.  
> 4. **17×17 Command Confusion Matrix Heatmap:** Covering all 16 commands \+ IDLE, explicitly annotating any residual homophene confusions.  
> 5. **Lighting & Head-Pose Robustness Chart:** Grouped bar chart of accuracy under Bright Light, Dim Light, 15° Head Turn, and Partial Occlusion.  
> 6. **rPPG Liveness Verification Plot:** Dual subplot showing (a) filtered green/POS blood-pulse waveform \+ FFT power spectrum peak (BPM) for a Live Human vs. (b) flat noise spectrum for a Smartphone Photo/Video Spoof.  
> 7. **Saliency / Grad-CAM Lip Activation Overlay:** Heatmap overlaid on mouth crops proving the network attends to lip corners, jaw drop, and teeth visibility rather than background pixels.  
> 8. **Summary Performance Table:** Model size (MB), FPS throughput, CPU inference latency (ms), Top-1/Top-3 Accuracy, Idle False-Trigger Rate (FA/hr), and rPPG Spoof Detection Accuracy.

## **PHASE 3: BRICK 3 — DEGRADED-TRANSDUCER AUDIO RESTORER ("SPEAKE(A)R" RECOVERY ENGINE)**

**Brick Objective:** Demonstrate hardware transducer symmetry (turning passive headphones into an emergency microphone via Linux ALSA pin retasking, with 100% safe software revertibility) and train a real-time **1D Convolutional Denoising Autoencoder** that recovers usable speech and keyboard transients from severely degraded, static-buried waveforms.

### **Topic 3.1: Hardware Safety, Linux ALSA Jack-Retasking & Revertibility Protocol**

> 1. **Physical Safety & Compatibility Verification**  
   * **Step 3.1.1:** Use strictly **passive 3.5mm wired headphones or earbuds with NO inline microphone** (3-ring TRS plug). Verify the laptop audio codec is an Intel HDA / Realtek chip capable of pin retasking under Linux.  
   * **Step 3.1.2 (Zero-Damage Principle):** Document clearly in docs/hardware\_safety.md that retasking changes only a software register inside the Linux ALSA driver routing analog micro-voltages to the Analog-to-Digital Converter (ADC); no voltage spike is sent to the headphones, and internal speakers remain untouched.  
> 2. **Step-by-Step Linux ALSA Override Execution**  
   * **Step 3.1.3:** Boot into Linux and install alsa-tools (which includes hdajackretask) and pavucontrol.  
   * **Step 3.1.4:** Launch hdajackretask with root privileges, select the Realtek/Intel HDA codec from the top dropdown, and enable "Show unconnected pins" if needed.  
   * **Step 3.1.5:** Locate the physical 3.5mm Headphone / Line-Out pin (typically 0x14, 0x1b, or 0x21), check **Override**, and set its assignment to **Microphone**.  
   * **Step 3.1.6:** Click **Install boot override** and reboot into Linux. Open pavucontrol → Input Devices → select the newly exposed Retasked Microphone and set capture gain to maximum (plus software boost if available).  
   * **Step 3.1.7 (Hardware Fallback Clause):** If a specific laptop motherboard locks its analog multiplexer in firmware and blocks retasking, immediately activate **Software Hardware-Emulation Fallback**: capture audio through an external cheap piezo/headphone wired to a \$3 USB mic-in adapter, OR apply a measured physical speaker-transducer impulse response \+ \-15 dB noise floor filter to real recordings so the ML denoising pipeline still builds and benchmarks identically.  
> 3. **Mandatory Instant-Revert Procedure (Test Immediately\!)**  
   * **Step 3.1.8:** Before collecting full datasets, test reverting once: open hdajackretask → click **Remove boot override** → reboot → verify normal headphone playback works cleanly. Document the manual terminal fallback (deleting /lib/firmware/hda-jack-retask.fw and /etc/modprobe.d/hda-jack-retask.conf) in docs/hardware\_safety.md.

### **Topic 3.2: Paired Pre-Training & Custom Real-Hardware Dataset Collection**

> 1. **External Pre-Training Data Acquisition**  
   * **Step 3.2.1:** Download **VoiceBank-DEMAND** (clean CSTR VCTK speech paired with 10 DEMAND environmental noise scenes at multiple SNRs) and optionally a compact subset of **Microsoft DNS Challenge** noise/RIR profiles.  
   * **Step 3.2.2:** Synthesize a "Heavy-Diaphragm Transfer Profile" by applying a steep low-pass roll-off (attenuating above 3.5–4 kHz, matching physical speaker cone inertia) plus 50/60 Hz electrical hum and white thermal floor noise to VoiceBank clean clips for Stage-1 pre-training.  
> 2. **Custom Paired Ground-Truth Hardware Recording (Stage-2 Fine-Tuning)**  
   * **Step 3.2.3:** Place the retasked passive headphones resting flat on your desk 15–20 cm from your laptop keyboard (or near a speaker playing clean reference audio).  
   * **Step 3.2.4:** Simultaneously record two synchronized 16 kHz audio channels:  
     * **Channel A (Target / Clean Ground Truth):** High-quality internal mic (or clean reference playback waveform) capturing crisp keystrokes and spoken robot commands.  
     * **Channel B (Input / Degraded Signal):** Faint, muffled, static-heavy waveform from the retasked passive headphones.  
   * **Step 3.2.5:** Run cross-correlation lag alignment between Channel A and Channel B so sample indices match within $<1$ ms—phase misalignment breaks time-domain MSE loss\!  
   * **Step 3.2.6:** Slice paired recordings into overlapping 1.0-second frames (16,000 samples at 16 kHz), normalize input energy safely without clipping noise spikes, pack into .npz shards, and upload to CHIMERA\_CLOUD\_HUB/datasets\_preprocessed/brick3/.

### **Topic 3.3: 1D Convolutional Autoencoder Architecture & Multi-Resolution Loss**

> 1. **Causal / Low-Latency 1D U-Net Autoencoder Design**  
   * **Step 3.3.1:** Design a lightweight, strictly streaming-friendly **1D Convolutional U-Net Autoencoder** (inspired by time-domain edge audio enhancers like SEGAN / lightweight Conv-TasNet variants):  
     * **Encoder:** 5 strided 1D convolutional downsampling blocks compressing raw waveform frames into a noise-free latent bottleneck.  
     * **Bottleneck:** Compact dilated 1D Temporal Convolution (TCN) or lightweight GRU layer capturing longer periodic hum patterns.  
     * **Decoder:** 5 transposed 1D upsampling blocks with **skip connections** from matching encoder layers to preserve sharp transient timing (critical so denoised keyboard clicks still align for Brick 1\!).  
> 2. **Composite Perceptual & Spectral Loss Function**  
   * **Step 3.3.2:** Do NOT train with pure L2 (MSE) waveform loss alone—pure MSE smears out high-frequency clicks and sounds muddy. Train with a weighted composite loss:  
     * **Time-Domain L1 / SI-SDR Loss (Weight 0.4):** Maximizes Scale-Invariant Signal-to-Distortion Ratio.  
     * **Multi-Resolution STFT Loss (Weight 0.6):** Combines Spectral Convergence \+ Log-STFT Magnitude Loss across 3 window lengths (256, 512, 1024 samples) to force the decoder to accurately reconstruct sharp high-frequency key clicks and consonant fricatives (s, t, k).  
> 3. **Two-Stage Cloud Training**  
   * **Step 3.3.3:** Stage 1: Pre-train on degraded VoiceBank-DEMAND for 40 epochs on Kaggle/Colab.  
   * **Step 3.3.4:** Stage 2: Fine-tune on your real synchronized passive-headphone vs. clean-mic dataset (containing both spoken commands and laptop keystrokes) for 30 epochs with lower learning rate and full-state checkpointing.

### **Topic 3.4: Downstream Chaining & Quality Self-Reporting**

> 1. **Plug-In Restoration Pipeline**  
   * **Step 3.4.1:** Feed the reconstructed 16 kHz output stream directly into **Brick 1A (Keystroke CNN)** (forming the Tier-2 **"Muted-Mic Ghost Logger"**) and into a lightweight speech/command recognizer to prove functional recovery, not just prettier waveforms.  
   * **Step 3.4.2:** Compute an online **Estimated Restoration Quality Score** (ratio of post-denoised transient energy to noise-floor variance) and publish it to the shared JSON telemetry bus so Brick 4 (Laya) knows whether restored audio is trustworthy or too far gone.

### **Topic 3.5: Solo Execution, ONNX Export & Git Milestone**

> 1. **Optimization & Standalone Test**  
   * **Step 3.5.1:** Export the 1D U-Net Autoencoder to ONNX and benchmark real-time factor (RTF) on CPU (must achieve $RTF<0.25$, meaning a 1-second audio chunk cleans in under 250 ms).  
   * **Step 3.5.2:** Test Brick 3 solo: record 10 seconds through the retasked headphones (or degraded test file), play back **Before (Raw Static)** vs. **After (Denoised)** side-by-side, and verify audible intelligibility restoration.  
   * **Step 3.5.3:** Commit to feat/brick3-transducer-denoiser, merge to main, and tag v0.3-brick3-solo.

### **Topic 3.6: Mandatory Graphs, Plots, Tables & Charts for Brick 3**

> 1. **Triple-Panel Waveform Comparison:** Stacked plots of (Top) Raw Retasked Headphone Input, (Middle) Autoencoder Reconstructed Output, and (Bottom) Clean Ground-Truth Reference.  
> 2. **Triple-Panel Spectrogram Reconstruction Heatmap:** Visually proving restoration of missing high-frequency energy above 3 kHz (where speaker diaphragms roll off).  
> 3. **Frequency Response Transfer Curve (PSD Plot):** Power Spectral Density (dB vs. Hz) comparing Raw Passive Headphone roll-off vs. Autoencoder-Restored curve vs. Clean Mic curve.  
> 4. **Training & Validation Multi-Loss Curves:** Plotting Time-Domain SI-SDR Loss, Multi-Res Spectral Convergence Loss, and Total Loss across Stage 1 (Pre-train) and Stage 2 (Hardware Fine-tune).  
> 5. **SNR Improvement Sweep Chart:** Input SNR (-10 dB, \-5 dB, 0 dB, \+5 dB, \+10 dB) on the X-axis vs. Output **SI-SDR (dB)**, **PESQ**, and **STOI** (intelligibility) on the Y-axis, comparing Unprocessed vs. Traditional Wiener Filter vs. Your 1D Autoencoder.  
> 6. **Downstream Keystroke Recovery Bar Chart:** Showing Brick 1 Keystroke CNN Accuracy on (a) Clean Mic, (b) Raw Retasked Headphones (near random), and (c) Autoencoder-Restored Headphones (significant recovery).  
> 7. **Summary Audio Enhancement Table:** Model parameters, ONNX size (MB), CPU Real-Time Factor (RTF), latency (ms), average $\Delta$SI-SDR (dB), PESQ gain, STOI gain, and downstream keystroke recovery accuracy.

**\[END OF PART 1 — PHASES 0 TO 3 COMPLETE\]**  
*Reply **continue** to receive **Part 2**, covering:*

* **PHASE 4:** Brick 4 — Calibrated System 1 Executive Router (Laya / Jev, Schemas, Fine-Tuning, Temperature Calibration & All Plots)  
* **PHASE 5:** Brick 5 — *Drosophila* Connectome Spiking Neural Network (Fly Brain, Dopamine Plasticity, Real vs. Shuffled Graph Ablation & All Plots)  
* **PHASE 6:** Brick 6 — Embodied 3D Digital Twin (NeuroMechFly / FlyGym 2.x \+ Optional Unity Bridge & All Plots)  
* **PHASE 7:** Full Permutations & Combinations (PnC) Matrix \+ Hardware Kill-Switch Cross-Sensor Recovery Protocol  
* **PHASE 8:** Customizable Mission Control Interface \+ Single-Folder Portable Packaging (CHIMERA.exe / Linux Bundle via PyInstaller & Nuitka)  
* **PHASE 9:** GitHub Presentation Playbook, Complete Master Evaluation Matrix & Live Interview Demo Script