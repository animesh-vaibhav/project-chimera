Running a full end-to-end dry run of **Project CHIMERA**—from environment setup to cloud training to live demo execution on an HP EliteBook 6 G1a (32 GB RAM)—exposes **10 concrete engineering failure points** that do not appear on paper but will crash a live demo if unhandled.

## **1\. End-to-End Mental Dry Run: 10 Real Problems Caught & Fixed**

| \# | Stage Where It Breaks | Exact Problem That Occurs in Dry Run | Concrete Engineering Fix |
| :---- | :---- | :---- | :---- |
| **1** | **Local pip install** | **onnxruntime vs. onnxruntime-directml Collision:** Installing laya or another package pulls plain onnxruntime as a dependency, which conflicts directly with onnxruntime-directml and breaks AMD Radeon GPU acceleration on Windows. | Install all base libraries first, uninstall plain onnxruntime, and install onnxruntime-directml last (it already includes CPUExecutionProvider as an automatic fallback). |
| **2** | **Live Demo Startup** | **MuJoCo / OpenGL Thread Crash:** Running FlyGym 2.x rendering inside a FastAPI background thread triggers fatal GLFWError or blank frames because OpenGL contexts demand main-thread ownership or explicit headless EGL/OSMesa setup. | Split runtime into **2 decoupled local processes**: **Process A** runs Sensors \+ ONNX \+ Laya \+ FastAPI; **Process B** runs FlyGym 2.x on its own main thread, receiving 60 Hz commands over localhost UDP/WebSockets. |
| **3** | **Webcam Tracking (Brick 2\)** | **MediaPipe Monotonic Timestamp Crash & Lag Queue:** FaceLandmarker in VIDEO mode requires strictly increasing timestamps and never drops frames. Any CPU hiccup builds multi-second lag, and timestamp jitter crashes the pipeline. | Use VIDEO mode strictly for offline dataset extraction, and switch to **LIVE\_STREAM mode** for live demos so busy frames drop automatically and latency stays flat. |
| **4** | **Dataset Recording (Brick 1\)** | **Audio vs. Keystroke Clock Drift:** pynput timestamps use OS system time while sounddevice buffers advance on the audio chip's hardware clock. Over a 10-minute session, drift hits 50–150 ms, slicing half your key clicks off-center. | Record continuous audio plus keystroke events anchored to time.perf\_counter\_ns(), then run a post-recording **local energy-peak snapper** that centers each 250 ms slice directly on the acoustic onset peak. |
| **5** | **Full-Stack CPU Run** | **Thread Oversubscription Stutter:** PyTorch, ONNX Runtime, OpenCV, and MuJoCo each spawn maximum CPU threads by default—creating 40+ competing threads that cause erratic latency spikes even on 32 GB RAM. | Hard-cap thread budgets per process at startup (OMP\_NUM\_THREADS=2, torch.set\_num\_threads(2), intra\_op\_num\_threads=2 in ONNX SessionOptions). |
| **6** | **rPPG Liveness (Brick 2\)** | **Auto-Exposure Destroys Heart-Rate Pulse:** Laptop webcams dynamically adjust exposure and white balance every 1–2 seconds, producing brightness waves 20× larger than the subtle skin blood-flow signal. | Disable CAP\_PROP\_AUTO\_EXPOSURE and CAP\_PROP\_AUTO\_WB in OpenCV when supported; if the webcam driver locks manual controls, pair rPPG with **blink-rate \+ micro-head-motion liveness** from FaceLandmarker Blendshapes. |
| **7** | **Cloud Training (Colab/Kaggle)** | **Google Drive I/O Throttling:** Uploading 3,000 loose .wav or .png files makes Colab spend 90% of GPU time waiting on Drive file reads and trips API quotas. | Pack every preprocessed dataset locally into 100–250 MB binary **.npz shards** before uploading, and copy shards to local Colab/Kaggle /tmp/ SSD storage at the start of every notebook run. |
| **8** | **Live Routing (Brick 4\)** | **Cold-Start Stall & Malformed Packet Crash:** The first ONNX inference pass takes 1–2 seconds (JIT/graph initialization), and a single NaN from an unplugged mic crashes JSON serialization. | Execute **3 dummy warmup passes** on all ONNX models before opening the UI, and validate every telemetry packet through a strict **Pydantic schema** with safe defaults. |
| **9** | **Multi-Brick Fault Tolerance** | **Single Sensor Glitch Kills Whole App:** If Windows temporarily locks the webcam or a USB cable slips, an unhandled exception kills the entire Python process in front of interviewers. | Wrap every brick worker in a **Fault-Isolated Watchdog**. If Brick 2 throws an exception, the watchdog marks it HARDWARE\_MISSING on the bus—causing Laya to automatically fail over to Brick 1\. A real bug becomes a live recovery demo. |
| **10** | **Unfamiliar Interview Room** | **The "Demo Curse" (Loud AC / Dim Backlight):** A room louder or darker than your desk can shift SNR and exposure distributions right before your slot. | Build a **10-Second Startup Room Calibration** (auto-measures ambient noise floor \+ lighting mean) AND keep a **Live / Recorded Replay Toggle** backed by a genuine saved laptop session. |

## **2\. Upgrades & Betterments: Making It Easier, More Intuitive & Stronger**

### **Structural Upgrade: "Mock-First" Vertical Slicing**

Do not wait until all 6 models are trained to connect the pipeline. On **Day 1**, build core/bus.py, the 7-panel dashboard, and the FlyGym process using **10-line mock sensor generators** (fake cosine distance sliders, fake lip commands, fake SNR). Once the full skeleton, kill-switches, and Bio-Freeze work smoothly end-to-end with mock data, swap in real trained ONNX bricks one by one. You will never debug 6 broken layers at once.

### **One-Pass Visual Extraction (Why FaceLandmarker Makes Brick 2 Easier)**

Instead of running three separate computer vision models for lip-reading, gaze tracking, and liveness, a single FaceLandmarker pass outputs **478 3D facial landmarks** and **52 real-time facial blendshape scores** simultaneously:  
From that single mesh above, Brick 2 pulls three independent ML features at under 15 ms per frame:

* **Mouth region \+ 52 Blendshapes (jawOpen, mouthPucker, mouthFunnel):** Drives the lightweight 1D-TCN silent command classifier (far less prone to overfitting than a pixel-only 3D-CNN).  
* **Iris rings \+ eye corners:** Computes coarse gaze zones (LOOKING\_AT\_KEYBOARD vs. CENTER\_ARENA) to stop Brick 2 from false-triggering while you look down to type.  
* **Forehead \+ cheek triangles:** Supplies clean skin-pixel averages for the POS/CHROM rPPG pulse signal without any extra face detector.

### **Intuitive UI & Demo Upgrades**

* **3-Second Architecture Strip:** Pin a horizontal status ribbon across the top of Mission Control showing all 6 bricks as glowing blocks (GREEN \= Active, AMBER \= Fallback, RED \= Killed/Bio-Freeze) with animated arrows showing which sensor currently owns control.  
* **4-Button "Interview Storyboard" Bar:** Add numbered quick-action buttons (\[1\] Normal Drive, \[2\] Impostor Check, \[3\] Kill Mic → Lip Recovery, \[4\] Max Noise → Abstain) so you never hunt through settings during a 5-minute pitch.  
* **FP16 DirectML Benchmarking:** Export ONNX models in both FP32 and FP16—FP16 models typically run 30–50% faster on AMD Radeon DirectML with negligible accuracy loss, giving you a crisp systems-optimization boxplot for interviews.

## **3\. What Else Can You Do With This Framework? (High-Value ML Extensions)**

Because every brick publishes clean JSON tensors over a shared bus, five research-grade ML extensions bolt on without rewriting core models:

> 1. **Closed-Loop Bidirectional Feedback ("Fly Warns Human"):** Right now commands flow Human → Fly. Reverse the loop: when NeuroMechFly's compound eyes detect an obstacle closer than 2 body lengths, send an ascending warning back to Laya so the router overrides a user's FAST command into SLOW or TURN and flashes an obstacle alert on screen.  
> 2. **Cross-Modal Self-Supervision (Audio Auto-Labels Video):** Speak your 8 commands out loud while recording—use high-confidence audio recognition to automatically label silent lip-blendshape clips, eliminating hours of manual video trimming and creating a textbook **Cross-Modal Knowledge Distillation** experiment.  
> 3. **Active Learning Hard-Example Harvester:** Whenever Laya triggers ABSTAIN (calibrated confidence below 0.72), automatically save that ambiguous spectrogram or lip clip into data/active\_queue/. Label just 25 harvested edge cases, re-run Laya's 34-second CPU continuous update, and plot the exact accuracy gain.  
> 4. **Operator Fatigue & Distraction Gate:** Fuse Brick 1 typing-speed variance \+ Brick 2 blink-rate blendshapes (eyeBlinkLeft/Right) \+ gaze-away duration into an operator\_attention\_score. When attention drops, smoothly cap NeuroMechFly's walking speed instead of executing erratic turns.  
> 5. **Live Explainable AI (XAI) Inspector:** Add a toggle that overlays live **Top-5 Active Blendshape Bars** (for Brick 2\) and **Spectrogram Activation Slices** (for Brick 1\) so interviewers literally watch *what* physical feature caused each prediction.

## **4\. What to Do RIGHT NOW (48-Hour Planning Sprint)**

Complete these 7 concrete planning tasks *before* writing application code:

> 1. **Lock the 8-Command Vocabulary:** Test WALK, STOP, LEFT, RIGHT, BACK, FORAGE, GROOM, FREEZE in a mirror—confirm every word starts with a visually distinct mouth shape (no pat/bat homophenes).  
> 2. **Freeze Your Data Contract (1 Page):** Write down exact sampling specs and never drift mid-project:  
   * Brick 1 Audio: 44,100 Hz, mono, float32, 250 ms peak-centered slices.  
   * Brick 2 Video: 30 FPS, 640×480 capture → 52 float32 blendshapes \+ 96×96 grayscale lip crops over 30 frames (1.0 s).  
   * Brick 3 Audio: 16,000 Hz, mono, 1.0 s aligned frames.  
   * Brick 4 Router Tick: 5 Hz (every 200 ms), max 10 options per Choice head.  
> 3. **Book Your 20-Minute Multi-User Typing Session:** Schedule 4 classmates/friends this week to type the exact same 20 sentences interleaved with you on your laptop (same desk, same sitting) so Brick 1B's biometric dataset is completely leak-free.  
> 4. **Lock Your Anti-Leakage & Statistical Rules Early:** Commit on paper to session-level splits (never shuffle overlapping sliding windows), a mandatory **Silence-Only Control Test** on Brick 1B, 5-seed ablation averages, and Wilcoxon signed-rank p-values.  
> 5. **Confirm Your OS Execution Path:** Run primary development and live demo on **Windows 11 (Python 3.12 \+ DirectML)**; use Linux dual-boot strictly as an optional lab experiment if testing ALSA pin retasking for Brick 3\.  
> 6. **Set Your 4 Demoable Milestone Dates:**  
   * *Milestone 1 (MVP Interview-Ready):* Mock skeleton \+ Brick 1 (Key/Typist ID) \+ Brick 4 (Laya).  
   * *Milestone 2 (Cross-Sensor Recovery):* \+ Brick 2 (FaceLandmarker Lips \+ rPPG) \+ Kill-Switches.  
   * *Milestone 3 (Embodied Bio-Robotics):* \+ Brick 5 (Sub-Connectome SNN) \+ Brick 6 (FlyGym 2.x).  
   * *Milestone 4 (Full Polish):* \+ Brick 3 (1D U-Net Restorer) \+ Full 300-DPI Plot Gallery.  
> 7. **Run One 5-Minute Cloud Checkpoint Dry Run:** Spin up a dummy Kaggle Dual-T4 notebook, save a fake .pth checkpoint (model \+ optimizer \+ epoch) to your shared Google Drive hub, load it from a second account, and verify resumption works before real training begins.

## **5\. Module 0: Complete Preparatory Module (Apps, Programs, Data, Hardware & Knowledge)**

### **A. System Software & Developer Tools to Install**

| Category | Exact Program / Tool | Required Version / Purpose |
| :---- | :---- | :---- |
| **Core Runtime** | **Python 3.12 (64-bit)** | Strictly 3.12.x (mandatory for flygym 2.x \+ full onnxruntime-directml and mediapipe wheel support). |
| **IDE & Notebooks** | **VS Code** \+ Python & Jupyter extensions | Local coding, debugging, inspecting .ipynb notebooks before Kaggle upload. |
| **Version Control** | **Git** \+ **Git LFS** | Repo branching, release tags, and tracking large .onnx / .npz artifacts cleanly. |
| **Audio Diagnostics** | **Audacity** | Visual waveform check to verify OS/Poly Studio noise suppression is truly OFF before recording. |
| **GPU Drivers (Win 11\)** | **Latest AMD Adrenalin / HP Graphics Drivers** | Enables DirectX 12 acceleration for onnxruntime-directml on integrated Radeon graphics. |
| **C++ Runtime (Win 11\)** | **Microsoft Visual C++ Redistributable (x64)** | Prevents missing DLL errors when loading ONNX Runtime, OpenCV, and MuJoCo wheels. |
| **Linux Lab Tools (Optional)** | **alsa-tools (hdajackretask), pavucontrol, mesa-libEGL** | Only needed if testing optional Linux ALSA jack-retasking or headless Linux MuJoCo EGL. |
| **Video/GIF Capture** | **OBS Studio** (or ScreenToGif) | Capturing your 15-second split-screen README hero GIF and backup interview demo video. |

### **B. Cloud Accounts & Pre-Built Datasets to Download / Bookmark**

| Resource | Platform / Source | What You Use It For |
| :---- | :---- | :---- |
| **Cloud Compute** | **Kaggle (1–2 accounts)** \+ **Google Colab (2–3 accounts)** | Kaggle gives 30 hrs/week free Dual-T4 GPUs (primary trainer); Colab serves as overflow via shared Drive hub. |
| **Storage Hub** | **Google Drive (CHIMERA\_CLOUD\_HUB/)** \+ **GitHub** \+ **Hugging Face Hub** | Drive shares checkpoints across cloud accounts; GitHub hosts code/plots; Hugging Face optionally mirrors large .onnx weights. |
| **MediaPipe Model** | **face\_landmarker.task** (Official Google AI Edge model bundle) | Required local file for MediaPipe Tasks FaceLandmarker (478 landmarks \+ 52 blendshapes). |
| **Brick 1 Datasets** | **Keystroke Acoustic Dataset (KAD)** (Zenodo) \+ **CMU Keystroke Dynamics** | Pre-training 36-class keystroke CNN \+ benchmarking typist timing dynamics. |
| **Brick 2 Datasets** | **GRID Corpus** (or LRW subset) \+ **UBFC-rPPG** (optional validation) | Transfer learning visual lip motion \+ verifying rPPG pulse extraction accuracy. |
| **Brick 3 Datasets** | **VoiceBank-DEMAND** \+ **Microsoft DNS Noise Subset** | Stage-1 pre-training of the 1D U-Net audio denoiser across real SNR levels. |
| **Brick 4 Weights** | **convaiinnovations/laya** (Apache 2.0 via pip install laya) | Local System 1 calibrated decision router \+ Kaggle fine-tuning base. |
| **Brick 5 & 6 Assets** | **FlyWire v783 / MaleCNS** (Neuromorphicism/fly-brain-snntorch) \+ **FlyGym 2.x** | Real biological connectome adjacency tables \+ MuJoCo biomechanical fly body (auto-fetched on first run). |

### **C. Physical Setup & Conceptual Prep**

* **Physical Hardware:** Consistent flat wooden desk, stable front room light (no bright window behind your head), 1 pair of cheap passive wired 3.5mm earbuds/headphones (no inline mic), optional \$3 USB audio dongle (guaranteed fallback if laptop TRRS combo jack locks ALSA), and 4 friends for a 20-minute interleaved typing session.  
* **Math & ML Concepts to Review (30 min each before building):** (1) STFT vs. Mel vs. Linear spectrograms & SI-SDR, (2) Triplet Margin Loss & Biometric EER/ROC/DET curves, (3) 1D-TCN vs. 3D-CNN & Blendshapes, (4) Expected Calibration Error (ECE) & Temperature Scaling on max(p), (5) LIF Spiking Neurons & 3-Factor Dopamine Eligibility Traces, (6) Central Pattern Generators (CPG) & Tripod Gait.

### **Interactive Module 0 Preparatory Checklist**

Use this interactive tracker to check off every prerequisite before initializing Phase 0 code: