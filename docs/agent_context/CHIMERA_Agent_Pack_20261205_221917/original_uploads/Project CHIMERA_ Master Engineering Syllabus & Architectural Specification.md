### Project CHIMERA: Master Engineering Syllabus & Architectural Specification

#### A Bio-Silicon Multimodal Sensor-Fusion Framework, Neuromorphic Connectome Spiking Network, and Embodied Digital Twin

Project CHIMERA establishes an air-gapped, local-first multimodal sensor-fusion and bio-inspired cyber-physical robotics framework engineered to run entirely on contemporary laptop hardware. By interfacing acoustic signal processing, spatiotemporal computer vision, metric learning, 1D neural waveform restoration, non-autoregressive decision routing, and biological connectomics, the architecture evaluates how autonomous systems maintain perceptual coherence and locomotion stability when primary sensory channels undergo sudden degradation or intentional disruption.  
The system treats each sensory and analytical modality as an independent, decoupled module connected via an asynchronous telemetry bus. When physical inputs such as internal microphones, optical webcams, or keyboard peripherals fail, a calibrated decision router orchestrates dynamic sensory failover. In extreme failure regimes or upon detecting unauthorized operators, the framework triggers an instantaneous neuromuscular arrest, locking the biomechanical simulation into a stable crouch posture.

#### 1\. System Philosophy, Architectural Foundations, and Forensic Audit

##### 1.1 Modular Design and Permutation-and-Combination Philosophy

The core operational paradigm rests on a strict Lego-brick modular architecture. Every machine learning subsystem operates as an autonomous unit featuring dedicated data acquisition protocols, distinct feature extraction pipelines, standalone inference entrypoints, and localized evaluation suites.  
Each module communicates across an asynchronous telemetry bus adhering to a standardized schema. This design guarantees three architectural properties:

* **Isolated Verification:**  Any single brick can be trained, verified, benchmarked, and executed in complete isolation from the rest of the stack.  
* **Arbitrary Subsystem Permutation:**  Any subset of modules can be snapped together dynamically at runtime via configuration flags without requiring internal structural rewrites.  
* **Anti-Fragile Cross-Sensor Recovery:**  If a hardware fault or active interference disables one sensory stream, surviving modalities assume perceptual authority through a calibrated routing policy.

##### 1.2 Forensic Audit and Structural Resolutions

Prior iterations and preliminary designs of local multimodal pipelines frequently encounter critical software and hardware bottlenecks when deployed on commodity host machines. Forensic analysis of these systems reveals eight core failure modes, resolved within this specification through definitive architectural constraints:  
Defect Category,Preliminary Design Vulnerability,Forensic Reality,Mandatory Architectural Resolution  
Python Runtime,Mandated Python 3.10 or 3.11 environments.,"Biomechanical simulation via FlyGym 2.x strictly requires Python 3.12 (greater than or equal to 3.12, strictly under 3.13). Early versions break simulation dependencies on launch.","Pin host and virtual environments strictly to Python 3.12.x, ensuring cross-compatibility across FlyGym 2.x, MediaPipe Tasks, Laya, and snnTorch."  
Computer Vision API,Relied on legacy MediaPipe Face Mesh solutions.,Legacy Face Mesh is deprecated and lacks support for modern multi-task execution graphs.,"Migrate directly to MediaPipe Tasks API (FaceLandmarker .task model bundle), which natively extracts 478 3D metric landmarks and 52 real-time ARKit facial blendshapes in a single forward pass."  
Acoustic Transducer,Assumed software pin-retasking via Linux ALSA utilities functions universally on commercial laptops.,Modern commercial laptops utilizing integrated audio DSPs (such as HP Audio Control with Poly Studio hardware) frequently feature TRRS combo jacks with codec firmware locks that prevent software rerouting of output pins to input pins.,"Treat ALSA retasking as an optional exploratory probe. Architect the audio restoration pipeline around a hardware-verified 3.5mm passive transducer connected via an uncompressed USB adapter, backed by a simulated physical heavy-diaphragm roll-off model."  
Visual Command Overfitting,Proposed training a 3D-CNN across 16 spoken commands using approximately 800 single-speaker video clips.,"High-capacity spatiotemporal 3D-CNNs trained on limited single-speaker datasets memorize ambient background lighting, clothing textures, and duration artifacts rather than phoneme-viseme lip geometry.","Restrict the command space to 8 maximally distinct visemes. Deploy a 52-dimensional facial blendshape 1D-TCN as the primary inference engine, using the 96x96 pixel 3D-CNN strictly as a comparative baseline."  
Decision Router Calibration,Assigned 17 options to categorical routing heads and applied arbitrary confidence scores.,Choice heads containing 11 or more categorical options induce divergent temperature-clamping dynamics across ONNX runtimes. Uncalibrated softmax probabilities exhibit extreme overconfidence under sensor degradation.,"Bound all Choice heads to 10 or fewer categorical targets. Pin inference to fast local ONNX runtimes, and calibrate decision heads exclusively using post-hoc temperature scaling optimized against empirical answer confidence ( \$max(p)\$ )."  
Neuromorphic Emulation Scale,"Attempted real-time, closed-loop execution of the complete 166,000-neuron Drosophila brain graph on CPU.","Full-brain Leaky Integrate-and-Fire simulation of 166k neurons requires multiple seconds of wall-clock time per physical millisecond on general-purpose CPUs, inducing complete latency collapse in physics loops.","Decouple the biological network into two operational tracks: a 2,000 to 5,000 neuron Live Sub-Connectome executing sub-15 ms updates for live control, and an offline 127k to 166k neuron full connectome benchmark for topological ablation studies."  
Biometric Data Leakage,Enrolled authorized and impostor typists across separated recording dates and uncalibrated environments.,"Deep metric audio networks exploit subtle environmental distribution shifts, such as air conditioning hum, fan pitch, and room reverberation, achieving artificial verification accuracy on ambient room sound.","Record authorized and impostor typing samples within the exact same physical setting using an interleaved schedule, enforce acoustic DC stripping, and mandate a Silence-Only Control Test where ambient room audio must yield approximately 50 percent random chance."  
Deployment Bloat,Included game engine bridges (Unity C\#) and monolithic binary compilation (PyInstaller single-file).,"Bundling complex C++ and Python extensions (MuJoCo, MediaPipe, ONNX, Laya) into single-file binary executables produces long decompression cold starts and rendering context collisions.","Eliminate external game engine wrappers. Run native MuJoCo simulation within Python, decouple visualization into a lightweight local web dashboard, and deploy via modular launch scripts within a pinned virtual environment."

##### 1.3 End-to-End Execution Safety: Analysis of Ten Engineering Failure Modes

A complete operational dry run on modern portable laptop hardware exposes ten subtle failure points across the software-hardware boundary. Each mode must be mitigated at initialization:

1. **DirectML Acceleration Package Conflicts:**  Installing packages that list standard onnxruntime as an unpinned dependency will overwrite or conflict with onnxruntime-directml, disabling hardware acceleration on integrated GPUs. The environment must install foundational packages first, purge standard onnxruntime, and install onnxruntime-directml as the final step.  
2. **OpenGL Context Collisions:**  Initializing MuJoCo rendering within background threads of asynchronous servers such as FastAPI triggers fatal GLFW context errors or black viewports. Rendering contexts demand main-thread ownership. The system must decouple into two separate OS processes communicating over local loopback interfaces.  
3. **MediaPipe Frame Dropping under Video Modes:**  Running FaceLandmarker under standard video processing modes requires monotonically increasing timestamps and buffers stalled frames. Processing delays compound into multi-second latency spirals. Real-time vision must strictly configure LIVE\_STREAM mode, which drops lagging frames automatically.  
4. **Audio-Keystroke Hardware Clock Jitter:**  OS-level keyboard hooks (pynput) rely on system monotonic clocks, whereas audio ingestion buffers depend on hardware audio crystal oscillators. Over extended sessions, clock drift reaches 50 to 150 ms, misaligning acoustic transient slices. The pipeline must record continuous raw streams and apply a localized energy-peak snapping algorithm to center slices on acoustic transients.  
5. **Thread Pool Oversubscription:**  PyTorch, ONNX Runtime, OpenCV, and MuJoCo independently spawn worker threads matching the total logical core count, resulting in dozens of competing threads that induce severe CPU cache thrashing. The runtime must explicitly clamp thread limits across all engines at startup.  
6. **Webcam Auto-Exposure Corruption of Pulse Signals:**  Automatic exposure and white balance routines induce broad illumination swings that completely obscure micro-vascular optical absorption signals. Host software must lock camera exposure properties where supported, and fuse rPPG with kinematic blink-rate and head-pose verification to prevent spoofing.  
7. **Cloud Storage I/O Throttling:**  Uploading tens of thousands of loose audio clips or image frames to cloud storage drives GPU utilization below 5 percent due to filesystem metadata overhead. All preprocessing pipelines must pack training data into contiguous 100 to 250 MB binary .npz or .pt shards locally prior to cloud transfer.  
8. **Cold-Start Inference Latency Spikes:**  Initial forward passes through deep learning runtimes incur graph compilation and memory allocation overhead lasting up to 2 seconds. Ingestion pipelines must execute three simulated warmup passes through all ONNX graphs prior to opening the operational bus.  
9. **Cascading Faults from Sensor Disconnection:**  If an external sensor disconnects, unhandled exceptions in the processing thread will terminate the parent process. All hardware interfaces must be encapsulated in fault-isolated watchdog wrappers that mark channels as degraded or missing without crashing the central bus.  
10. **Environmental Distribution Shift:**  Operating in an unfamiliar acoustic or optical environment degrades uncalibrated models. The runtime must feature an automated 10-second background profiling sequence upon launch and maintain an authenticated local replay mode for continuous operation under severe environmental noise.

#### 2\. Module 0: Prerequisites, Hardware Unfiltering, and Training Operations

##### 2.1 Host Hardware and Operating Environment Specifications

The architecture is designed to execute locally on an HP EliteBook 6 G1a or comparable host machine featuring an AMD Ryzen AI processor, integrated AMD Radeon Graphics, 32 GB of high-speed DDR5 system memory, a 5 MP webcam, and an integrated neural processing unit.  
Primary development and standard operational demonstrations execute under Windows 11 utilizing DirectML for graphics hardware acceleration. An optional Linux environment (Ubuntu 24.04 LTS) is retained for low-level ALSA transducer experiments.

##### 2.2 Hardware Unfiltering Protocol

Commercial laptops incorporate aggressive digital signal processing (DSP) algorithms within the audio pipeline, including acoustic echo cancellation, stationary noise suppression, directional beamforming, and transient suppression. While optimal for teleconferencing, these filters eliminate the high-frequency mechanical clicks and chassis resonances required for acoustic classification.  
The following hardware unfiltering protocol must be verified prior to data acquisition:

1. **Windows OS Adjustments:**  Access the native Sound Control Panel, open the properties dialog for the internal microphone array, navigate to the Advanced tab, and uncheck "Enable audio enhancements".  
2. **OEM DSP Termination:**  Access the vendor hardware utility (HP Audio Control / Poly Studio or Realtek Audio Console) and disable AI Noise Reduction, Background Noise Suppression, Conference Beamforming, and Acoustic Echo Cancellation.  
3. **Linux PCM Capture:**  Verify direct ALSA hardware capture through pavucontrol or raw arecord commands, ensuring capture occurs at 44.1 kHz, 16-bit mono or stereo, bypassing software noise-gate plugins.  
4. **Acoustic Impulse Verification:**  Record 10 seconds of ambient silence punctuated by five discrete keystrokes and five light chassis taps. Inspect the resulting waveform in Audacity or a diagnostic script. The recording must exhibit a flat background noise floor with sharp, vertical transient spikes corresponding to each mechanical impact. Flat or slowly ramping envelopes indicate active filtering and must be corrected.

##### 2.3 Software Stack and Dependency Blueprint

The operational runtime requires a lean, version-pinned software environment. To eliminate package conflicts, dependencies are divided into two distinct configurations:  
\# requirements\_local\_py312.txt (Local Runtime Environment)  
python\>=3.12.0,\<3.13.0  
numpy\>=2.0.2  
scipy\>=1.14.0  
pandas\>=2.2.0  
pyyaml\>=6.0.2  
pydantic\>=2.10.0  
sounddevice\>=0.5.1  
pynput\>=1.7.7  
opencv-python\>=4.10.0  
mediapipe\>=0.10.20  
torch\>=2.5.0  
snntorch\>=0.9.4  
fastparquet\>=2024.11.0  
flygym\>=2.0.1  
fastapi\>=0.115.0  
uvicorn\>=0.32.0  
websockets\>=13.1  
laya\>=0.5.0  
onnxruntime-directml\>=1.20.0; sys\_platform \== "win32"  
onnxruntime\>=1.20.0; sys\_platform \!= "win32"

\# requirements\_cloud\_train.txt (Cloud GPU Training Environment)  
torch\>=2.5.0  
torchvision\>=0.20.0  
torchaudio\>=2.5.0  
timm\>=1.0.11  
transformers\>=4.46.0  
accelerate\>=1.1.0  
datasets\>=3.1.0  
snntorch\>=0.9.4  
onnx\>=1.17.0  
onnxscript\>=0.1.0  
optuna\>=4.1.0  
scikit-learn\>=1.5.2  
matplotlib\>=3.9.2  
seaborn\>=0.13.2

##### 2.4 Cloud Training Infrastructure and Rotation Architecture

High-compute training workflows (spatiotemporal 3D convolutions, metric triplet networks, neural autoencoders, and Laya router fine-tuning) utilize cloud GPU instances across Kaggle (Dual NVIDIA T4) and Google Colab environments.  
To maintain continuous training across preemptible free-tier cloud sessions, all pipelines adhere to a standardized checkpointing and sharding architecture:  
CHIMERA\_CLOUD\_HUB/  
├── datasets\_preprocessed/  
│   ├── brick1\_keystrokes\_shards/  
│   ├── brick2\_blendshapes\_shards/  
│   ├── brick3\_audio\_shards/  
│   └── brick4\_telemetry\_shards/  
├── checkpoints/  
│   ├── brick1\_triplet\_latest.pth  
│   ├── brick2\_tcn\_latest.pth  
│   ├── brick3\_unet\_latest.pth  
│   └── brick4\_laya\_latest.pth  
├── logs/  
│   └── training\_history\_master.csv  
└── exported\_onnx/  
    ├── brick1\_keystroke\_int8.onnx  
    ├── brick1\_triplet\_fp32.onnx  
    ├── brick2\_blendshape\_tcn.onnx  
    ├── brick3\_restorer\_causal.onnx  
    └── brick4\_laya\_router.onnx

Every training loop must implement an atomic checkpointing hook that serializes the complete training state at the close of every epoch. The state dictionary must bundle the model weights, optimizer momentum buffers, learning rate scheduler parameters, current epoch, global iteration count, best historical validation metric, and complete metric logs. Upon cloud session resumption, the training script parses the cloud directory, re-instantiates the optimizer state without momentum reset, and resumes execution seamlessly.

#### 3\. Core Telemetry Bus, Concurrency, and Fault-Tolerant Runtime

##### 3.1 Asynchronous Telemetry Message Contract

All subsystems communicate across an in-memory asynchronous bus using strict Pydantic schemas. Every message packet contains seven foundational fields, ensuring structural integrity and preventing runtime serialization failures:  
from pydantic import BaseModel, Field  
from typing import List, Optional, Dict  
from enum import Enum

class HardwareStatus(str, Enum):  
    ACTIVE \= "ACTIVE"  
    DEGRADED \= "DEGRADED"  
    KILLED\_BY\_SWITCH \= "KILLED\_BY\_SWITCH"  
    HARDWARE\_MISSING \= "HARDWARE\_MISSING"

class PredictionCandidate(BaseModel):  
    token: str  
    probability: float \= Field(ge=0.0, le=1.0)

class TelemetryPacket(BaseModel):  
    timestamp\_ms: float  
    brick\_id: str  
    hardware\_status: HardwareStatus  
    signal\_quality\_snr: float \= Field(ge=0.0, le=1.0)  
    top\_k\_predictions: List\[PredictionCandidate\]  
    biometric\_vector\_score: Optional\[float\] \= None  
    inference\_latency\_ms: float

##### 3.2 Decoupled Two-Process Concurrency Model

To eliminate resource contention, thread starvation, and OpenGL context destruction, the system executes across two isolated operating system processes:  
\[ PHYSICAL SENSORS & INPUT DEVICES \]  
  │ Laptop Mic        │ Webcam Stream      │ USB Transducer     │ Keyboard Hooks  
  ▼                   ▼                    ▼                    ▼  
\[ PROCESS A: PERCEPTION, ROUTING & LOCAL WEB SERVER (CPU Budget: 4 Cores) \]  
  ├─ Brick 1: Acoustic Keystroke CNN & Typist Triplet Net (DirectML / CPU)  
  ├─ Brick 2: MediaPipe FaceLandmarker Tasks API & Blendshape TCN  
  ├─ Brick 3: 1D Waveform Convolutional Restoration U-Net  
  ├─ Brick 4: Laya Calibrated System 1 Decision Router  
  ├─ Asynchronous Central Bus & Ring-Buffer Telemetry Queue  
  └─ FastAPI WebSocket Hub (Broadcasts 60 Hz State to Browser Dashboard)  
          │  
          │ Localhost Loopback Interface (UDP / WebSockets: Port 8765\)  
          ▼  
\[ PROCESS B: EMBODIED BIOMECHANICAL SIMULATION (CPU Budget: 2 Cores) \]  
  ├─ Native Main Thread Execution Context (OpenGL / GLFW Native Owner)  
  ├─ FlyGym 2.x Drosophila Biomechanical Model & MuJoCo 3.x Physics Engine  
  ├─ Brick 5: Real Drosophila Connectome Spiking Network (snnTorch LIF)  
  ├─ Brick 6: Ventral Nerve Cord CPG Controller & Locomotion Stepper  
  └─ High-Priority Neuromuscular Bio-Freeze Lockout Circuit

##### 3.3 Thread Allocation and Resource Budgeting

To prevent thread oversubscription on a system with 16 logical processing cores, thread allocations are enforced at initialization:

* **Process A Thread Allocation:**  Thread pools for PyTorch and ONNX Runtime are restricted to two threads each (torch.set\_num\_threads(2), intra\_op\_num\_threads=2). OpenCV frame processing is limited to two threads. The central asynchronous event loop manages I/O across remaining cores.  
* **Process B Thread Allocation:**  MuJoCo physics steps execute within the native main thread. Connectome sparse matrix operations are constrained to two worker threads.  
* **Memory Allocations:**  Memory consumption is strictly bounded. Process A is budgeted for 4.5 GB of system RAM; Process B is budgeted for 3.5 GB. Total system memory utilization remains under 10 GB, preventing paging operations on 32 GB host configurations.

#### 4\. Brick 1: Acoustic Keystroke Inference, Typist Biometrics, and Privacy Shield

##### 4.1 Subsystem Overview and Mathematical Principles

Brick 1 processes raw acoustic audio from the internal laptop microphone to perform three tasks: decoding typed alphanumeric characters, verifying operator identity through acoustic and temporal typing dynamics, and actively masking side-channel emissions.  
Mechanical keystrokes generate sound through two structural mechanisms: the mechanical impact of the keycap hitting the bottom housing, and the acoustic resonance propagating through the laptop chassis. The acoustic signal  \$x(t)\$  represents the convolution of the key excitation force  \$s(t)\$  and the physical impulse response of the chassis  \$h(t)\$ :  
\$\$x(t) \= s(t) \* h(t) \+ n(t)\$\$  
Because mechanical keys possess unique spatial coordinates relative to the microphone,  \$h(t)\$  varies predictably across the keyboard matrix. High-frequency structural resonances between 4 kHz and 16 kHz carry critical discriminating information.

##### 4.2 Data Acquisition and Anti-Leakage Hygiene

Training models on acoustic side channels presents severe risks of data leakage. Models frequently learn ambient background features, such as room reverberation or fan noise, rather than keystroke acoustics. Data acquisition enforces rigorous controls:

* **Target Key Space:**  The vocabulary captures 36 classes (lowercase alphabet a-z, numerals 0-9, Space, Enter, Backspace).  
* **Acquisition Protocol:**  A prompt utility presents keys in randomized sequences. Each target key is recorded 50 to 75 times.  
* **Typist Biometric Dataset:**  The authorized user and four recruited impostors type identical sentences within the same physical environment, using the same desk and laptop, in an interleaved sequence.  
* **Session-Level Splitting:**  Data is split strictly by complete recording sessions. Sliding windows from the same session never cross train and validation splits.  
* **Silence-Only Control Test:**  The trained model is evaluated on segments of ambient room silence containing zero typing. Biometric verification accuracy on silence must remain within  \$50.0\\% \\pm 3.0\\%\$  to prove that background room acoustics are not functioning as an ungrounded shortcut.

##### 4.3 Feature Engineering and Energy-Peak Snapping

Audio streams captured at 44.1 kHz undergo high-pass filtering (Butterworth filter, cutoff at 100 Hz, order 4\) to eliminate electrical and mechanical fan noise. Keystroke boundaries are localized using an automated energy-peak snapping algorithm:

1. Coarse temporal timestamps are registered via OS keyboard hooks.  
2. A 300 ms audio slice surrounding the timestamp is evaluated for root-mean-square (RMS) energy across a sliding 5 ms window.  
3. The maximum energy peak is localized, and a definitive 250 ms slice is extracted (30 ms prior to peak, 220 ms post-peak).  
4. The time-domain slice is transformed into both a 128-bin Mel-spectrogram and a Linear Short-Time Fourier Transform (STFT) with a Hann window (window size  \$N=1024\$ , hop size  \$R=256\$ ).

Temporal typing dynamics are captured by tracking keystroke transitions across four parameters: Dwell Time (key-down to key-up), Flight Time (key-up to subsequent key-down), Press-to-Press latency, and Release-to-Release latency. Sequences of 20 consecutive strokes form temporal behavioral vectors.

##### 4.4 Model Architecture: Keystroke Classifier and Biometric Triplet Network

The acoustic decoder evaluates the spectrogram slice using a modified ResNet-18 or CoAtNet-0 backbone. The architecture accepts a single-channel input and outputs a 36-dimensional probability distribution through a linear projection layer trained with cross-entropy loss and label smoothing ( \$\\alpha \= 0.1\$ ).  
Operator identity verification operates via a dual-branch hybrid neural network mapping inputs into a shared 128-dimensional metric embedding space  \$\\mathbb{R}^{128}\$ :

* **Acoustic Branch:**  Processes the 250 ms keystroke spectrogram through a lightweight convolutional encoder.  
* **Temporal Branch:**  Processes the 20-keystroke timing matrix through a 1D Temporal Convolutional Network.  
* **Feature Fusion:**  The resulting feature representations are concatenated and projected through a fully connected layer with  \$L\_2\$  normalization, ensuring all output vectors lie on a unit hypersphere ( \$\\\|f(x)\\\|\_2 \= 1\$ ).

The network is trained using Batch-Hard Triplet Margin Loss:  
\$\$\\mathcal{L}*{\\text{triplet}} \= \\sum*{i=1}^{B} \\left\\max\_{p \\in \\mathcal{P}*i} D(a\_i, p) \- \\min*{n \\in \\mathcal{N}\_i} D(a\_i, n) \+ \\alpha \\right\_+\$\$  
where  \$D(u, v) \= 1 \- \\frac{u \\cdot v}{\\\|u\\\|\_2 \\\|v\\\|\_2}\$ ,  \$\\mathcal{P}\_i\$  denotes the set of positive samples (same typist),  \$\\mathcal{N}\_i\$  denotes negative samples (impostor typists), and  \$\\alpha\$  is enforced at 0.20.  
\[ Raw Mic Audio (44.1 kHz) \] ──\> \[ High-Pass Filter (100 Hz) \] ──\> \[ Peak Snapper \] ──\> \[ 250 ms Slice \]  
                                                                                               │  
                 ┌─────────────────────────────────────────────────────────────────────────────┘  
                 ▼  
       \[ 128-Bin STFT / Mel \] ──────────────────────────┐  
                 │                                      │  
                 ▼                                      ▼  
     \[ ResNet-18 / CoAtNet-0 \]               \[ Acoustic CNN Branch \]      \[ 20-Keystroke Timing \]  
                 │                                      │                           │  
                 ▼                                      ▼                           ▼  
    \[ 36-Class Softmax Vector \]             \[ 64-D Acoustic Vector \]    \[ 64-D Temporal Vector \]  
                 │                                      └─────────────┬─────────────┘  
                 ▼                                                    ▼  
    \[ Multi-Temperature NLP \]                               \[ Feature Concatenation \]  
                 │                                                    │  
                 ▼                                                    ▼  
   \[ Final Command / Keystroke \]                               \[ Dense Projection Layer \]  
                                                                      │  
                                                                      ▼  
                                                         \[ L2 Normalization (128-D) \]  
                                                                      │  
                                                                      ▼  
                                                       \[ Cosine Distance Verification \]

##### 4.5 Multi-Temperature Natural Language Decoding Layer

The raw 36-class acoustic probability vector passes into a parallel decoding layer. To balance raw hardware benchmarking against language-level correction, the decoder simultaneously tracks four parallel streams:

* **Stream 0 (Unconstrained Raw Output):**  Evaluates pure acoustic argmax outputs without linguistic post-processing, providing an unbiased measure of acoustic model performance.  
* **Stream 1 (Conservative Decoding,**  **\$T=0.2**\$  **):**  Applies low-temperature scaling, favoring the top acoustic candidate while permitting dictionary corrections on common prefixes.  
* **Stream 2 (Balanced Decoding,**  **\$T=0.7**\$  **):**  Integrates word-level bigram statistics, resolving acoustically ambiguous keystrokes between physically adjacent keys.  
* **Stream 3 (Aggressive Correction,**  **\$T=1.2**\$  **, Top-**  **\$p=0.90**\$  **):**  Operates under high entropy, correcting severe acoustic corruption using beam search across robot command vocabularies.

##### 4.6 Acoustic Privacy Shield (Active Defensive Jamming)

To evaluate the mitigation of acoustic side channels, Brick 1 incorporates an active software jammer. The module generates synthetic acoustic masking signals played through laptop speakers or external transducers. Masking profiles include band-limited pink noise shaped to the chassis frequency spectrum, and randomized synthetic keystroke click transients generated with jittered inter-arrival times (30 to 90 ms). The effectiveness of the shield is evaluated by calculating the degradation of the keystroke classifier's Top-1 accuracy under varying jammer sound pressure levels.

#### 5\. Brick 2: Spatiotemporal Silent Lip-Reading, Liveness, and Gaze Tracking

##### 5.1 Subsystem Overview

Brick 2 provides a zero-acoustic visual communication and authentication interface. It tracks facial geometry from standard 30 FPS webcam video to classify silent commands, extract physiological vitals via remote photoplethysmography (rPPG), and estimate coarse eye gaze to gate perceptual attention.

##### 5.2 Single-Pass Facial Mesh Architecture (MediaPipe Tasks API)

To maximize computational efficiency, visual processing avoids running multiple independent feature extractors. A single forward pass through the MediaPipe Tasks FaceLandmarker (face\_landmarker.task) extracts 478 3D facial landmarks and 52 real-time ARKit blendshape coefficients simultaneously at under 15 ms per frame:  
\[ Raw Video Frame (640x480 @ 30 FPS) \]  
                 │  
                 ▼  
 \[ MediaPipe FaceLandmarker (.task) \]  
                 │  
  ┌──────────────┼──────────────────────────────┐  
  │              │                              │  
  ▼              ▼                              ▼  
\[ 52 Blendshapes \] \[ 478 3D Landmarks \]       \[ Region of Interest Crops \]  
  │              │                              │  
  │              ├─ Eye Corners & Irises        ├─ Forehead & Cheek Triangles  
  │              │    │                         │    │  
  │              │    ▼                         │    ▼  
  │              │  \[ Coarse Gaze Zones \]       │  \[ POS / CHROM rPPG Pulse \]  
  │              │                              │    │  
  │              └─ Lip Contours                │    ▼  
  │                   │                         │  \[ Pulse SNR Liveness Gate \]  
  ▼                   ▼                         ▼  
\[ 1D-TCN Engine \] \<───┴───────────────── \[ 96x96 CLAHE Lip ROI (3D-CNN Baseline) \]  
  │  
  ▼  
\[ 8 Silent Commands \+ IDLE \]

##### 5.3 Command Vocabulary and Kinematic Visual Voice Activity Detection

The silent command space is restricted to eight visually distinct, non-homophenous action words: WALK, STOP, LEFT, RIGHT, BACK, FORAGE, GROOM, FREEZE, plus a neutral IDLE state. Confusing phoneme pairs (such as pat/bat) are excluded in favor of distinct mouth opening, puckering, and widening kinematics.  
Visual Voice Activity Detection (V-VAD) operates without acoustic cues by calculating the differential aperture velocity across lip landmark coordinates:  
\$\$V\_{\\text{aperture}}(t) \= \\frac{d}{dt} \\\| L\_{\\text{upper\\\_lip\\\_center}}(t) \- L\_{\\text{lower\\\_lip\\\_center}}(t) \\\|\_2\$\$  
When  \$V\_{\\text{aperture}}(t)\$  exceeds a calibrated kinematic threshold, the system transitions from IDLE tracking to command buffer ingestion, capturing a sliding window of 30 frames (1.0 second).

##### 5.4 Dual-Stream Command Classification Models

Command classification benchmarks two distinct modeling strategies:

1. **Kinematic Blendshape 1D-TCN (Primary Production Engine):**  Accepts the 30-frame sequence of 52 blendshape vectors (specifically tracking jawOpen, mouthPucker, mouthFunnel, mouthSmileLeft, mouthSmileRight, and mouthPressLeft). Features are processed through a 4-layer dilated Temporal Convolutional Network with residual connections. This model requires negligible memory, executes in under 4 ms on CPU, and is invariant to skin tone, ambient illumination, and facial hair.  
2. **Spatiotemporal 3D-CNN (Comparative Research Baseline):**  Crops a 96x96 grayscale bounding box around the lip center, normalizes illumination via Contrast Limited Adaptive Histogram Equalization (CLAHE), and processes the  \$30 \\times 96 \\times 96 \\times 1\$  tensor through a spatiotemporal 3D-ResNet-18 frontend coupled with a multi-stage temporal convolutional network (MS-TCN).

##### 5.5 Physiological Liveness via Remote Photoplethysmography (rPPG)

To prevent visual spoofing via high-resolution photographs or recorded video playback, Brick 2 extracts subcutaneous blood volume pulses from facial skin pixels:

* **Region Selection:**  Facial landmarks dynamically isolate stable skin regions across the forehead and upper cheeks, excluding facial hair, eyes, and mouth regions.  
* **Color Signal Decomposition:**  Spatial pixel averages across red, green, and blue channels form continuous time-series signals  \$C\_R(t), C\_G(t), C\_B(t)\$ .  
* **Plane-Orthogonal-to-Skin (POS) Algorithm:**  The color signals are projected onto an orthogonal chrominance subspace to isolate pulse-induced hemoglobin absorption from surface motion artifacts:

\$\$S(t) \= P \\cdot \\begin{bmatrix} C\_R(t) \\\\ C\_G(t) \\\\ C\_B(t) \\end{bmatrix}\$\$

* **Spectral Analysis and Liveness Gating:**  The resulting signal passes through a bandpass filter (0.7 to 3.0 Hz, corresponding to 42 to 180 beats per minute). The Fast Fourier Transform (FFT) isolates the dominant peak frequency  \$f\_{\\text{pulse}}\$ . A physiological liveness score is calculated via the Signal-to-Noise Ratio (SNR) of the spectral peak relative to surrounding background energy:

\$\$\\text{SNR}*{\\text{rPPG}} \= 10 \\log*{10} \\left( \\frac{\\int\_{f\_{\\text{pulse}}-\\delta}^{f\_{\\text{pulse}}+\\delta} \|P(f)\|^2 df}{\\int\_{0.7}^{3.0} \|P(f)\|^2 df \- \\int\_{f\_{\\text{pulse}}-\\delta}^{f\_{\\text{pulse}}+\\delta} \|P(f)\|^2 df} \\right)\$\$  
If  \$\\text{SNR}\_{\\text{rPPG}}\$  falls below 3.5 dB, the visual stream flags a liveness failure, blocking command ingestion.

##### 5.6 Gaze Zone Estimation

Iris center coordinates relative to medial and lateral eye-corner landmarks establish a two-dimensional gaze angle. Gaze is classified into two functional zones: LOOKING\_AT\_KEYBOARD and CENTER\_ARENA. When gaze indicates the operator is looking down at the keyboard, Brick 2 command ingestion is temporarily suppressed to prevent unintended lip movements during typing from triggering false positive actions.

#### 6\. Brick 3: Degraded-Transducer Audio Restoration via 1D Waveform U-Net

##### 6.1 Subsystem Overview

Brick 3 acts as an emergency acoustic recovery pipeline. If primary microphone hardware is disabled, severed, or sabotaged, ordinary passive audio transducers (such as consumer headphones or unshielded piezo elements) can function as emergency microphones by capturing physical air pressure vibrations across their output diaphragms.  
Signals captured through unamplified, heavy-diaphragm transducers exhibit severe signal degradation: steep high-frequency roll-off above 3.5 kHz, massive sub-100 Hz electromagnetic hum, and a Signal-to-Noise Ratio (SNR) frequently dropping to between \-10 dB and \-15 dB. Brick 3 reconstructs intelligible speech and recoverable keystroke clicks from these corrupted raw waveforms.

##### 6.2 Hardware Interfacing and Heavy-Diaphragm Physical Simulation

Hardware recovery encompasses two verification methodologies:

1. **Physical Transducer Interfacing:**  Passive 3.5mm headphones are connected to the host via an external USB sound card adapter with dedicated microphone amplification, bypassing laptop TRRS jack impedance mismatches. Under Linux systems supporting hardware pin remapping, the ALSA utility hdajackretask overrides the headphone output pin into an input capture node.  
2. **Physical Heavy-Diaphragm Degradation Engine:**  To generate large-scale, paired training corpora without manual recording bottlenecks, clean audio  \$s(t)\$  passes through a calibrated physical transducer degradation function:

\$\$x\_{\\text{degraded}}(t) \= \\mathcal{F}^{-1} \\left( \\mathcal{F}(s(t)) \\cdot H\_{\\text{diaphragm}}(f) \\right) \+ n\_{\\text{hum}}(t) \+ n\_{\\text{thermal}}(t)\$\$  
where  \$H\_{\\text{diaphragm}}(f)\$  models an 8th-order low-pass roll-off starting at 3.2 kHz with \-24 dB/octave attenuation,  \$n\_{\\text{hum}}(t)\$  introduces 50 Hz/60 Hz power-line harmonics, and  \$n\_{\\text{thermal}}(t)\$  introduces Gaussian white noise calibrated to negative SNR regimes.

##### 6.3 Model Architecture: Causal 1D Convolutional U-Net

Audio restoration operates in the raw time domain using a fully convolutional 1D U-Net autoencoder, eliminating phase-estimation errors inherent in spectrogram inversion:  
\[ Degraded Audio Frame: 16 kHz, 1.0s (16,000 samples) \]  
                          │  
                          ▼  
            \[ Conv1D Layer 1 (Stride 2\) \] ──────── Skip 1 ────────\> \[ Deconv1D Layer 1 \]  
                          │                                                 ▲  
                          ▼                                                 │  
            \[ Conv1D Layer 2 (Stride 2\) \] ──────── Skip 2 ────────\> \[ Deconv1D Layer 2 \]  
                          │                                                 ▲  
                          ▼                                                 │  
            \[ Conv1D Layer 3 (Stride 4\) \] ──────── Skip 3 ────────\> \[ Deconv1D Layer 3 \]  
                          │                                                 ▲  
                          ▼                                                 │  
            \[ Conv1D Layer 4 (Stride 4\) \] ──────── Skip 4 ────────\> \[ Deconv1D Layer 4 \]  
                          │                                                 ▲  
                          ▼                                                 │  
            \[ Conv1D Layer 5 (Stride 4\) \] ──────── Skip 5 ────────\> \[ Deconv1D Layer 5 \]  
                          │                                                 ▲  
                          ▼                                                 │  
                  \[ Bottleneck Layer \] ─────────────────────────────────────┘  
                          │  
                          ▼  
           \[ Restored Audio Output (16,000 samples) \]

The encoder comprises five hierarchical 1D convolutional blocks utilizing strided convolutions (kernel size  \$k=15\$ , strides 2, 2, 4, 4, 4), projecting the 16,000-sample input down to a dense bottleneck representation of 250 temporal feature frames. The decoder mirrors the encoder using transposed 1D convolutions. Skip connections concatenate high-resolution feature maps from encoder stages directly to corresponding decoder stages, preserving localized transient timing required for keystroke identification.

##### 6.4 Multi-Objective Training Loss

The network is optimized using a composite objective balancing time-domain waveform alignment and multi-scale spectral fidelity:  
\$\$\\mathcal{L}*{\\text{total}} \= 0.4 \\cdot \\mathcal{L}*{\\text{SI-SDR}} \+ 0.6 \\cdot \\mathcal{L}\_{\\text{STFT}}\$\$

1. **Scale-Invariant Signal-to-Distortion Ratio (SI-SDR):**  Enforces precise phase and amplitude reconstruction:

\$\$e\_{\\text{target}} \= \\frac{\\langle \\hat{s}, s \\rangle}{\\\|s\\\|*2^2} s, \\quad e*{\\text{res}} \= \\hat{s} \- e\_{\\text{target}}\$\$  
\$\$\\mathcal{L}*{\\text{SI-SDR}} \= \-10 \\log*{10} \\left( \\frac{\\\|e\_{\\text{target}}\\\|*2^2}{\\\|e*{\\text{res}}\\\|\_2^2} \\right)\$\$

1. **Multi-Resolution Spectral Loss:**  Penalizes spectral envelope mismatches across three distinct STFT window resolutions ( \$N \\in \\{512, 1024, 2048\\}\$ ):

\$\$\\mathcal{L}*{\\text{STFT}} \= \\sum*{m=1}^{3} \\left( \\frac{\\\| \|STFT\_m(s)\| \- \|STFT\_m(\\hat{s})\| \\\|\_F}{\\\| \|STFT\_m(s)\| \\\|\_F} \+ \\frac{1}{T} \\\| \\log \|STFT\_m(s)\| \- \\log \|STFT\_m(\\hat{s})\| \\\|\_1 \\right)\$\$

#### 7\. Brick 4: Laya System 1 Router, Probability Calibration, and Selective Abstention

##### 7.1 Subsystem Overview

Brick 4 functions as the central executive decision router. Powered by the open-weight Laya architecture (convaiinnovations/laya), the router ingests high-dimensional telemetry vectors from Bricks 1, 2, and 3, resolving sensory ambiguities and outputting calibrated operational commands within a sub-150 ms inference budget.

##### 7.2 Typed Schema Definitions and Decision Heads

Laya utilizes non-autoregressive decision heads to map multimodal context directly into discrete classifications, continuous bounded metrics, and binary verifications. To prevent runtime divergence between native Python and ONNX backends, all categorical Choice heads are strictly bounded to 10 or fewer options:  
from laya import LayaApp, Choice, Score, Noul

chimera\_router \= LayaApp(name="ChimeraExecutiveRouter")

@chimera\_router.head  
class SystemRoutingDecision:  
    \# Bounded Choice Head 1: Winning Sensory Channel (5 Options \<= 10\)  
    winning\_channel: Choice\[  
        "KEYSTROKE\_ACOUSTIC",   
        "LIP\_KINEMATIC",   
        "RESTORED\_AUDIO",   
        "FUSED\_MULTIMODAL",   
        "ABSTAIN\_STATIONARY"  
    \]  
      
    \# Bounded Choice Head 2: Resolved Locomotion Command (9 Options \<= 10\)  
    resolved\_command: Choice\[  
        "CMD\_IDLE",   
        "CMD\_WALK",   
        "CMD\_STOP",   
        "CMD\_LEFT",   
        "CMD\_RIGHT",   
        "CMD\_BACK",   
        "CMD\_FORAGE",   
        "CMD\_GROOM",   
        "CMD\_FREEZE"  
    \]  
      
    \# Binary Noul Head: Operator Identity Verification  
    operator\_verified: Noul  \# Resolves to True / False verification  
      
    \# Continuous Metric Score: Overall System Operational Trust  
    system\_trust\_score: Score\[0.0, 10.0\]  \# Calibrated scalar trust metric

##### 7.3 Multi-Regime Operational Perturbation Dataset

The router is trained on a synthesized dataset of 3,000 telemetry scenarios spanning six distinct operational regimes:

* **Regime 1: Clean Multimodal Consensus:**  Keystroke acoustics and lip kinematics both report identical commands with high confidence ( \$SNR \> 0.85\$ ,  \$p \> 0.90\$ ). The router outputs FUSED\_MULTIMODAL with a high trust score.  
* **Regime 2: Hardware Sensor Kill Failover:**  The internal microphone is terminated. Acoustic telemetry drops to zero SNR. The router switches authority to LIP\_KINEMATIC within 200 ms, preserving control continuity.  
* **Regime 3: Sensory Conflict and Homophene Disambiguation:**  Acoustic noise obscures phonetic distinction between BACK and WALK, while visual blendshapes clearly indicate lip retraction. The router resolves the conflict in favor of the visual modality.  
* **Regime 4: Unauthorized Operator Attack:**  An unverified user types valid commands. Brick 1B reports a biometric cosine distance exceeding the EER threshold. The router drives operator\_verified to False, forcing resolved\_command to CMD\_FREEZE.  
* **Regime 5: Severe Optical Degradation:**  Camera obstruction or intense backlight destroys facial tracking. The router falls back exclusively to KEYSTROKE\_ACOUSTIC or RESTORED\_AUDIO.  
* **Regime 6: Total Sensory Blackout:**  All physical inputs exhibit  \$SNR \< 0.20\$  or extreme entropy. The router initiates selective abstention.

##### 7.4 Post-Hoc Temperature Scaling for Probability Calibration

Deep neural networks typically produce overconfident probability estimates. To ensure that predicted probabilities reflect true empirical likelihoods, Laya decision heads undergo post-hoc temperature scaling.  
Temperature scaling adjusts the unnormalized logit vector  \$z\$  using a single positive scalar parameter  \$T \> 0\$ :  
\$\$\\hat{p}*i \= \\frac{\\exp(z\_i / T)}{\\sum*{j=1}^{K} \\exp(z\_j / T)}\$\$  
The optimal temperature parameter  \$T^\*\$  is derived by minimizing negative log-likelihood (cross-entropy) over an isolated validation dataset:  
\$\$T^\* \= \\arg\\min\_T \\left( \-\\sum\_{n=1}^{N} \\sum\_{k=1}^{K} y\_{n,k} \\log \\left( \\frac{\\exp(z\_{n,k} / T)}{\\sum\_{j=1}^{K} \\exp(z\_{n,j} / T)} \\right) \\right)\$\$  
Calibration performance is evaluated using the Expected Calibration Error (ECE) across  \$M=10\$  equal-width probability bins:  
\$\$\\text{ECE} \= \\sum\_{m=1}^{M} \\frac{\|B\_m\|}{N} \\left\| \\text{acc}(B\_m) \- \\text{conf}(B\_m) \\right\|\$\$  
Temperature scaling reduces ECE from 0.24 down to under 0.06, ensuring decision probabilities represent reliable physical confidences.

##### 7.5 Selective Risk-Coverage Abstention Policy

Under severe environmental interference, guessing introduces unacceptably high operational risk. Brick 4 enforces a formal selective abstention mechanism. Locomotion commands are executed if and only if calibrated confidence meets an optimized threshold  \$\\tau^\*\$ :  
\$\$\\text{Action} \= \\begin{cases} \\arg\\max\_k \\hat{p}\_k & \\text{if } \\max\_k \\hat{p}\_k \\ge \\tau^\* \\\\ \\text{ABSTAIN\\\_STATIONARY} & \\text{if } \\max\_k \\hat{p}\_k \< \\tau^\* \\end{cases}\$\$  
The threshold  \$\\tau^\*\$  is selected along an empirical Risk-Coverage curve, enforcing a strict maximum error budget of  \$2.0\\%\$  over accepted predictions. When abstention activates, the robotic digital twin ceases locomotion and assumes a safe, balanced stance until sensory uncertainty subsides.  
       \[ Telemetry Ingestion: Bricks 1, 2, 3 \]  
                          │  
                          ▼  
             \[ Laya System 1 Router \]  
                          │  
         ┌────────────────┴────────────────┐  
         ▼                                 ▼  
\[ Raw Logit Vector z \]           \[ Biometric Noul Head \]  
         │                                 │  
         ▼                                 ▼  
\[ Temperature Scaling: z / T\* \]    \[ Operator Verified? \]  
         │                                 │  
         ▼                                 ├── NO ──\> \[ TRIGGER BIO-FREEZE \]  
\[ Calibrated Probabilities p \]             │  
         │                                 └── YES  
         ▼                                      │  
\[ Confidence Test: max(p) \>= tau\* \] \<───────────┘  
         │  
         ├── NO  ──\> \[ ABSTAIN: HOLD SAFE STANCE \]  
         │  
         └── YES ──\> \[ DISPATCH COMMAND TO PROCESS B \]

#### 8\. Brick 5: Drosophila Connectome Spiking Neural Network and Synaptic Plasticity

##### 8.1 Neuromorphic Architecture and Biological Scope

Brick 5 replaces conventional artificial neural networks with an embodied biological neural circuit derived directly from the complete electron-microscopy connectome of  *Drosophila melanogaster*  (FlyWire v783 and MaleCNS v1.0).  
The biological network bridges sensory input from the router to physical descending motor commands driving locomotion.  
\[ Laya Router Commands / Sensory Telemetry \]  
                     │  
                     ▼  
  \[ Primary Sensory Neurons (Poisson / Latency Spikes) \]  
                     │  
                     ▼  
      \[ Antennal Lobe / Optic Lobe Interneurons \]  
                     │  
                     ▼  
  ┌──────────────────┴──────────────────┐  
  │                                     │  
  ▼                                     ▼  
\[ Mushroom Body (2,000 Kenyon Cells) \]  \[ Central Complex (Ring / Fan-Shaped Body) \]  
  │                                     │  
  ▼                                     │  
\[ Mushroom Body Output Neurons (MBON) \] │  
  │                                     │  
  └──────────────────┬──────────────────┘  
                     │  
                     ▼  
   \[ Descending Motor Neurons (DNa02, MDN, P9, aDN1) \]  
                     │  
                     ▼  
      \[ Process B: FlyGym CPG Controller \]

##### 8.2 Dual-Track Execution Strategy

To resolve the trade-off between real-time physics constraints and anatomical completeness, the subsystem operates across two dedicated configurations:

1. **Live Sub-Connectome (Real-Time Control Profile):**  Isolates a functional circuit of 2,000 to 5,000 verified neurons spanning sensory integration, associative learning (Kenyon Cells), premotor coordination (Central Complex), and descending motor control. Implemented using sparse matrix operators in PyTorch and snnTorch, this sub-network executes sub-15 ms update cycles on CPU, supporting live closed-loop control.  
2. **Full-Brain Connectome (Offline Benchmark Profile):**  Loads the complete 127,000 to 166,000 neuron graph from sparse Parquet adjacency tables. This configuration evaluates graph topology, degree distributions, and network resilience under simulated lesion experiments, generating publication-grade benchmark data offline.

##### 8.3 Leaky Integrate-and-Fire Biophysical Dynamics

Neuron membrane dynamics are governed by the Leaky Integrate-and-Fire (LIF) differential formulation, discretized for step-wise simulation:  
\$\$V\_it \= \\beta V\_it-1 \+ \\sum\_{j} W\_{ij} S\_jt-1 \- V\_{\\text{th}} S\_it-1\$\$  
\$\$S\_it \= \\Theta(V\_it \- V\_{\\text{th}})\$\$  
where  \$V\_it\$  represents the membrane potential of neuron  \$i\$  at time  \$t\$ ,  \$\\beta \= \\exp(-\\Delta t / \\tau\_m)\$  is the membrane potential decay constant ( \$\\tau\_m \= 10.0\$  ms,  \$\\Delta t \= 1.0\$  ms),  \$W\_{ij}\$  denotes synaptic weight from pre-synaptic neuron  \$j\$ ,  \$V\_{\\text{th}} \= \-45.0\$  mV is the firing threshold,  \$V\_{\\text{reset}} \= \-55.0\$  mV is the resting potential, and  \$\\Theta(\\cdot)\$  denotes the Heaviside step function generating a discrete spike  \$S\_it \\in \\{0, 1\\}\$ .

##### 8.4 Backpropagation-Free Three-Factor Dopaminergic Synaptic Plasticity

Associative learning within the Mushroom Body occurs without global backpropagation through time. Plasticity across Kenyon Cell to Mushroom Body Output Neuron (KC  \$\\to\$  MBON) synapses is governed by a bio-plausible three-factor learning rule modulated by dopaminergic inputs from protocerebral anterior medial (PAM) and protocerebral posterior lateral (PPL1) neural clusters:  
\$\$\\Delta W\_{ij}(t) \= \\eta \\cdot e\_{ij}(t) \\cdot D(t)\$\$

1. **Pre-Synaptic Trace:**  Tracks Kenyon Cell spike history:  \$\\tau\_{\\text{pre}} \\frac{d x\_j}{dt} \= \-x\_j \+ S\_j(t)\$ .  
2. **Post-Synaptic Trace:**  Tracks MBON firing history:  \$\\tau\_{\\text{post}} \\frac{d y\_i}{dt} \= \-y\_i \+ S\_i(t)\$ .  
3. **Synaptic Eligibility Trace (**  **\$e\_{ij}**\$  **):**  Captures temporal coincidence between pre- and post-synaptic activation:

\$\$\\tau\_{\\text{elig}} \\frac{d e\_{ij}}{dt} \= \-e\_{ij} \+ x\_j(t) y\_i(t)\$\$

1. **Dopaminergic Reinforcement Signal (**  **\$D(t)**\$  **):**  Broadcast by Laya decision telemetry:

\$\$D(t) \= D\_{\\text{reward}}(t) \- D\_{\\text{punish}}(t)\$\$  
When the router verifies authorized control and forward progress, PAM neurons release reward dopamine ( \$D \> 0\$ ), strengthening targeted synapses. If an unauthorized operator attempts control or physical collisions occur, PPL1 neurons release punishment dopamine ( \$D \< 0\$ ), depressing active synaptic pathways.

##### 8.5 Topological Null-Model Ablations

To validate that behavioral performance originates from authentic biological connectome topology rather than generic network sparsity, the sub-connectome is benchmarked against two baseline controls:

* **Maslov-Sneppen Degree-Preserving Rewired Graphs:**  Edges are iteratively swapped while strictly preserving the in-degree and out-degree distributions of every individual neuron:

\$\$(u \\to v, \\; x \\to y) \\implies (u \\to y, \\; x \\to v)\$\$

* **Fully-Connected Multilayer Perceptron (MLP):**  Parameter-matched feedforward baseline.

Networks undergo progressive Poisson input spike dropout sweeps (0% to 50% random spike deletion) across 10 random seeds. Biological connectomes exhibit significantly superior fault tolerance compared to shuffled null graphs and dense MLPs.

#### 9\. Brick 6: Embodied Biomechanical Digital Twin (NeuroMechFly and FlyGym 2.x)

##### 9.1 Physics Simulation Environment

Brick 6 embodies the biological network within a physically grounded digital twin of  *Drosophila melanogaster*  using the FlyGym 2.x framework integrated with the MuJoCo physics engine. The environment simulates physical body dynamics, leg contact mechanics, adhesion forces, and environmental terrains (flat arena, rough terrain, and collision obstacles).

##### 9.2 Brain-to-Ventral Nerve Cord (VNC) Locomotion Mapping

High-level locomotion is driven by the population firing rates of specific Descending Neurons (DNs) projecting from Brick 5 into Central Pattern Generator (CPG) networks within the Ventral Nerve Cord:  
Descending Neuron Identifier,Biological Role,Biomechanical CPG Translation in FlyGym 2.x  
DNa02,Asymmetric steering and turning control.,"Modulates left-vs-right tripod stepping frequency and amplitude, inducing rapid rotational yaw."  
P9,Forward walking drive.,"Modulates canonical alternating tripod gait frequency (10 to 18 Hz), driving forward propulsion."  
MDN (Moonwalker),Backward walking initiator.,"Reverses leg stepping power strokes, driving backward locomotion away from obstacles."  
aDN1 / aDN2,Grooming and antennal sweeps.,Halts forward stepping and drives coordinated front-leg cleaning cycles over the head capsule.

##### 9.3 High-Priority Neuromuscular Bio-Freeze Lockout

If Brick 4 flags an unauthorized operator, or if severe biometric anomalies persist for more than 400 ms, the system triggers the high-priority Bio-Freeze interrupt:

1. Descending motor drive signals to CPG stepping controllers are clamped to zero.  
2. Joint actuators across all six legs are driven into co-contraction via high proportional-derivative (PD) controller gains ( \$K\_p \= 400.0, K\_d \= 20.0\$ ).  
3. The biomechanical body locks into an immovable crouch posture, freezing the digital twin in place.  
4. The locked state cannot be cleared until authorized biometric credentials and stable sensory metrics are re-established across the central bus.

\[ Laya Router: operator\_verified \== False \] ──\> \[ HIGH-PRIORITY INTERRUPT \]  
                                                          │  
     ┌────────────────────────────────────────────────────┴────────────────────────────────────────────────────┐  
     ▼                                                                                                         ▼  
\[ Clamp CPG Drive Amplitudes to 0.0 \]                                                     \[ Maximize Joint Actuator PD Gains \]  
     │                                                                                                         │  
     └────────────────────────────────────────────────────┬────────────────────────────────────────────────────┘  
                                                          ▼  
                                          \[ Locked Crouch Posture (Bio-Freeze) \]  
                                                          │  
                                                          ▼  
                                           \[ MuJoCo Locomotion Halted \]

##### 9.4 Closed-Loop Ascending Sensory Feedback

The digital twin does not operate as an open-loop actuator; it actively samples the virtual environment and streams feedback to upstream networks:

* **Compound Eye Visual Ingestion:**  Two multi-lens ommatidia arrays render 360-degree panoramic visual inputs, computing optic flow and directional looming vectors.  
* **Antennal Chemosensory Transduction:**  Virtual olfactory receptors calculate spatial concentration gradients from an active odor plume source, driving chemotactic orientation.  
* **Leg Proprioception and Ground Reaction Force:**  Joint angle sensors and tarsal contact switches detect surface collisions, triggering localized stumble-recovery stepping reflexes within the VNC.

#### 10\. Permutation, Combination, and Cross-Sensor Recovery Matrix

##### 10.1 Five-Tier Integration Ladder

Subsystems assemble into five distinct hierarchical deployment tiers:

* **Tier 1 (Solo Brick Diagnostics):**  Each module runs independently in isolated test harnesses, verifying baseline accuracy, feature extraction latencies, and local memory footprints.  
* **Tier 2 (Pairwise Integration Duos):**  
* *B1 \+ B3:*  Low-SNR audio restoration feeding restored audio into the acoustic keystroke classifier.  
* *B1 \+ B4:*  Acoustic keystroke predictions and typist biometric embeddings feeding the Laya router.  
* *B2 \+ B4:*  Silent lip-reading commands and physiological rPPG liveness feeding the Laya router.  
* *B5 \+ B6:*  Spiking sub-connectome driving the FlyGym biomechanical model in closed-loop physics.  
* **Tier 3 (Functional Trios):**  
* *B1 \+ B2 \+ B4:*  Acoustic-visual multimodal fusion with biometric authentication and command arbitration.  
* *B4 \+ B5 \+ B6:*  Calibrated high-level decision routing driving biological spiking circuits and embodied robotics.  
* **Tier 4 (Autonomous Embodied Agent):**  Integrates Bricks 1, 2, 4, 5, and 6, delivering an end-to-end multimodal bio-robotic agent.  
* **Tier 5 (Full CHIMERA System):**  The complete six-brick framework incorporating degraded-transducer audio restoration, visual perception, acoustic inference, calibrated decision routing, connectomics, and embodied physics.

##### 10.2 Hardware Kill-Switch Failover Matrix

The operational stability of Project CHIMERA is governed by a deterministic failover matrix evaluated on every 200 ms router tick:  
Active Hardware Disruption,Immediate Primary Sensor Impact,Dynamic Recovery Routing Path,Resulting Robotic Twin State,Latency Budget  
Internal Microphone Disabled,Acoustic SNR drops to 0.0; Brick 1 offline.,"Router shifts perceptual authority to silent lip blendshapes (Brick 2). If lips are idle, it queries retasked audio (Brick 3).",Locomotion persists without interruption via visual commands.,\$\\le 200\$  ms  
Webcam Hardware Terminated,Visual tracking lost; Brick 2 offline.,Router shifts authentication to acoustic typing biometrics (Brick 1B) and command authority to keystrokes.,Locomotion persists via acoustic typing inputs.,\$\\le 200\$  ms  
Impostor Operator at Keyboard,Biometric cosine distance exceeds EER threshold ( \$D \> 0.42\$ ).,"Router forces operator\_verified to False, overrides active commands, and triggers the Bio-Freeze interrupt.",Immediate joint stiffening; fly enters locked crouch posture.,\$\\le 100\$  ms  
High Optical & Acoustic Noise (  \$SNR \< 0.20\$  ),Calibrated prediction confidence drops below  \$\\tau^\*\$  ( \$\\max(p) \< 0.72\$ ).,Selective abstention policy activates; router suppresses uncertain command dispatch.,Fly smoothly halts and maintains balanced stationary stance.,\$\\le 150\$  ms  
Primary Mic Cut \+ Headphones Retasked,Clean audio lost; Brick 3 receives low-SNR static input.,Causal 1D U-Net reconstructs speech and clicks; restored audio feeds Brick 1.,Fly resumes locomotion via reconstructed acoustic commands.,\$\\le 250\$  ms

#### 11\. High-Value Machine Learning Extension Modules

Project CHIMERA incorporates five research-grade extensions that interface cleanly with the telemetry bus without requiring modifications to core models:

##### 11.1 Closed-Loop Bidirectional Feedback ("Fly Warns Human")

Standard robotic systems process commands unidirectionally (Human  \$\\to\$  Machine). This extension reverses the informational flow. When MuJoCo compound eye arrays detect an obstacle within two body lengths ( \$\< 5.0\$  mm), or if tarsal strain gauges detect foot slippage, ascending neural pathways dispatch a high-priority warning packet back to the Laya router. The router overrides high-speed user inputs, throttles locomotion, and triggers an visual obstacle alert within the UI dashboard.

##### 11.2 Cross-Modal Self-Supervision (Audio Auto-Labels Lip Video)

Acquiring labeled video corpora for silent lip-reading typically demands labor-intensive manual temporal annotation. This extension establishes a self-supervised cross-modal labeling pipeline. The operator speaks commands aloud while video is recorded. The high-confidence acoustic classifier (Brick 1\) automatically segments and labels the corresponding temporal visual blendshape streams, assembling large-scale lip-reading datasets without manual human intervention.

##### 11.3 Active Learning Hard-Example Harvester

Whenever the Laya router executes selective abstention due to high entropy or marginal confidence ( \$0.65 \\le \\max(p) \\le 0.72\$ ), the underlying multimodal telemetry snapshot (raw spectrogram, blendshape sequence, and transducer slice) is automatically serialized to a local disk queue (data/active\_queue/). Once 25 edge cases are logged, the operator provides supervised labels, and Laya's continuous adaptation loop fine-tunes router decision boundaries on CPU in 34 seconds, systematically eliminating operational blind spots.

##### 11.4 Operator Fatigue and Attention Estimator

The system tracks operator alertness by fusing three behavioral streams across time:

* **Typing Rhythmic Entropy:**  Tracks variance in keystroke flight times.  
* **Blink Kinematics:**  Tracks blink frequency and eye-closure duration using MediaPipe blendshapes (eyeBlinkLeft, eyeBlinkRight).  
* **Gaze Dispersion:**  Tracks the frequency and duration of gaze shifts away from the operational arena.

When the combined attention index drops below a safety threshold, the system smoothly caps the robotic twin's maximum forward speed, preventing erratic control inputs from an exhausted operator.

##### 11.5 Live Explainable AI (XAI) Inspector

A real-time diagnostic overlay exposes the internal features driving system predictions:

* **Visual Salience:**  Displays horizontal activation bars highlighting the Top-5 active facial blendshapes driving Brick 2 predictions.  
* **Acoustic Attribution:**  Computes localized Grad-CAM saliency heatmaps over the 128-bin spectrogram in Brick 1, revealing the specific time-frequency resonance bands that informed keystroke classification.

#### 12\. Statistical Validation and Publication Visualization Pipeline

To ensure absolute empirical rigor, all experimental evaluations execute across five random seeds and report non-parametric statistical significance tests (Wilcoxon signed-rank test for paired comparisons, Mann-Whitney U test for independent samples). Evaluations are visualized as publication-grade 300 DPI figures generated via an automated pipeline:  
experiments/  
├── brick1/  
│   ├── fig1\_spectrogram\_scales\_mel\_vs\_linear.png    \# Time-frequency resolution comparison  
│   ├── fig2\_qwerty\_top1\_accuracy\_heatmap.png       \# Spatial key accuracy over physical keyboard  
│   ├── fig3\_typist\_tsne\_128d\_clusters.png          \# Triplet embedding cluster separation  
│   └── fig4\_biometric\_roc\_det\_curves.png           \# Biometric ROC (AUC) and DET curve with EER point  
├── brick2/  
│   ├── fig5\_lip\_command\_9x9\_confusion\_matrix.png   \# Classification matrix for 8 commands \+ IDLE  
│   ├── fig6\_vvad\_aperture\_velocity\_trace.png       \# Kinematic thresholding and trigger alignment  
│   ├── fig7\_rppg\_spectral\_pulse\_fft.png            \# Live physiological pulse vs. photo spoof FFT  
│   └── fig8\_blendshape\_1dtcn\_vs\_3dcnn\_boxplot.png  \# Accuracy and latency distributions  
├── brick3/  
│   ├── fig9\_triple\_waveform\_spectrogram\_panel.png  \# Clean vs. Degraded vs. Restored audio  
│   ├── fig10\_psd\_frequency\_transfer\_curves.png     \# Power Spectral Density roll-off recovery  
│   └── fig11\_delta\_sisdr\_across\_snr\_bins.png       \# U-Net vs. Wiener filter restoration gain  
├── brick4/  
│   ├── fig12\_reliability\_diagram\_temperature.png   \# 10-bin ECE before vs. after scaling  
│   ├── fig13\_risk\_coverage\_abstention\_curve.png    \# Selective risk vs. coverage efficiency  
│   └── fig14\_channel\_routing\_5x5\_matrix.png        \# Sensory channel arbitration accuracy  
├── brick5/  
│   ├── fig15\_multilayer\_spike\_raster\_dynamics.png  \# Sensory \-\> KC \-\> MBON \-\> DN spike times  
│   ├── fig16\_connectome\_degree\_distribution.png    \# In/out degree power-law distributions  
│   └── fig17\_topological\_ablation\_dropout.png      \# Real Connectome vs. Shuffled vs. MLP  
├── brick6/  
│   ├── fig18\_arena\_2d\_locomotion\_trajectories.png  \# Spatial paths colored by walking speed  
│   ├── fig19\_tripod\_gait\_sixleg\_stance\_raster.png  \# Alternating tripod stance-swing cycles  
│   └── fig20\_joint\_torque\_biofreeze\_step.png       \# PD joint stiffening during emergency brake  
└── system/  
    ├── fig21\_multitrack\_killswitch\_timeline.png    \# Synchronized sensor drops and recovery trace  
    ├── fig22\_stacked\_latency\_pareto\_barchart.png   \# Component latencies (CPU vs. DirectML)  
    └── fig23\_memory\_cpu\_15min\_profile.png          \# System resource stability over extended runs

##### 12.1 Analytical Plot Specifications and Forensic Purpose

Every visualization serves a distinct role in diagnosing physical and architectural dynamics:

* **Physical QWERTY Accuracy Heatmap (Figure 2):**  Projects Top-1 classification accuracy across a physical keyboard layout. This reveals how acoustic discrimination correlates with physical proximity to the laptop microphone array, diagnosing localized structural damping across the chassis.  
* **Typist Biometric ROC and DET Curves (Figure 4):**  Evaluates the biometric verification trade-off between False Acceptance Rate (FAR) and False Rejection Rate (FRR). The Detection Error Tradeoff (DET) curve plots error rates on normal deviate scales, explicitly isolating the Equal Error Rate (EER) threshold where false accepts match false rejects.  
* **10-Bin Reliability Diagrams (Figure 12):**  Evaluates the probability calibration of the decision router by plotting sample accuracy against predicted confidence across 10 equal-width bins. Shaded areas illustrate the Expected Calibration Error (ECE) gap, demonstrating how post-hoc temperature scaling aligns raw network logits with empirical likelihoods.  
* **Topological Ablation Resilience Curves (Figure 17):**  Plots task accuracy across a sweep of Poisson input spike dropouts (0% to 50%). Comparing the biological  *Drosophila*  connectome against Maslov-Sneppen rewired null graphs demonstrates that fault tolerance is an intrinsic property of biological network topology.  
* **Synchronized Multi-Track Failover Timeline (Figure 21):**  Illustrates system-wide recovery across a continuous 60-second time series. Individual horizontal tracks plot acoustic input SNR, visual tracking state, router arbitration state, and robotic walking velocity, confirming that sensory failover occurs within the targeted 200 ms budget.

#### 13\. Modular Expansion Blueprint: Hardware, Sensor, and Algorithmic Extensions

Project CHIMERA is architected to facilitate future research expansions without restructuring existing pipelines. The codebase provides standardized extension hooks across four domains:

##### 13.1 Robotics Middleware Bridge: ROS2 Node Adapter

For deployments transferring control from simulated MuJoCo environments to physical robotic platforms (such as hexapod walkers or bio-inspired microrobots), the framework includes a standardized ROS2 bridge interface (bridges/ros2/):  
\# bridges/ros2/chimera\_ros2\_bridge.py  
import rclpy  
from rclpy.node import Node  
from geometry\_msgs.msg import Twist  
from std\_msgs.msg import Bool, Float32

class ChimeraROS2Bridge(Node):  
    def \_\_init\_\_(self):  
        super().\_\_init\_\_('chimera\_telemetry\_bridge')  
        self.cmd\_vel\_pub \= self.create\_publisher(Twist, '/cmd\_vel', 10\)  
        self.freeze\_pub \= self.create\_publisher(Bool, '/emergency\_freeze', 10\)  
        self.trust\_pub \= self.create\_publisher(Float32, '/system\_trust', 10\)

    def publish\_router\_state(self, telemetry\_packet: dict):  
        \# Maps Laya commands directly to standard ROS2 Twist velocity commands  
        twist \= Twist()  
        cmd \= telemetry\_packet.get("resolved\_command")  
        if cmd \== "CMD\_WALK":  
            twist.linear.x \= 0.05  \# 50 mm/s  
        elif cmd \== "CMD\_LEFT":  
            twist.angular.z \= 1.2  \# rad/s  
        elif cmd \== "CMD\_RIGHT":  
            twist.angular.z \= \-1.2  
        elif cmd \== "CMD\_BACK":  
            twist.linear.x \= \-0.03  
        self.cmd\_vel\_pub.publish(twist)

##### 13.2 Neuromorphic Hardware Deployment: SpiNNaker and Loihi Interfaces

The spiking neural network abstractions in Brick 5 isolate biophysical neuron equations from the execution backend. Dedicated export hooks allow the Live Sub-Connectome to compile directly into neuromorphic machine configurations:

* **Intel Loihi 2 (via Lava):**  Synaptic weight matrices and LIF constants map directly to fixed-point integer specifications required by Loihi's embedded neuro-cores.  
* **SpiNNaker 2:**  The network can be serialized into PyNN-compliant scripts for execution across massively parallel ARM neuromorphic arrays.

##### 13.3 Sensory Expansion: Dynamic Neuromorphic Vision and Tactile Sensor Arrays

The central bus interface is designed to accommodate emerging high-speed sensor modalities:

* **Event-Based Neuromorphic Cameras (DVS):**  Asynchronous event streams capturing microsecond-level pixel intensity changes can bypass standard frame-based MediaPipe tracking, routing temporal event surfaces directly into Brick 5's optical lobe neurons.  
* **High-Density Piezoelectric Tactile Matrices:**  Flexible sensory arrays mounted beneath the laptop or along robotic limbs can publish continuous surface vibration matrices, providing physical texture discrimination alongside acoustic keystroke tracking.

#### 14\. Operational Verification Playbook and Live Demonstration Protocol

##### 14.1 Rapid Local Verification Sequence

To confirm complete system integrity following installation or codebase modification, execute the standardized local verification sequence:  
\# 1\. Activate isolated Python 3.12 virtual environment  
source .venv/bin/activate  \# On Linux  
.venv\\Scripts\\activate     \# On Windows

\# 2\. Run diagnostic hardware suite  
python scripts/check\_hardware.py

\# 3\. Execute automated offline unit test suite  
pytest tests/ \-v

\# 4\. Launch Process A (Perception, Router & Telemetry Server)  
python \-m ui.server \--port 8765

\# 5\. Launch Process B (FlyGym MuJoCo Simulation Engine)  
python \-m bricks.brick6\_neuromechfly.process\_b\_runner

##### 14.2 Five-Minute Demonstration Script

When presenting the engineering framework, the following choreographed sequence demonstrates all critical architectural features within five minutes:

* **Phase 1: Baseline Multimodal Operation (0:00 \- 1:00):**  
* Initialize the framework using the one-click launcher.  
* Demonstrate the responsive Mission Control interface showing all six bricks reporting active status.  
* Type standard locomotion commands (WALK, LEFT, RIGHT) on the laptop keyboard; observe the immediate response of the 3D fruit fly traversing the virtual arena.  
* **Phase 2: Unauthorized Operator and Bio-Freeze (1:00 \- 2:00):**  
* Hand the keyboard to an un-enrolled operator.  
* Observe Brick 1B register an immediate spike in biometric cosine distance, exceeding the EER threshold.  
* Highlight the router triggering the high-priority Bio-Freeze interrupt within 100 ms: leg joint actuators stiffen into a crouch posture, halting the fly.  
* **Phase 3: Hardware Kill-Switch and Visual Failover (2:00 \- 3:00):**  
* Re-authenticate the authorized user to clear the Bio-Freeze.  
* Flip the internal microphone kill-switch on the dashboard.  
* Demonstrate silent lip-reading control: mouth commands silently toward the webcam; highlight the router seamlessly transferring command authority to Brick 2 within 200 ms without locomotion stutter.  
* **Phase 4: Environmental Stress, Jamming, and Calibrated Abstention (3:00 \- 4:00):**  
* Activate the acoustic privacy shield; show the spectrogram display filling with synthetic masking noise while keystroke classification degrades safely.  
* Increase the synthetic environmental noise slider to 75 percent.  
* Show Laya's calibrated confidence dropping below the selective abstention threshold  \$\\tau^\*\$ , smoothly commanding the fly into a balanced holding stance.  
* **Phase 5: Biological Connectome Verification (4:00 \- 5:00):**  
* Open the neuromorphic spike raster panel.  
* Toggle between the real  *Drosophila*  connectome and the Maslov-Sneppen degree-preserving rewired null graph under 30 percent spike dropout.  
* Show how biological network topology preserves descending motor coordination while the rewired control network experiences complete behavioral desynchronization.

#### 15\. Comprehensive Repository Layout and Source Blueprint

The finalized repository structure provides dedicated namespaces for core operational code, isolated brick implementations, training workflows, and scientific benchmarks:  
project-chimera/  
├── README.md                           \# System overview, hero demonstration, and metrics matrix  
├── LICENSE                             \# Open-source licensing declaration (Apache 2.0 / MIT)  
├── .gitignore                          \# Excludes raw audio/video datasets, weight checkpoints, and caches  
├── .gitattributes                      \# Git LFS configuration for binary model assets  
├── chimera\_config.yaml                 \# Master configuration file (switches, thresholds, paths)  
├── start\_chimera.bat                   \# Windows one-click local launcher  
├── start\_chimera.sh                    \# Linux one-click local launcher  
├── requirements\_local\_py312.txt        \# Pinned local runtime dependencies  
├── requirements\_cloud\_train.txt        \# Heavy cloud GPU training dependencies  
│  
├── assets/  
│   ├── face\_landmarker.task            \# MediaPipe Tasks FaceLandmarker model bundle  
│   ├── connectome/                     \# FlyWire v783 and MaleCNS v1.0 edge lists and sub-graphs  
│   └── models\_manifest.json            \# SHA-256 checksums and storage URLs for ONNX weights  
│  
├── core/  
│   ├── \_\_init\_\_.py  
│   ├── bus.py                          \# In-memory asynchronous telemetry bus and ring-buffer  
│   ├── schemas.py                      \# Pydantic data schemas validating telemetry packets  
│   ├── kill\_switch.py                  \# Software circuit-breakers for physical sensor streams  
│   ├── fsm.py                          \# Operational finite state machine and Bio-Freeze controller  
│   ├── onnx\_runner.py                  \# Hardware-accelerated DirectML/CPU ONNX inference loader  
│   ├── watchdog.py                     \# Fault-isolated process and sensor exception supervisor  
│   └── replay.py                       \# Deterministic session recorder and offline replay harness  
│  
├── bricks/  
│   ├── brick1\_acoustic\_key\_id/  
│   │   ├── collector.py                \# Synchronous audio and keyboard event recorder  
│   │   ├── features.py                 \# Time-frequency STFT, Mel, and CQT feature extractors  
│   │   ├── models.py                   \# Keystroke CNN classifier and biometric Triplet Network  
│   │   ├── nlp\_corrector.py            \# Multi-temperature decoding layer (Raw, 0.2, 0.7, 1.2)  
│   │   ├── privacy\_shield.py           \# Psychoacoustic active jamming module  
│   │   ├── standalone\_test.py          \# Standalone verification CLI with EER profiling  
│   │   └── weights/                    \# Exported FP32 and INT8 ONNX models  
│   │  
│   ├── brick2\_visual\_lips\_rppg/  
│   │   ├── recorder.py                 \# 30 FPS video recorder utilizing LIVE\_STREAM mode  
│   │   ├── preprocessor.py             \# Affine eye alignment, CLAHE lip ROI, and V-VAD filter  
│   │   ├── models.py                   \# 52-Blendshape 1D-TCN (primary) and 3D-CNN (baseline)  
│   │   ├── rppg\_vitals.py              \# POS and CHROM remote photoplethysmography pulse extractor  
│   │   ├── gaze\_tracker.py             \# Iris-to-eye-corner gaze zone estimator  
│   │   ├── standalone\_test.py          \# Standalone computer vision test harness  
│   │   └── weights/                    \# Exported blendshape TCN and 3D-CNN ONNX models  
│   │  
│   ├── brick3\_low\_snr\_restorer/  
│   │   ├── alsa\_retask\_guide.md        \# Documentation for Linux ALSA pin remapping  
│   │   ├── degradation\_sim.py          \# Physical heavy-diaphragm roll-off and noise simulator  
│   │   ├── paired\_collector.py         \# Cross-correlation lag-aligned paired audio recorder  
│   │   ├── models.py                   \# Causal 1D Convolutional U-Net Autoencoder  
│   │   ├── loss.py                     \# Composite SI-SDR and multi-resolution STFT loss  
│   │   ├── standalone\_test.py          \# Side-by-side Before/After audio previewer  
│   │   └── weights/                    \# Exported causal 1D U-Net ONNX weights  
│   │  
│   ├── brick4\_laya\_router/  
│   │   ├── schemas.py                  \# Typed Choice heads (\<=10 options), Nouls, and Scores  
│   │   ├── conflict\_generator.py       \# Programmatic telemetry conflict and failover generator  
│   │   ├── calibrator.py               \# Post-hoc scalar temperature scaling optimization  
│   │   ├── abstention\_gate.py          \# Risk-coverage policy engine enforcing selective abstention  
│   │   ├── continuous\_learner.py       \# 34-second local CPU continuous adaptation loop  
│   │   ├── standalone\_test.py          \# Replay test harness validating failovers and lockouts  
│   │   └── weights/                    \# Exported Laya decision router ONNX bundle  
│   │  
│   ├── brick5\_flybrain\_snn/  
│   │   ├── connectome\_loader.py        \# Sparse COO/CSR parser for FlyWire and MaleCNS data  
│   │   ├── encoders.py                 \# Poisson rate and temporal latency spike encoders  
│   │   ├── snn\_lif.py                  \# snnTorch Leaky Integrate-and-Fire simulation core  
│   │   ├── dopamine\_plasticity.py      \# Three-factor dopaminergic plasticity (KC \-\> MBON)  
│   │   ├── ablations.py                \# Maslov-Sneppen degree-preserving graph rewiring  
│   │   └── standalone\_test.py          \# Standalone neural spike injection test harness  
│   │  
│   ├── brick6\_neuromechfly/  
│   │   ├── arena.py                    \# MuJoCo physics arena (terrains, obstacles, odor plume)  
│   │   ├── vnc\_bridge.py               \# Descending neuron firing rate to CPG locomotion mapper  
│   │   ├── bio\_freeze.py               \# High-priority PD-gain joint-stiffening emergency brake  
│   │   ├── ascending\_feedback.py       \# Compound eye looming and antennal chemosensory extractor  
│   │   ├── process\_b\_runner.py         \# Dedicated Process B entrypoint for FlyGym simulation  
│   │   └── standalone\_test.py          \# Standalone keyboard-driven locomotion test script  
│   │  
│   └── extensions/  
│       ├── bidirectional\_feedback.py   \# Closed-loop "Fly Warns Human" looming override  
│       ├── cross\_modal\_distill.py      \# Audio-assisted self-supervised lip blendshape labeling  
│       ├── active\_harvester.py         \# Automatic serialization of low-confidence edge cases  
│       ├── fatigue\_estimator.py        \# Multimodal typing, blink, and gaze operator attention tracker  
│       └── xai\_inspector.py            \# Live top-5 blendshapes and Grad-CAM activation inspector  
│  
├── ui/  
│   ├── server.py                       \# Process A: FastAPI \+ WebSocket telemetry server  
│   ├── layout\_manager.py               \# Interface layout preset manager (Showcase, Lab, Minimal)  
│   └── dashboard/                      \# Modular 7-panel browser dashboard  
│       ├── index.html                  \# Responsive layout container with status ribbon  
│       ├── css/style.css               \# Mission Control styling and glowing brick indicators  
│       └── js/  
│           ├── bus\_client.js           \# WebSocket subscriber and telemetry latency profiler  
│           ├── panels\_perception.js    \# Spectrogram canvas, lip mesh overlay, and rPPG pulse trace  
│           ├── panels\_system.js        \# Typist radar, Laya probability gauges, and kill-switch deck  
│           └── panels\_robotics.js      \# MuJoCo viewport stream, spike raster, and freeze alert banner  
│  
├── bridges/  
│   ├── ros2/  
│   │   ├── chimera\_ros2\_bridge.py      \# ROS2 Twist and emergency freeze topic publisher  
│   │   └── package.xml  
│   └── unity/  
│       ├── udp\_sender.py               \# 60 Hz joint-angle and spatial pose UDP broadcaster  
│       └── csharp\_scripts/             \# Unity C\# joint receiver and holographic HUD scripts  
│  
├── notebooks/  
│   ├── 00\_cloud\_checkpoint\_template.ipynb \# Resumable multi-account checkpointing demonstration  
│   ├── 01\_brick1\_acoustic\_cnn\_and\_triplet.ipynb  
│   ├── 02\_brick2\_blendshape\_and\_lip\_vision.ipynb  
│   ├── 03\_brick3\_1d\_unet\_denoiser.ipynb  
│   ├── 04\_brick4\_laya\_finetune\_calibration.ipynb  
│   └── 05\_brick5\_full\_connectome\_ablations.ipynb  
│  
├── data/  
│   ├── raw/                            \# Local uncompressed audio, video, and session logs  
│   ├── shards/                         \# Preprocessed 100-250 MB binary .npz training tensors  
│   └── active\_queue/                   \# Harvested edge cases for continuous active learning  
│  
├── scripts/  
│   ├── check\_hardware.py               \# Validates Python 3.12, mic transients, camera, and MuJoCo  
│   ├── calibrate\_room.py               \# 10-second startup room noise floor and lighting profiler  
│   ├── pack\_dataset\_shards.py          \# Packs loose audio/video clips into binary .npz shards  
│   ├── download\_assets.py              \# Automated downloader for FlyWire, MediaPipe, and datasets  
│   └── generate\_all\_plots.py           \# Auto-generates all 23 publication-grade 300 DPI figures  
│  
├── packaging/  
│   ├── build\_portable.bat              \# Script to build portable distribution folder  
│   └── test\_clean\_room.py              \# Offline execution verifier on clean testbed machines  
│  
└── experiments/                        \# Statistical evaluation logs, CSV metrics, and figures  
    ├── brick1/  
    ├── brick2/  
    ├── brick3/  
    ├── brick4/  
    ├── brick5/  
    ├── brick6/  
    └── system/

