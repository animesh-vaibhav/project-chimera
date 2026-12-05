# **PROJECT CHIMERA: MASTER ENGINEERING SYLLABUS & RECONSTRUCTION MANUAL (PART 2\)**

**Continuation:** Phases 4 through 9 (System 1 Router, *Drosophila* Connectome SNN, Embodied NeuroMechFly, Full PnC & Kill-Switch Recovery, Portable Single-Folder App Packaging, and GitHub/Interview Playbook)

## **PHASE 4: BRICK 4 — CALIBRATED SYSTEM 1 EXECUTIVE ROUTER (LAYA / JEV)**

**Brick Objective:** Replace slow, hallucination-prone text-generating LLMs with a deterministic, sub-150 ms System 1 decision engine (Laya running locally via ONNX, optionally benchmarked against Jev API). This brick ingests structured telemetry from Bricks 1, 2, and 3 and emits calibrated **Choices** (active channel and command selection), **Nouls** (yes/no operator verification and liveness probabilities), and **Scores** (0–10 trust and signal integrity).

### **Topic 4.1: Decision Schema Architecture & Token-Budget Engineering**

> 1. **Strict Typed Output Contracts (Zero Free-Text Hallucination)**  
   * **Step 4.1.1:** Define four non-overlapping decision heads executed in a single batched forward pass every 200 ms:  
     * **Head A — operator\_verified (Noul):** Binary probability \$P(\\text{authentic user} \\mid \\text{embedding distance, rPPG liveness, dwell/flight rhythm})\$.  
     * **Head B — text\_domain (Choice, 4 options):** Classifies Brick 1 input as ENGLISH\_PROSE, ROBOT\_COMMAND, PASSWORD\_OR\_CODE, or AMBIENT\_NOISE. This prevents NLP autocorrect from corrupting passwords or code.  
     * **Head C — winning\_channel (Choice, 5 options):** Selects KEYSTROKE\_AUDIO, SILENT\_LIPS, RESTORED\_TRANSDUCER, FUSED\_AUDIO\_VISUAL, or ABSTAIN\_TOO\_NOISY.  
     * **Head D — resolved\_command (Choice, 17 options):** Resolves homophene and adjacent-key conflicts into one of the 16 locked robot directives plus NO\_OP.  
     * **Head E — system\_trust\_score (Score, 0–10):** Continuous integrity index displayed on Mission Control and logged to audit charts.  
> 2. **Schema Engineering Guardrails**  
   * **Step 4.1.2:** Strictly limit every Choice head to fewer than 20 discrete labels so options stay cleanly inside Laya's single-pass decision token budget without probability dilution.  
   * **Step 4.1.3:** Define a compact, fixed-key JSON input template (under 250 tokens per tick) containing strictly numeric telemetry, hardware kill-switch flags, top-3 predictions from Bricks 1–3, and the last 2 executed commands for temporal context.

### **Topic 4.2: Multi-Sensor Conflict & Edge-Case Dataset Construction**

> 1. **Scenario Taxonomy Generation**  
   * **Step 4.2.1:** Construct a structured training and validation corpus of 2,500–5,000 labeled JSONL telemetry snapshots spanning six operational regimes:  
     * **Regime 1 — Clean Agreement (25%):** Brick 1 and Brick 2 agree; operator distance is low; rPPG pulse is valid.  
     * **Regime 2 — Hardware Kill-Switch Failover (20%):** One or more sensors report KILLED\_BY\_SWITCH or HARDWARE\_MISSING; router must seamlessly select the surviving valid modality.  
     * **Regime 3 — Acoustic Interference / Homophene Conflict (20%):** High room noise ruins Brick 1 (signal\_quality\_snr below 0.3) while Brick 2 lip-reading stays crisp—or lip-reading outputs ambiguous homophenes while acoustic clicks disambiguate them.  
     * **Regime 4 — Impostor & Spoof Attacks (15%):** Valid commands arrive, but Typist Cosine Distance exceeds the EER threshold or rPPG liveness drops near 0.0; router must drive operator\_verified below 0.2 and force FREEZE / LOCK.  
     * **Regime 5 — Domain Switching (10%):** Random password strings vs. English sentences vs. robot commands to train Head B.  
     * **Regime 6 — Total Sensor Blackout / Abstention (10%):** All active sensors are flooded with noise or blocked; router must output ABSTAIN\_TOO\_NOISY rather than guessing randomly.  
> 2. **Real \+ Synthetic Split Discipline**  
   * **Step 4.2.2:** Generate 70% of training rows programmatically by perturbing real saved outputs from Bricks 1–3, and reserve 100% genuine live multi-brick recordings as the untouched blind validation and test splits. Pack as JSONL files and upload to CHIMERA\_CLOUD\_HUB/datasets\_preprocessed/brick4/.

### **Topic 4.3: Cloud Fine-Tuning (Kaggle 2× T4) & Local Continuous Adaptation**

> 1. **Base Model Selection & Cloud Fine-Tuning**  
   * **Step 4.3.1:** Load the open-weight Laya checkpoint (Apache 2.0) inside a Kaggle Dual-T4 notebook using laya training utilities.  
   * **Step 4.3.2:** Fine-tune across all five typed heads simultaneously using strictly proper scoring rules (Cross-Entropy for Choice, Binary Log Loss \+ Brier Score for Noul, Huber/Ordinal Loss for Score) with full-state checkpointing across sessions.  
> 2. **Local Live-Demo Online Adaptation (Laya Continuous Learner)**  
   * **Step 4.3.3:** Configure Laya's lightweight CPU continuous-update utility on your 32 GB laptop so that during a live exhibition or new room setup, collecting 200–300 verified telemetry samples updates the router weights locally in roughly 30–40 seconds on 8 CPU threads (using around 6.4 GB RAM) with zero cloud dependency.  
   * **Step 4.3.4 (Optional API Benchmark):** If you obtain TypeSafe Jev early-access credentials, run your exact blind test set through Jev zero-shot and include a **Local Fine-Tuned Laya vs. Hosted Zero-Shot Jev vs. Standard Prompted LLM** comparison table in your GitHub report.

### **Topic 4.4: Post-Hoc Probability Calibration & Selective Abstention Gate**

> 1. **Scalar Temperature Scaling (Fixing Overconfidence)**  
   * **Step 4.4.1:** Freeze the fine-tuned Laya weights and extract raw pre-softmax logits on the untouched validation set.  
   * **Step 4.4.2:** Optimize a single positive scalar temperature parameter $T$ per head by minimizing Negative Log-Likelihood (NLL) on the validation set. Verify that Expected Calibration Error (ECE) drops sharply (targeting ECE under 0.08–0.10).  
> 2. **Risk-Coverage Abstention Policy**  
   * **Step 4.4.3:** Sweep confidence thresholds $\tau \in [0.50,0.99]$ on the validation set to measure **Selective Risk** (error rate on accepted decisions) vs. **Coverage** (percentage of ticks not abstained).  
   * **Step 4.4.4:** Lock an operating threshold ${\tau }^{*}$ where Selective Risk on robot actuation stays under 2%, routing anything below ${\tau }^{*}$ to ABSTAIN (holding the fly safely in place).

### **Topic 4.5: Solo Execution, ONNX Export & Git Milestone**

> 1. **Quantized Local Deployment**  
   * **Step 4.5.1:** Export the fine-tuned Laya router to ONNX Runtime (verify \~1.7 GB FP32 or smaller INT8 quantized footprint and sub-150 ms batched CPU latency on the 32 GB laptop).  
   * **Step 4.5.2:** Run Brick 4 standalone using a replay harness that feeds pre-recorded JSON conflict streams and verifies exact routing switches, impostor lockouts, and abstention triggers.  
   * **Step 4.5.3:** Commit schemas, calibration parameters, plots, and manifest to feat/brick4-system1-router, merge to main, and tag v0.4-brick4-solo.

### **Topic 4.6: Mandatory Graphs, Plots, Tables & Charts for Brick 4**

> 1. **Reliability Diagrams (Before vs. After Temperature Scaling):** Side-by-side 10-bin confidence vs. empirical accuracy bar charts with the ideal diagonal reference line and annotated ECE values.  
> 2. **Risk-Coverage (Selective Prediction) Curve:** Line plot showing Error Rate vs. Automation Coverage as the abstention threshold $\tau$ increases, proving safer robot behavior under noise.  
> 3. **5×5 Channel-Routing Confusion Matrix:** Demonstrating accurate handoff across KEYSTROKE\_AUDIO, SILENT\_LIPS, RESTORED\_TRANSDUCER, FUSED, and ABSTAIN.  
> 4. **Latency Distribution Histogram & P50/P95/P99 Table:** Comparing Local Laya ONNX CPU vs. Local Prompted Small LLM vs. Cloud API round-trip latency.  
> 5. **Continuous CPU Adaptation Curve:** Accuracy and Brier Score improvement over 50, 100, 200, and 300 locally collected adaptation samples (showing 34-second CPU update efficiency).  
> 6. **Master Router Benchmark Table:** ECE (raw vs. calibrated), Brier Score, Macro-F1 across all 5 heads, P95 CPU latency (ms), RAM footprint (GB), and Abstention Safety Rate (%).

## **PHASE 5: BRICK 5 — *DROSOPHILA* CONNECTOME SPIKING NEURAL NETWORK (FLY BRAIN)**

**Brick Objective:** Load the real biological wiring graph of the fruit fly central nervous system (FlyWire v783 / MaleCNS v1.0) as a sparse Leaky Integrate-and-Fire (LIF) spiking neural network. Use this evolved biological circuit as (A) a noise-resilient sensory-motor bridge translating Laya's intent into biological descending-neuron commands, and (B) a backprop-free dopamine learning circuit.

### **Topic 5.1: Connectome Acquisition & Functional Sub-Circuit Scoping**

> 1. **Verified Open-Source Connectome Integration**  
   * **Step 5.1.1:** Pull the sparse *Drosophila* connectome edge tables and pre-mapped neuron annotations from Neuromorphicism/fly-brain-snntorch and philshiu/Drosophila\_brain\_model (based on FlyWire v783, optionally cross-referenced against MaleCNS v1.0).  
   * **Step 5.1.2:** Inspect and catalog the four functional neuron populations required by Project CHIMERA:  
     * **Sensory Input Neurons:** Mechanosensory/auditory Johnston's Organ neurons (for acoustic click/vibration spike injection) and Optic Lobe motion-sensitive T4/T5 neurons (for lip/obstacle visual flow).  
     * **Associative Memory Circuit (Mushroom Body):** \~4,000 Kenyon Cells (KCs) synapsing onto \~96 Mushroom Body Output Neurons (MBONs), modulated by reward (PAM) and punishment (PPL1) Dopaminergic Neurons (DANs).  
     * **Central Complex Steering Ring:** Compass and steering neurons (EPG, PFL3) governing left/right heading bias.  
     * **Descending Neurons (Brain-to-VNC Output):** Specific locomotion and behavior command neurons (e.g., DNa02 for steering, MDN for backward walking, P9/oDN1 for forward walking, aDN1 for grooming/halting).  
> 2. **Two-Tier Scaling Strategy (Guarantees Smooth CPU Demo \+ Research Depth)**  
   * **Step 5.1.3:** Build **Profile A — Live Interactive Sub-Connectome** (\~5,000–15,000 biologically preserved neurons covering Sensory → Mushroom Body → Central Complex → Descending Neurons) for real-time 30–60 Hz closed-loop simulation on your laptop CPU.  
   * **Step 5.1.4:** Build **Profile B — Full-Brain Offline Benchmark** (130,000–166,000 sparse LIF neurons on Colab/Kaggle GPU or offline 32 GB CPU batch runs) for publication-grade scientific ablation charts.

### **Topic 5.2: Spike Encoding & Sparse LIF Dynamics (snnTorch / PyTorch Sparse)**

> 1. **Sensory-to-Spike Translation**  
   * **Step 5.2.1:** Implement deterministic encoders translating continuous signals from Bricks 1–4 into binary spike trains over discrete simulation windows (e.g., 50 ms biological window at $\Delta t=1ms$ \= 50 ticks):  
     * **Poisson Rate Encoder:** Maps Laya's verified command probabilities and steering magnitudes into firing rates (0–150 Hz) injected into target command/steering neurons.  
     * **Temporal Latency Encoder:** Maps exact millisecond keystroke inter-key intervals from Brick 1 directly into precise spike arrival times inside the mechanosensory input layer.  
> 2. **Sparse Matrix LIF Implementation (Low RAM Footprint)**  
   * **Step 5.2.2:** Store the synaptic adjacency matrix strictly in Compressed Sparse Row (CSR) or Coordinate (COO) format with biological excitatory (+1, acetylcholine) and inhibitory (-1, GABA/glutamate) neurotransmitter sign weights.  
   * **Step 5.2.3:** Configure Leaky Integrate-and-Fire membrane dynamics (resting potential ${V}_{rest}=-52mV$, threshold ${V}_{th}=-45mV$, refractory period $2.2ms$, synaptic decay $\tau =5ms$) matching published *Drosophila* biophysical simulations.  
   * **Step 5.2.4:** Read out rolling firing rates (Hz) from the targeted Descending Neurons to drive Brick 6 (NeuroMechFly).

A clean spike raster plot like the example below—tracking firing ticks across neuron populations over milliseconds relative to a stimulus onset—is the core diagnostic visual you will generate to verify biological propagation through your connectome:

### **Topic 5.3: Backprop-Free Dopamine Plasticity Loop (Mushroom Body \+ Laya Critic)**

> 1. **Three-Factor Bio-Plausible Learning Rule**  
   * **Step 5.3.1:** Freeze all connectome weights *except* the plastic synapses connecting **Kenyon Cells (KC) → Mushroom Body Output Neurons (MBON)**.  
   * **Step 5.3.2:** Maintain a decaying **Eligibility Trace** on every KC→MBON synapse whenever a Kenyon Cell fires in response to a noisy lip-motion or acoustic-rhythm pattern.  
   * **Step 5.3.3:** Connect Brick 4 (**Laya**) as the biological dopamine modulator:  
     * When Laya evaluates the same moment with high confidence (Noul greater than 0.90) and confirms the Fly Brain's classification matched the verified intent, trigger a virtual **PAM Dopamine Reward Pulse** reinforcing active KC→MBON synapses.  
     * When Laya detects a mismatch or impostor anomaly, trigger a **PPL1 Dopamine Punishment Pulse** depressing those active synapses.  
   * **Step 5.3.4:** Demonstrate live online adaptation (e.g., adapting to a new speaker's lip-velocity profile or a new typist's rhythm) using zero gradient descent and zero backpropagation.

### **Topic 5.4: Publication-Grade Scientific Ablation Arena**

> 1. **Three-Way Controlled Topology Benchmark**  
   * **Step 5.4.1:** Construct three strictly matched neural reservoirs with identical neuron counts and parameter budgets:  
     * **Model A (Real Connectome):** Authentic *Drosophila* biological wiring graph.  
     * **Model B (Degree-Preserving Shuffled Null Graph):** Same exact neurons and in/out degree distribution, but synaptic partners randomly rewired (Maslov-Sneppen rewiring) to destroy evolved biological motifs.  
     * **Model C (Standard Artificial Baseline):** Classic Echo State Network / 2-layer MLP of matched FLOPs.  
> 2. **Noise & Sensor-Corruption Stress Sweep**  
   * **Step 5.4.2:** Inject progressive input spike dropout (0%, 10%, 20%, 30%, 40%, 50%) and random Poisson background jitter into all three models while classifying noisy keystroke rhythms and command drives.  
   * **Step 5.4.3:** Log classification accuracy, descending-neuron firing stability, and energy proxy (total spikes fired per decision—spiking sparsity efficiency).

### **Topic 5.5: Solo Execution, Profiling & Git Milestone**

> 1. **Standalone Verification**  
   * **Step 5.5.1:** Run Brick 5 solo: inject synthetic command stimuli (WALK, TURN\_LEFT, GROOM, FREEZE), verify expected descending neurons (DNa02, MDN, aDN1) fire cleanly without runaway epileptic saturation, and verify CPU step speed stays above 20 Hz for Profile A.  
   * **Step 5.5.2:** Commit connectome loaders, dopamine loop, ablation scripts, and plots to feat/brick5-flybrain-snn, merge to main, and tag v0.5-brick5-solo.

### **Topic 5.6: Mandatory Graphs, Plots, Tables & Charts for Brick 5**

> 1. **Population Spike Raster Plot:** Time (ms) on X-axis vs. Neuron ID grouped by anatomical layer (Sensory → KC → MBON → Descending) with vertical dashed lines marking stimulus injection and Laya command shifts.  
> 2. **Connectome Graph Topology & Degree Distribution Plot:** Log-log in-degree/out-degree sparsity chart comparing biological modular hubs against an Erdős–Rényi random baseline.  
> 3. **Descending Neuron Firing-Rate Bar/Trace Chart:** Showing clean selective firing of DNa02 (Left/Right turn), P9 (Forward), MDN (Reverse), and aDN1 (Groom/Halt) under each command.  
> 4. **Dopamine Online Learning Curve (KC→MBON Plasticity):** Accuracy and synaptic weight-norm evolution over 100 live trials with zero backpropagation, showing fast adaptation after speaker/typist shift.  
> 5. **Topology Ablation Survival Curve:** Accuracy vs. Injected Spike Dropout (0% to 50%) plotting Real *Drosophila* Connectome vs. Degree-Preserving Shuffled Graph vs. Standard MLP.  
> 6. **Spiking Energy-Efficiency Chart:** Total synaptic operations (SynOps) per inference compared against dense matrix FLOPs of an equivalent ANN.  
> 7. **Summary Neuroscience Benchmark Table:** Neuron count, active synapse count, sparsity %, CPU tick latency (ms), Peak RAM (GB), 30%-noise survival accuracy, and SynOps reduction ratio.

## **PHASE 6: BRICK 6 — EMBODIED 3D DIGITAL TWIN (NEUROMECHFLY / FLYGYM 2.X \+ OPTIONAL UNITY BRIDGE)**

**Brick Objective:** Embody the entire Project CHIMERA intelligence stack inside a biomechanically accurate 3D fruit fly walking across terrain in MuJoCo (FlyGym 2.x), closing the physical sensorimotor loop with real leg physics, compound vision, and an unmistakable **Bio-Freeze Lockout** behavior during security events.  
The NeuroMechFly v2 environment below illustrates the target biomechanical setup—combining a micro-CT-accurate articulated fly body, rugged terrain physics, visual obstacles, and odor sources directly inside MuJoCo:

### **Topic 6.1: FlyGym 2.x Environment Setup & Custom Showcase Arena Design**

> 1. **Local CPU Installation & Speed Verification**  
   * **Step 6.1.1:** Install flygym (MuJoCo backend) inside your local Python virtual environment on the 32 GB laptop.  
   * **Step 6.1.2:** Run the bundled NeuroMechFly walking sanity benchmark and confirm headless \+ rendered stepping runs smoothly at or above real-time throughput on CPU without stalling RAM.  
> 2. **Custom Showcase Arena Configuration**  
   * **Step 6.1.3:** Configure a visually clear, high-contrast demonstration arena featuring four functional landmarks:  
     * **Flat & Rugged Terrain Strips:** Demonstrates physical leg compliance and tripod gait stability.  
     * **High-Contrast Cylindrical Obstacles:** Visible to the fly's simulated compound eyes (ommatidia) for live obstacle-avoidance feedback.  
     * **Target Odor Plume Beacon:** Enables autonomous FORAGE chemotaxis when commanded by the user.  
     * **Security Perimeter Ring:** Visual floor boundary where the fly halts or locks down during impostor events.  
   * **Step 6.1.4:** Enable native FlyGym biomechanical sensors: compound-eye visual arrays, bilateral antennae odor concentration sensors, joint angle/torque proprioception, and tarsal ground-contact forces.

### **Topic 6.2: Brain-to-Ventral-Nerve-Cord (VNC) Control Bridge**

> 1. **Hierarchical Locomotion Controller**  
   * **Step 6.2.1:** Map the continuous Descending Neuron firing rates from Brick 5 (Fly Brain SNN) into FlyGym's built-in **Hybrid Turning / CPG (Central Pattern Generator)** low-level controller:  
     * DNa02 Left/Right firing asymmetry → Differential leg step-amplitude turning bias (TURN\_LEFT, TURN\_RIGHT).  
     * P9 / Forward DN firing rate → Tripod gait oscillation frequency (WALK, FAST, SLOW).  
     * MDN firing rate → Reversed CPG phase coupling (BACK).  
     * aDN1 / Behavior trigger → Pre-recorded kinematic grooming or foraging chemotaxis subroutine (GROOM, FORAGE).  
> 2. **Hard Security Override (BIO-FREEZE Lockout Stance)**  
   * **Step 6.2.2:** Wire a dedicated high-priority interrupt channel straight from Brick 4 (**Laya**) to Brick 6 bypassing CPG momentum.  
   * **Step 6.2.3:** Whenever operator\_verified (Noul) drops below the security threshold (e.g., an impostor types on the keyboard or a photo spoof fails rPPG), zero all CPG drive amplitudes immediately, stiffen leg joint PD gains into a locked crouch posture, and flash a red security overlay banner on the 3D viewport within one frame.

### **Topic 6.3: Closed-Loop Ascending Sensory Feedback**

> 1. **Embodied Feedback into the Biological Brain**  
   * **Step 6.3.1:** On every 10th physics step, extract compressed ascending sensory signals from MuJoCo: (a) left vs. right compound-eye obstacle looming intensity, (b) bilateral odor gradient, and (c) leg-slip / stumble detection from tarsal contact sensors.  
   * **Step 6.3.2:** Route ascending obstacle and odor currents back into Brick 5's sensory input neurons so the fly autonomously steers around obstacles even while executing your high-level WALK or FORAGE command.  
   * **Step 6.3.3:** Publish fly telemetry (pose\_xyz, heading\_deg, speed\_mm\_s, gait\_state, lockout\_active) back onto the shared JSON bus for Mission Control plotting.

### **Topic 6.4: Optional Phase-8 Visual Upgrade — Unity Engine Front-End Bridge**

*(Build strictly AFTER the MuJoCo \+ Web/Desktop Mission Control stack is 100% finished and packaged)*

> 1. **Decoupled Physics-to-Unity Streaming**  
   * **Step 6.4.1:** Never re-implement MuJoCo insect physics in Unity C\#. Keep Python \+ FlyGym running headlessly as the single physics authority.  
   * **Step 6.4.2:** At 60 Hz, serialize a tiny 300-byte binary/JSON UDP packet containing the fly's root position/quaternion, 42 leg joint angles, active sensor-status flags, and lockout color state.  
   * **Step 6.4.3:** Build a lightweight Unity scene holding an articulated 3D fly mesh that strictly reads the UDP stream to animate joints, render dramatic spotlighting, and project floating holographic HUD rings around the arena for large auditorium projectors.

### **Topic 6.5: Solo Execution, Profiling & Git Milestone**

> 1. **Standalone Verification**  
   * **Step 6.5.1:** Run Brick 6 solo via a simple keyboard/JSON mock script issuing all 16 commands plus BIO-FREEZE, verifying smooth tripod walking, obstacle avoidance, clean freeze transitions, and stable memory usage over a 10-minute continuous run.  
   * **Step 6.5.2:** Commit arena definitions, Brain-to-VNC adapter, and telemetry plots to feat/brick6-embodied-fly, merge to main, and tag v0.6-brick6-solo.

### **Topic 6.6: Mandatory Graphs, Plots, Tables & Charts for Brick 6**

> 1. **2D Top-Down Arena Trajectory Plot:** Color-coded X-Y path of the walking fly showing start point, commanded turns, obstacle detours, odor-source arrival, and exact red X markers where Impostor BIO-FREEZE lockouts occurred.  
> 2. **Tripod Gait Foot-Contact Raster Diagram:** 6 horizontal bars (L1, L2, L3, R1, R2, R3 legs) shaded during ground stance phase vs. white during swing phase—proving biologically realistic alternating tripod locomotion.  
> 3. **Command-to-Actuation Response Time-Series:** Stacked time plots of (a) Laya Command Verdict, (b) Descending Neuron Firing Rate (Hz), (c) Fly Forward/Angular Velocity (mm/s, deg/s), and (d) Instantaneous Freeze Latency (ms) upon impostor detection.  
> 4. **Joint Angle & Ground Reaction Force Traces:** Sinusoidal leg flexion/extension curves comparing steady walking vs. rigid Bio-Freeze damping.  
> 5. **Summary Simulation Table:** Physics step size (ms), real-time throughput ratio (×RT), rendered FPS on 32 GB CPU, mean command-to-motion latency (ms), mean impostor-to-freeze latency (ms), and obstacle-avoidance success rate (%).

## **PHASE 7: FULL PERMUTATIONS & COMBINATIONS (PnC) INTEGRATION & KILL-SWITCH CROSS-SENSOR RECOVERY**

**Phase Objective:** Snap Bricks 1 through 6 together incrementally using the shared JSON bus (core/) so every subset works cleanly without sensor cross-talk, and implement deterministic **Hardware Kill-Switches** that prove live cross-sensor survival when microphones, cameras, or keyboards are cut off.

### **Topic 7.1: Serial PnC Integration Order (Never Wire All 6 at Once)**

Follow this strict bottom-up integration ladder, logging automated integration tests at every step:

> 1. **Tier 2 Integrations (2-Brick Duos)**  
   * **Step 7.1.1 — Duo A (Brick 3 \+ Brick 1, "Muted-Mic Ghost Logger"):** Route Brick 3 denoised passive-headphone output directly into Brick 1A Keystroke CNN; verify character recovery with internal mic muted.  
   * **Step 7.1.2 — Duo B (Brick 1 \+ Brick 4, "Polymorphic Typist Vault"):** Connect Brick 1A/1B to Laya; verify live English/Code/Password domain switching and instant Impostor Handover lockout.  
   * **Step 7.1.3 — Duo C (Brick 2 \+ Brick 4, "Homophene-Free Silent Commander"):** Connect Brick 2 Lip-Reader \+ rPPG to Laya; verify silent command disambiguation and printed-photo spoof rejection.  
   * **Step 7.1.4 — Duo D (Brick 5 \+ Brick 6, "Bio-Connectome Walker"):** Connect Drosophila SNN descending neurons directly to FlyGym 2.x; verify closed-loop walking and obstacle steering.  
> 2. **Tier 3 Integrations (3-Brick Trios)**  
   * **Step 7.1.5 — Trio A (Brick 1 \+ Brick 2 \+ Brick 4, "Cross-Sensor Referee"):** Run mic keystroke inference and webcam lip-reading simultaneously behind Laya; test flipping Mic OFF and Cam OFF live.  
   * **Step 7.1.6 — Trio B (Brick 2 \+ Brick 5 \+ Brick 4, "Dopamine Self-Adapting Lip-Reader"):** Close the KC→MBON dopamine feedback loop using Laya high-confidence verdicts.  
   * **Step 7.1.7 — Trio C (Brick 4 \+ Brick 5 \+ Brick 6, "Calibrated Neuro-Robot"):** Drive the 3D fly through Laya → Connectome SNN → MuJoCo with Bio-Freeze interrupt verified.  
> 3. **Tier 4 & Tier 5 Full Stack (4 to 6 Bricks — "Project CHIMERA")**  
   * **Step 7.1.8 — Tier 4 (Bricks 1 \+ 2 \+ 4 \+ 5 \+ 6):** Full verified human-to-fly interface using standard laptop mic \+ webcam (works on both Windows and Linux with zero hardware retasking required).  
   * **Step 7.1.9 — Tier 5 (All 6 Bricks):** Add Brick 3 (Retasked Passive Headphone / Degraded Transducer Restorer) as the ultimate fallback audio channel, completing the full cross-sensor resilience loop.

### **Topic 7.2: Master PnC Capability, Allowed-Input & Constraint Matrix**

Document this exact matrix inside docs/pnc\_matrix.md and mirror it as selectable presets inside the Mission Control launcher:

| Preset Tier | Active Bricks | Unlocked System Capability | Allowed Physical Inputs | Blocked / Failure States Handled |
| :---- | :---- | :---- | :---- | :---- |
| **Tier 1 (Solo)** | Any 1 of Bricks 1–6 | Independent benchmarking, dataset capture, and standalone demo of one modality. | Sensor native to that brick only. | No cross-sensor failover; sensor loss halts that brick cleanly. |
| **Tier 2A** | B1 \+ B3 | **Muted-Mic Ghost Logger:** Keystroke recovery via passive headphones when internal mic is disabled. | Passive 3.5mm headphones near keyboard on hard desk. | Soft surfaces damping vibration; extreme continuous clipping static. |
| **Tier 2B** | B1 \+ B4 | **Polymorphic Typist Vault:** Continuous user ID \+ smart English/Code/Password decoding. | Standard internal mic \+ physical keyboard typing. | Silent mouthing (no camera); heavy music masking clicks. |
| **Tier 2C** | B2 \+ B4 | **Spoof-Proof Silent Commander:** Zero-audio lip commands gated by rPPG heart-rate liveness. | Well-lit face on 30 FPS webcam. | Darkness, hands covering mouth, static photo/video spoofs (blocked). |
| **Tier 3A** | B1 \+ B2 \+ B4 | **Cross-Sensor Referee:** Seamless handoff between typing audio and silent lips under noise or kill-switches. | Mic \+ Webcam (either can fail dynamically). | Total dual-sensor blackout triggers safe ABSTAIN. |
| **Tier 3B** | B2 \+ B5 \+ B4 | **Dopamine Self-Adapting Reader:** Live backprop-free adaptation of lip-motion spiking memory. | Webcam lip motion \+ Laya calibrated feedback. | Uncalibrated/random noise below 90% confidence (gated off from dopamine updates). |
| **Tier 4** | B1 \+ B2 \+ B4 \+ B5 \+ B6 | **Zero-Trust Bio-Silicon Fly:** Verified typing or silent lips steer the 3D fly through a real insect connectome. | Laptop mic \+ webcam \+ keyboard (Windows & Linux native). | Impostor typist or spoof face triggers immediate BIO-FREEZE. |
| **Tier 5 (Full)** | All 6 Bricks | **Project CHIMERA:** Maximum resilience—even killing internal mic AND webcam falls back to denoised passive headphones \+ spiking cadence biometrics. | Any surviving channel among Internal Mic, Webcam, or Passive Headphones. | Killing *all* sensors simultaneously locks the fly safely in ABSTAIN / BIO-FREEZE. |

### **Topic 7.3: Hardware Kill-Switch & Cross-Sensor Recovery Protocol**

This is the centerpiece interactive mechanism you will demonstrate live to prove true cross-modal resilience:

> 1. **Four Independent UI & Hotkey Kill-Switches**  
   * **Step 7.3.1:** Implement hard software circuit-breakers in core/kill\_switch.py for: (1) **Internal Mic Switch**, (2) **Webcam Video Switch**, (3) **Retasked Transducer Switch**, and (4) **Keyboard Input Mode Switch**. Flipping a switch immediately zeroes that input stream at the ingestion boundary and flags hardware\_status: KILLED\_BY\_SWITCH on the bus.  
> 2. **Deterministic Cross-Sensor Failover Matrix**  
   * **Step 7.3.2 — Scenario A (Internal Mic KILLED while typing):** Brick 1A immediately loses internal mic audio. Laya inspects surviving channels:  
     * *Recovery Path 1:* If Passive Headphones (Brick 3\) are ON, Brick 3 restores desk/keyboard vibrations and feeds Brick 1A/1B—the fly keeps responding to typed commands via the speakers-as-mic\!  
     * *Recovery Path 2:* If all audio is OFF, Laya promotes Brick 2 (SILENT\_LIPS \+ rPPG liveness) to primary channel—the operator mouths WALK or TURN\_LEFT silently and the fly recovers smoothly within 250 ms.  
   * **Step 7.3.3 — Scenario B (Webcam Video KILLED):** Brick 2 loses silent lip-reading and rPPG pulse liveness.  
     * *Recovery Path:* Laya immediately shifts authentication exclusively to Brick 1B (**Acoustic Typist Triplet Identity**) and command input to Brick 1A (**Keystroke Audio**) or Brick 3 (**Restored Audio**). The fly stays fully controllable and impostor-protected in complete darkness or with a physical camera shutter closed.  
   * **Step 7.3.4 — Scenario C (Keyboard Physically Removed / Disabled):** No mechanical key clicks exist.  
     * *Recovery Path:* Laya detects zero acoustic key transients, routes command authority to Brick 2 (SILENT\_LIPS), and optionally enables desk-tap onset triggers via Mic/Brick 3 as binary START/STOP clutches.  
   * **Step 7.3.5 — Scenario D (All Perception Sensors KILLED or Noise greater than 80%):** Zero trustworthy channels survive.  
     * *Recovery Path:* Rather than hallucinating erratic motor spikes, Laya drives confidence below ${\tau }^{*}$, selects ABSTAIN\_TOO\_NOISY, and puts NeuroMechFly into a safe stationary **Holding Stance** until at least one clean sensor recovers.  
> 3. **Anti-Interference Finite State Machine (FSM) Guardrails**  
   * **Step 7.3.6:** Enforce clean mutual exclusion inside core/fsm.py so desk taps never masquerade as keystrokes and mouth movements while looking down at the keyboard never fire false lip commands (leveraging Gaze-Zone LOOKING\_AT\_KEYBOARD from Sub-Brick 2C and Laya's text\_domain head).

### **Topic 7.4: End-to-End Synchronization, Latency Budget & 32 GB RAM Ceiling**

> 1. **Strict Resource Budgeting on Local Laptop**  
   * **Step 7.4.1:** Run each brick in an isolated asynchronous worker thread/process communicating via fixed-size ring buffers (max length 3 frames/chunks) so slow ticks drop stale packets instead of building runaway memory lag.  
   * **Step 7.4.2:** Verify total local resource targets during a 15-minute full Tier-5 stress test:  
     * Brick 1 ONNX (Keystroke \+ Triplet): under 0.4 GB RAM, under 25 ms/event.  
     * Brick 2 ONNX (MediaPipe \+ Lip 3D-CNN \+ rPPG): under 0.8 GB RAM, under 55 ms/trigger.  
     * Brick 3 ONNX (1D Autoencoder): under 0.3 GB RAM, under 40 ms/chunk.  
     * Brick 4 ONNX (Laya Executive): \~1.7–2.2 GB RAM, under 140 ms/batch.  
     * Brick 5 (snnTorch Sparse Connectome Profile A): \~1.5–2.5 GB RAM, under 30 ms/window.  
     * Brick 6 (FlyGym 2.x MuJoCo \+ UI): \~2.0–3.0 GB RAM, steady 25–30 FPS.  
     * **Total Peak Footprint:** \~7–10 GB RAM—leaving over 20 GB headroom on your 32 GB EliteBook\!

### **Topic 7.5: Mandatory System-Wide Integration Plots & Tables**

> 1. **Cross-Sensor Recovery Timeline Strip Chart:** Multi-track synchronized timeline showing live kill-switch toggles (Mic OFF at $t=15s$, Cam OFF at $t=35s$, Noise Spike at $t=55s$), Laya's winning-channel switches, system command continuity, and zero dropped control epochs.  
> 2. **End-to-End Pipeline Latency Stacked Bar Chart:** Decomposing total human-action-to-fly-motion milliseconds across Ingestion, Preprocessing, ONNX Inference, Laya Routing, SNN Propagation, and MuJoCo Step.  
> 3. **32 GB System Telemetry Profile:** Dual line graph of RAM usage (GB) and CPU utilization (%) over a 15-minute full-stack stress test proving zero memory leaks.  
> 4. **PnC Ablation Summary Table:** Comparing accuracy, latency, security EER, and recovery speed across Solo, Duo, Trio, Tier-4, and Full Tier-5 configurations.

## **PHASE 8: CUSTOMIZABLE MISSION CONTROL INTERFACE & SINGLE-FOLDER PORTABLE PACKAGING**

**Phase Objective:** Wrap the entire framework into a visually stunning, fully customizable local desktop interface that launches from a single portable folder (CHIMERA.exe on Windows or ./chimera on Linux) with zero external Python installation required on the demo machine.

### **Topic 8.1: Customizable Mission Control Interface Architecture**

> 1. **Backend-to-Frontend Decoupled Design**  
   * **Step 8.1.1:** Run a local **FastAPI \+ WebSocket** server (127.0.0.1:8765) inside the main launcher process that streams live telemetry JSON at 15–30 Hz and compressed MJPEG/WebRTC frames for the Webcam Lip-Mesh and MuJoCo 3D Fly viewport.  
   * **Step 8.1.2:** Build the front-end as a clean local **Desktop Web-App Shell** (embedded via pywebview or compiled lightweight Electron/Tauri/PySide6 WebEngine so it opens as a native borderless desktop window rather than a cluttered browser tab).  
> 2. **Modular Drag-and-Toggle Panel System (Fully Customizable Layout)**  
   * **Step 8.1.3:** Implement 7 independent, dockable/hideable dashboard panels saved to ui\_layout.json:  
     * **Panel 1 — Live 3D NeuroMechFly Viewport:** Interactive camera angles (Follow Fly, Top-Down Arena, Compound-Eye POV) \+ red BIO-FREEZE border alert.  
     * **Panel 2 — Hardware Kill-Switch & PnC Brick Deck:** Physical-style toggle switches for Mic, Camera, Passive Headphones, Privacy Shield, and individual Bricks 1–6.  
     * **Panel 3 — Acoustic Spectrogram & Denoiser Scope:** Live scrolling Mel-spectrogram \+ Before/After waveform split for Brick 3\.  
     * **Panel 4 — Silent Lip-Mesh & rPPG Vitals Monitor:** Webcam overlay with 96×96 lip box, V-VAD velocity bar, and live heart-rate pulse curve.  
     * **Panel 5 — Typist Biometric Radar:** Live Cosine Distance gauge against the EER threshold line \+ Authorized vs. Impostor status badge.  
     * **Panel 6 — Laya System 1 Probability Console:** Real-time calibrated bar charts for operator\_verified (Noul), winning\_channel, text\_domain, and resolved\_command (plus the 4 Multi-Temperature NLP candidates).  
     * **Panel 7 — Connectome Spike Activity & Ablation Switch:** Live scrolling spike raster of descending neurons \+ toggle switching Real Connectome vs. Shuffled Graph vs. MLP.  
   * **Step 8.1.4:** Ship 4 built-in layout presets selectable in one click: **Preset 1 (Executive Showcase — 3 big panels)**, **Preset 2 (Cybersecurity Auditor)**, **Preset 3 (Neuroscience Lab)**, and **Preset 4 (Full Engineering Mission Control — all 7 panels)**.

### **Topic 8.2: Live Demo Controls & One-Click Experiment Exporter**

> 1. **Interactive Stress-Test Controls**  
   * **Step 8.2.1:** Add a **Synthetic Room Noise Slider (0% to 80%)** directly on Panel 2 so judges can drag noise upward and watch Laya migrate live from KEYSTROKE\_AUDIO → RESTORED\_TRANSDUCER → SILENT\_LIPS → ABSTAIN.  
   * **Step 8.2.2:** Add an **"Enroll New Authorized Typist" Wizard** (60-second live typing enrollment saving a fresh centroid to brick1\_profile.json) so you can even enroll an interviewer during a demo and test impersonating *them*.  
   * **Step 8.2.3:** Add a **"Record & Export Session Report"** button that dumps a timestamped folder containing session CSV telemetry and auto-renders all recovery, latency, and biometric plots for immediate inspection.

### **Topic 8.3: Single-Folder Portable Packaging (CHIMERA.exe / Linux Bundle)**

> 1. **Choosing \--onedir Portable Folder Over Single-File .exe**  
   * **Step 8.3.1:** Package strictly in **One-Folder Standalone Mode** (NOT single-file compressed .exe). A compressed single-file bundle containing ONNX Runtime, MediaPipe, MuJoCo, and \~2 GB of weights takes 60–90 seconds to unpack to %TEMP% on every launch and often triggers antivirus false positives. A single self-contained folder (CHIMERA\_Portable/) boots in 3–5 seconds and runs directly from a USB drive or desktop folder.  
> 2. **Exact Portable Folder Directory Anatomy**  
   * **Step 8.3.2:** Structure the compiled output folder cleanly:  
     * CHIMERA\_Portable/CHIMERA.exe (Windows) or CHIMERA\_Portable/chimera (Linux) — single one-click entry point.  
     * CHIMERA\_Portable/\_internal/ — bundled isolated Python runtime, ONNX Runtime DLLs/SOs, MuJoCo physics libraries, MediaPipe native graphs, and compiled UI assets.  
     * CHIMERA\_Portable/models/ — versioned .onnx weights for Bricks 1–4 and sparse .npz connectome adjacency files for Brick 5 (kept outside the binary so updated Kaggle weights can be dropped in without recompiling\!).  
     * CHIMERA\_Portable/configs/ — editable chimera\_config.yaml, ui\_layout.json, and brick1\_profile.json.  
     * CHIMERA\_Portable/exports/ — auto-saved demo logs, plots, and screenshots.  
> 3. **Build & Verification Pipeline (PyInstaller Primary / Nuitka Performance Option)**  
   * **Step 8.3.3:** Audit all code for strict **portable path resolution** (resolving paths relative to the executable base directory rather than hardcoded C:\\Users\\... or /home/... strings).  
   * **Step 8.3.4:** Author packaging/chimera.spec explicitly including hidden data assets (MediaPipe .tflite/.binarypb landmark graphs, flygym MuJoCo .xml/.stl fruit fly meshes, and static web UI bundles).  
   * **Step 8.3.5:** Compile using **PyInstaller \--onedir** first for rapid testing; once verified, optionally compile critical Python glue modules with **Nuitka \--standalone** for tighter startup speed and native binary polish.  
   * **Step 8.3.6 (Clean-Room Offline Verification Test):** Copy CHIMERA\_Portable/ onto a USB drive, disable Wi-Fi completely, and launch CHIMERA.exe on a clean machine (or clean Windows Sandbox / Linux Live USB) that has **no Python installed**. Confirm all panels render, models load, kill-switches recover, and the 3D fly walks with zero missing-DLL or internet errors.

### **Topic 8.4: Release Tagging & Distribution Hygiene**

> 1. **GitHub Releases Packaging**  
   * **Step 8.4.1:** Zip CHIMERA\_Portable/ (excluding oversized weights if over GitHub's 2 GB release asset cap, providing a one-click download\_models helper that pulls versioned ONNX weights from Hugging Face Hub and verifies SHA-256 hashes).  
   * **Step 8.4.2:** Commit packaging specs and test logs to feat/portable-packaging, merge to main, and publish Git Release **v1.0-chimera-portable**.

## **PHASE 9: GITHUB PRESENTATION PLAYBOOK, MASTER EVALUATION MATRIX & LIVE INTERVIEW DEMO SCRIPT**

**Phase Objective:** Present Project CHIMERA with the visual polish, quantitative rigor, and storytelling clarity of an AI research lab—maximizing impact for technical interviews and KIIT Robotics Society showcases.

### **Topic 9.1: Executive GitHub Repository Presentation Blueprint**

> 1. **Landing Page (README.md) Visual Hierarchy**  
   * **Step 9.1.1:** Place a clean **Project CHIMERA Hero Banner** and a 15-second **Auto-Playing Split-Screen Demo GIF** right at the top showing: (Left) Silent lip-reading \+ Impostor lockout meter, (Right) Live 3D NeuroMechFly turning and freezing on command.  
   * **Step 9.1.2:** Follow immediately with a crisp **3-Sentence Executive Pitch**, a **Modular 6-Brick Architecture Diagram**, and a **Quick-Start Table** showing how to run any brick solo or launch the portable folder.  
   * **Step 9.1.3:** Embed the **Master Evaluation Summary Table** (Topic 9.2) and link directly to the curated experiments/ visual gallery so recruiters can verify every ROC curve, ECE calibration plot, spectrogram reconstruction, and connectome ablation chart in under 60 seconds.  
   * **Step 9.1.4:** Include a prominent **Responsible Disclosure, Ethics & Hardware Safety Statement** explaining that acoustic keystroke auditing and ALSA jack-retasking are strictly scoped to authorized defensive testing, paired directly with the **Acoustic Privacy Shield** mitigation tool and instant OS revert instructions.

### **Topic 9.2: Master Cross-Project Evaluation & Artifact Checklist**

Before declaring v1.0 complete, verify every cell in this master audit table is populated with real numbers and generated figures inside experiments/:

| Brick / Phase | Core Quantitative Metrics Logged | Mandatory Visual Artifacts in experiments/ |
| :---- | :---- | :---- |
| **Brick 1 (Acoustic Key & ID)** | Top-1/Top-3 Key Acc, CER/WER (4 Temps), Typist AUC-ROC & EER %, Privacy Shield Accuracy Drop | Waveform Slicer, Key Spectrogram Grid, 36×36 Confusion Matrix, QWERTY Error Map, t-SNE Typist Clusters, ROC/DET Curves, Shield Impact Chart |
| **Brick 2 (Silent Lips & Vitals)** | 16-Command Top-1/Top-3 Acc, Idle False-Trigger Rate, rPPG Spoof Detection Acc, CPU Latency | 96×96 CLAHE Lip Filmstrip, V-VAD Velocity Trace, 17×17 Confusion Matrix, Pose/Lighting Bars, rPPG Live vs. Spoof FFT Plot, Grad-CAM Overlay |
| **Brick 3 (Audio Restorer)** | **$\Delta$**SI-SDR (dB), PESQ, STOI, CPU Real-Time Factor (RTF), Downstream Keystroke Recovery % | Triple Waveform Plot, Triple Spectrogram Heatmap, PSD Frequency Transfer Curve, SNR Sweep vs. Wiener Filter, Downstream Recovery Bar Chart |
| **Brick 4 (Laya System 1\)** | Raw vs. Calibrated ECE, Brier Score, Routing Macro-F1, Selective Risk at 80% Coverage, P95 Latency | Before/After Reliability Diagrams, Risk-Coverage Abstention Curve, 5×5 Routing Matrix, CPU vs. LLM Latency Plot, 34s Online Adaptation Curve |
| **Brick 5 (Fly Brain SNN)** | 30%-Noise Survival Acc (Real vs. Shuffled vs. MLP), SynOps Efficiency Ratio, Dopamine Adaptation Speed | Multi-Layer Spike Raster, Connectome Degree Distribution, Descending Neuron Firing Rates, Dopamine Plasticity Curve, Topology Ablation Curves |
| **Brick 6 (NeuroMechFly)** | Physics Throughput (×RT), Rendered FPS, Command-to-Motion Latency, Impostor Freeze Latency | Top-Down 2D Trajectory Map, 6-Leg Tripod Gait Raster, Command/Velocity/Freeze Time-Series, Joint Torque Traces |
| **Phase 7–8 (Full System)** | Cross-Sensor Failover Latency (ms), Peak RAM on 32 GB Laptop, Cold-Boot Time of Portable Folder | Multi-Track Kill-Switch Recovery Timeline, Stacked End-to-End Latency Bar, 15-Min RAM/CPU Stability Plot, Full PnC Benchmark Table |

### **Topic 9.3: 5-Minute Live Interview & Robotics Society Demo Script**

Practice this exact choreography so your live presentation flows effortlessly—and keep a pre-recorded backup video of the exact same sequence inside docs/backup\_demo.mp4 in case an auditorium projector or mic cable glitches:

> 1. **Minute 0:00–0:45 — The Hook & Single-Folder Launch:** Double-click CHIMERA.exe from a standalone folder (zero terminal setup). Explain the core thesis: *"Standard sensors doing jobs they weren't built for, unified by a calibrated System 1 referee and a real 166k-neuron fruit fly brain."*  
> 2. **Minute 0:45–1:45 — Verified Command & The "Impostor Handover":** Type WALK and TURN\_LEFT on your laptop—show your Typist Cosine Distance staying green while NeuroMechFly smoothly navigates the arena. Invite a judge or interviewer to type WALK on the exact same keyboard. Watch the distance meter spike red, Laya's operator\_verified probability plunge, and the 3D fly slam instantly into **Bio-Freeze Lockout**.  
> 3. **Minute 1:45–2:45 — Hardware Kill-Switch Cross-Sensor Recovery:** Re-verify yourself, then dramatically flip the **Internal Mic Kill-Switch OFF**. Immediately mouth FORAGE and RIGHT silently toward the webcam—show Laya shifting winning\_channel to SILENT\_LIPS within 250 ms while the fly keeps moving smoothly. Then flip the **Webcam Kill-Switch OFF** and demonstrate recovery via restored passive-headphone audio (or acoustic typing).  
> 4. **Minute 2:45–3:45 — Noise Slider, Abstention & Privacy Shield:** Drag the **Room Noise Slider** up to 75% and show Laya choosing ABSTAIN instead of driving the fly into a wall (point to your calibrated ECE curve). Toggle the **Defensive Privacy Shield ON** to show unauthorized acoustic keystroke recovery collapsing in real time.  
> 5. **Minute 3:45–4:30 — Connectome Ablation & Engineering Rigor:** Toggle the SNN backend between **Real *Drosophila* Connectome** and **Shuffled Graph** under 30% injected spike dropout, highlighting your survival curve and explaining how you trained everything on rotated free Kaggle/Colab GPUs with resumable full-state checkpoints and deployed locally via ONNX within 10 GB of RAM.  
> 6. **Minute 4:30–5:00 — Hard Technical Q\&A Cheat-Sheet (Pre-Prepared Answers):**  
   * *Q: Why not just use GPT-4o or a multimodal LLM as the router?* → Cite latency (\~140 ms local deterministic ONNX vs. multi-second API jitter), zero-hallucination typed outputs, and calibrated ECE (under 0.08 after temperature scaling).  
   * *Q: Why a fruit fly connectome instead of a standard RL policy?* → Emphasize biological sparsity, native alignment with NeuroMechFly's Brain-to-VNC interface, backprop-free mushroom-body dopamine plasticity, and your quantitative Real vs. Shuffled ablation proof.  
   * *Q: Isn't an acoustic keylogger / speaker-mic exploit risky?* → Frame strictly as cross-modal resilience and defensive auditing, pointing straight to your **Acoustic Privacy Shield**, **Continuous Typist Authentication**, and **Instant ALSA Revert Protocol**.

## **Interactive Cross-Sensor Kill-Switch & Recovery Simulator**

Test the Phase 7 failover logic below—toggle any combination of hardware kill-switches or drag ambient room noise upward to inspect how Laya dynamically reroutes surviving sensors to keep NeuroMechFly operating safely:  
**\[END OF FULL SYLLABUS DRAFT — PHASES 0 TO 9 COMPLETE\]**