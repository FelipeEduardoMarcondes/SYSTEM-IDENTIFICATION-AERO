# Presentation Script (English) — Neural Network Approximation of NMPC on Embedded Hardware

**Estimated total time:** ~8 min 05 s  ·  16 slides (streamlined project & results version)

> O mesmo roteiro também está salvo nas **anotações do apresentador (Notes)** de cada slide em `Apresentacao_TCC_Final_EN.pptx`.

---

## Slide 1 — Neural Network Approximation of NMPC on Embedded Hardware  *(~15 s)*

Hello everyone. I'm Felipe Eduardo Marcondes, and today I'm presenting my Computer Engineering thesis from PUCPR: Neural Network Approximation of NMPC on Embedded Hardware — Experimental Validation, advised by Professor Helon Ayala.

---

## Slide 2 — Context and Motivation  *(~30 s)*

Drones and VTOL platforms are growing fast in logistics, precision agriculture, and monitoring, but they are hard to control: their dynamics are nonlinear, with wind gusts and actuator saturation.

To study this safely in the lab, we use an aeropendulum — a one-degree-of-freedom rod with a ducted fan at its tip that reproduces a VTOL rotor. The key constraint is timing: it needs a 100-hertz control loop, meaning one action every 10 milliseconds, on a cheap microcontroller.

---

## Slide 3 — The Problem: NMPC Is Optimal, but Too Slow  *(~35 s)*

Nonlinear Model Predictive Control — NMPC — is ideal for this: it anticipates the future and respects actuator limits. The catch is that it solves a nonlinear optimization problem at every step.

This plot shows the IPOPT solver running on a desktop PC: 90 to 120 milliseconds per step, with peaks up to 458 milliseconds — 10 to 45 times slower than the 10-millisecond red deadline. On a microcontroller, that's completely infeasible.

So the central question of this project is: can we bring the intelligence of an NMPC to a low-cost microcontroller, running in real time?

---

## Slide 4 — Solution Architecture  *(~40 s)*

Our solution splits into two phases.

Offline, on a PC: we run closed-loop PID experiments on the testbed, identify a compact 10-term NARX model, use it inside an optimal NMPC to generate 18,700 state-action pairs, train a multilayer perceptron in PyTorch by imitation learning, and export it to C.

In real time, on an STM32 at 100 hertz: the microcontroller receives the reference with a 1-second preview, reads the angle from the IMU, runs the neural network plus a small residual integrator in about 2 milliseconds, and drives the motor via PWM.

---

## Slide 5 — Experimental Testbed (Hardware)  *(~25 s)*

Here is the hardware testbed. The mechanical structure — adapted from Lima et al. — has an aluminum shaft on a bearing covering 0 to 120 degrees.

It's driven by a 50-millimeter EDF thruster and brushless motor, sensed by an ICM-20948 IMU over I-squared-C at 400 kilohertz, and controlled by an STM32 Nucleo-F446RE — a low-cost Cortex-M4 at 180 megahertz whose hardware floating-point unit makes real-time inference possible.

---

## Slide 6 — Stage 1 - PID and NARX Model Identification  *(~30 s)*

In Stage 1, since the aeropendulum is underdamped in open loop, we first tuned a classical PID to stabilize it and serve as our baseline, then collected 24 closed-loop experiments covering 0 to 120 degrees.

From those datasets, the FROLS algorithm pruned 496 polynomial candidates down to just 10 terms. On unseen step validation data in free-run simulation — shown on the right — the model achieves an R-squared of 0.94 and a 74.7% FIT.

---

## Slide 7 — Stage 2 - From NMPC to Neural Network  *(~35 s)*

In Stage 2, we built an offline NMPC around the NARX model with a 1.5-second horizon and actuator constraints, and ran it over a 187-second trajectory to collect 18,700 optimal samples.

Each network input has 130 values: 15 past angles, 15 past commands, and 100 future reference points — a 1-second preview so the controller can act ahead of the rod's inertia. A compact MLP with two hidden layers of 128 neurons — 33,409 parameters — reproduces the NMPC with R-squared of 0.999 across training, validation, and test sets.

---

## Slide 8 — Stage 3 - Real-Time Firmware and Hybrid Controller  *(~35 s)*

In Stage 3, we deployed the network in real-time C firmware. Every 10 milliseconds, a timer triggers non-blocking IMU reads over DMA, runs a complementary filter, executes the MLP in 2.08 milliseconds — leaving nearly 80% CPU headroom with sub-microsecond jitter — and updates the PWM.

To handle friction and model mismatch on the physical bench, we added a low-authority residual integrator saturated at plus or minus 10%, so the neural network keeps at least 90% of the control authority. Start-up and shutdown stay under PID for safety, switching smoothly to the network at 5 seconds.

---

## Slide 9 — System Demonstration  *(~50 s)*

[PLAY THE TESTBED AND GRAPH VIDEOS]

Here is the hybrid neural controller running live on the STM32. During the first 5 seconds, the PID lifts the rod smoothly to 45 degrees. At 5 seconds, the neural network takes over seamlessly with no jolt.

It then tracks a multisine, a fast chirp, and step changes. Notice how tightly the red curve follows the dashed reference, and how the thruster reacts slightly before each change thanks to the 1-second preview compensating for inertia.

---

## Slide 10 — Demonstration - Disturbance Rejection on the Testbed  *(~20 s)*

We also tested manual disturbances while regulating at 60 degrees. Pushing the rod down by up to 17 degrees triggers a crisp thrust boost; pushing it up by 15 degrees cuts throttle and lets gravity help.

In every case, the controller recovers within 1 to 1.8 seconds with no sustained oscillations and virtually zero steady-state error.

---

## Slide 11 — Result 1 - Sim-to-Real Gap and Hybrid Controller  *(~40 s)*

Now for the quantitative results. We validated in three stages: Python simulation, STM32 software-in-the-loop — matching Python with correlation above 0.998 — and the physical testbed over 10 repetitions.

Moving to the real bench with the pure neural network revealed a sim-to-real gap: static friction and gain mismatch caused a steady-state bias of 2.1 to 2.7 degrees, visible as the blue curve sitting above the reference.

Adding the residual integrator — the red curve — cut steady-state bias by up to 98%, down to 0.05 degrees, and reduced RMSE on the smooth sinusoid by 49%, from 3.55 down to 1.80 degrees.

---

## Slide 12 — Result 2 - Neural Network × PID on the Real Testbed  *(~40 s)*

Next, we ran mirrored experiments comparing the neural controller directly against the classical PID on the physical testbed.

On this 60-degree chirp with plus or minus 50 degrees of amplitude, the dotted blue PID lags badly and overshoots the peaks, while the red neural network stays locked onto both phase and amplitude — cutting RMSE from 26.02 down to 4.82 degrees.

Across all four fast test signals, the neural controller reduced RMSE by 69 to 82%, driven by its 1-second preview and the nonlinear dynamics learned from the NMPC.

---

## Slide 13 — Result 3 - Performance on the Microcontroller  *(~30 s)*

Finally, computational performance on the STM32. Without compiler optimization, inference takes 10.07 milliseconds and misses the deadline. Turning on -Os drops it to 2.08 milliseconds — 4.8 times faster — and ST's X-CUBE-AI reaches 1.69 milliseconds.

With high weight compression, weight Flash shrinks by 86.4% — from 130.5 down to 17.75 kibibytes — cutting total firmware Flash by 61.8%. Bottom line: we replaced a 90-to-458-millisecond PC solver with a deterministic 2-millisecond controller on a microcontroller.

---

## Slide 14 — Conclusion  *(~30 s)*

To answer our central question: yes, it is possible. Every goal was validated experimentally — a 10-term NARX model, an optimal NMPC dataset, deterministic 2-millisecond embedded inference at 100 hertz, 69 to 82% lower RMSE than PID, and near-zero bias with the hybrid design.

The key takeaway is combining data-driven control with classic engineering: staged validation isolates bugs, and a small residual integrator closes the sim-to-real gap without sacrificing predictive performance.

---

## Slide 15 — Limitations and Future Work  *(~20 s)*

Current limitations are that the plant has a single degree of freedom, identification relies on a stabilizing PID, and the pure network needs the residual integrator for static mismatches.

As next steps, we aim to extend this to 2-DOF and free-flying VTOL vehicles, apply INT8 quantization for microcontrollers without an FPU, add formal Lipschitz stability guarantees, and use DAgger to reduce imitation drift.

---

## Slide 16 — Thank You  *(~10 s)*

Thank you to PUCPR, my advisor Professor Helon Ayala, and everyone who supported this work. Thank you for your time — I'd be happy to answer any questions.

---

## Pronunciation tips (dicas de pronúncia)

| Term | Say it like |
|---|---|
| NMPC | “en-em-pee-see” |
| NARX | “narks” |
| FROLS | “frolls” |
| MLP | “em-el-pee” |
| PID | “pee-eye-dee” |
| VTOL | “vee-tol” |
| UAV | “you-ay-vee” |
| IMU | “eye-em-you” |
| ESC | “ee-es-see” |
| EDF | “ee-dee-ef” |
| DMA | “dee-em-ay” |
| FPU | “ef-pee-you” |
| I²C | “eye-squared-see” |
| CasADi | “KAH-sah-dee” |
| IPOPT | “eye-pee-opt” |
| PyTorch | “pie-torch” |
| STM32 | “es-tee-em thirty-two” |
| R² | “R-squared” |
| RMSE | “R-M-S-E” |
| DAgger | “dagger” |
| Lipschitz | “LIP-shits” |
| aeropendulum | “air-oh-PEN-dyoo-lum” |
| sinusoid | “SY-nuh-soyd” |
| kibibytes | “KIB-ee-bites” |
| -O0 / -Os | “dash O zero / dash O S” |
