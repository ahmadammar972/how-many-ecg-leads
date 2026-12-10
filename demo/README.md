# Demo: the wearable patch and phone app

This is the device case study from Section V of the paper.

## Setup

- **Patch prototype:** a TI ADS1298 analog front end and a TI CC1352P1 BLE 5 microcontroller.
- **Modes:** the patch streams 250 samples/s in one-lead (II), three-lead (I, II, V1) and twelve-lead modes.
- **App:** an Android app (Flutter) receives the stream, derives the remaining limb leads, and runs the rule-based reader live on a Samsung Galaxy S21 FE.

## Screenshots

| File | What it shows |
|---|---|
| [`fig6_patch_simulator.png`](fig6_patch_simulator.png) | Live recordings of an ECG patient simulator set to normal sinus rhythm at 70 bpm, in each mode (online Fig. S6) |
| [`fig7_ptbxl_playback.png`](fig7_ptbxl_playback.png) | PTB-XL records loaded into the app as labeled database files, with the reader's output (online Fig. S2) |

## Results

- **One- and three-lead modes:** every sample arrived, every R–R interval was exactly 856 ms, and the reader called the simulator normal.
- **Twelve-lead mode:** about 13% of the samples were lost in whole BLE packets. Splicing over the gaps widened the QRS and made the rhythm look irregular, so the reader reported an abnormal ECG.

Replaying the same packet-loss rate on PTB-XL lowered the reader's AUC on every lead set (`../reader/`). The failure therefore comes from the link design, not from the number of leads.
