# Phone distortion simulation: team handoff

## Why and what is simulated

CODA solicited coughs were already recorded on smartphones. The question is whether a TB cough model trained on these recordings remains stable if a later recording has a different microphone response, room/path acoustics, background noise, level, bandwidth, or transmission codec. Our virtual profiles perturb existing recordings to **stress-test sensitivity to plausible synthetic changes**. They do not recreate a named phone or prove generalization to new physical devices.

After the **shared** mono/16 kHz/0.5 s preparation, the simulated recording is roughly

\[
y = \operatorname{codec}\!\left(\operatorname{resample/clip}\!\left(g\,[h * (\operatorname{EQ/bandpass}(x)) + n]\right)\right).
\]

Here `h` is a short, synthetic impulse response; `n` is white or pink noise set by a sampled SNR; `g` changes level. The optional 8 kHz round-trip or μ-law/Opus codec represents a narrower-band transmission case. Those are **additional** effects, not claims about CODA's original WAV encoding. We preserve the cough onset and length, and do not peak-normalize each transformed clip afterward.

## Experiment design

1. Freeze Gabrielle's participant split first: `train`, `val`, `test_in`, and Madagascar `test_country`. Avoid participant leakage. Her current manifest has no site column, so allocation uses country and TB label rather than invented site IDs.
2. Freeze the phone plan **once** on the full training manifest. The current seed assigns 198/654 training participants with clips (30.3%) to `clean` and 456 to `phone_sim`. All coughs from a clean participant remain free of **extra** distortion at every epoch, but use the same canonical waveform preparation as the rest. All participants remain clean in the all-clean baseline.
3. Draw one of three **training** virtual-phone families for a simulated participant in each epoch; noise/level vary by clip and epoch. Selection does not use the TB label or country. Log the profile and seed.
4. Keep validation and ordinary tests unmodified. For each selected frozen test clip, separately produce two **held-out** distortions to compare with its own clean version. Run `test_in` and `test_country` separately, aggregate predictions and uncertainty by participant, and choose any operating threshold on validation only.
5. Use Yuchen's single shared feature function after this waveform step. Compare the all-clean training baseline and 30/70 augmented training arm on the same participants and identical clean/paired test examples. If accuracy changes, attribute only the tested synthetic shift; actual hardware validation requires paired recordings from measured phones.

## Evidence and remaining work (2026-11-11)

The two supplied shared folders were readable without writing to them. Gabrielle's manifest and CODA audio inventory matched for 9,768 solicited clips. A local 12-WAV Uganda pilot passed source MD5 checks and QC. Four `clean` train examples were sample-for-sample unchanged after common preprocessing; four simulated train examples exercised the three training profiles. Two `test_in` examples generated four held-out stress WAVs, all 16 kHz and 0.5 s. This checks the signal-processing path, **not** TB classification. Full Madagascar audio stress and model comparisons remain for the approved training environment. The local Drive listing exposed only its first 1,000 WAVs in one call, all Uganda; a complete read-only mount or export is needed for country-heldout waveform work.

The team should review the clinical TB label definition, Gabrielle's `usable` flag policy, the training mount, and the final feature interface before freezing the November 15 handoff. Raw audio, per-participant manifests, and per-clip outputs stay in the local approved environment and must not be copied into either shared Drive folder or the repository.
