# CODA access and first real-data run

## Verified access route (2026-11-11)

The user-provided Gabrielle work folder and CODA data folder were read successfully. Gabrielle's `data/manifest.csv`, `splits.csv`, `participants.csv` and `qc.csv` were read into the **local** working environment. From CODA, only the solicited audio inventory, solicited metadata and 12 selected WAVs were fetched for a local signal-path pilot. No files were created or uploaded in either shared Drive folder. The fetched WAVs matched the source MD5 inventory; no full CODA audio download was needed.

The official [CODA post-challenge page](https://www.synapse.org/Synapse:syn31472953/wiki/622540) describes a separate Synapse account/data-use access route. Review the team's terms for the shared copy and use an approved research environment for any larger run. No credentials are embedded in this code. The project's team repo invitation and final model-training location have not been verified here.

Do not share passwords or tokens in chat or commit them to the repository. Keep raw WAVs and clinical metadata out of the code package and public repository.

### Optional IDU draft for the authorized requestor to review

> We plan to use the accessible CODA TB DREAM Challenge solicited cough recordings and linked de-identified clinical metadata for a retrospective research project on the robustness of cough-based tuberculosis triage models to simulated recording variation. Our main analysis will use the microbiologic reference standard, excluding indeterminate labels from the binary analysis. We will create participant-disjoint development and held-out-country test partitions within the accessible training data. We will compare the same participants and cough recordings across an all-clean training baseline and a phone-augmentation training arm. In the latter, approximately 30% of training participants will retain unmodified recordings and the others will receive reproducible, synthetic microphone, noise, gain, bandwidth, and compression perturbations. We will compare clean and simulated held-out conditions at the participant level, and examine performance by country. This is methodological validation, not clinical diagnosis or a claim of real-device generalization. We will not attempt to re-identify or contact participants. We will keep data in an access-controlled research environment, share only aggregate results and code that contains no participant audio, and acknowledge the data contributors as required.

The group should verify this wording against the current approved research scope and institutional data-handling requirements before submission. It is a draft, not a submitted request or accepted agreement.

## Server-side first run, without the whole database

1. Use Gabrielle's frozen `manifest.csv` directly: `participant` (not `participant_id`), `clip_path`, `country`, `tb_label`, and `split` are supported. It has `train`, `val`, `test_in`, `test_country` with Madagascar held out, and a separate `usable` flag. There is no `site` column. Confirm her precise reference-standard label definition before writing a clinical interpretation.
2. Audit the full manifest (`--heldout-country MG`) and create a deterministic **metadata-only** pilot with `sample --usable-only`. The local 12-WAV Uganda pilot validates code, but further cross-country audio may require a complete read-only mount or bulk export because the current Drive listing returned only its first 1,000 WAVs per call.
3. Fetch or mount only selected WAVs; `qc` flags but never silently drops. Check the original and transformed audio and scalar QC summaries within the approved environment. Resolve label/country balance before any exclusions.
4. Run `plan` on the **full manifest**, not the pilot. The 2026-11-11 result was 198 clean / 456 simulated train participants with clips. Save this plan and `phone_profiles.json` hash with the experiment. Keep ordinary val and both test partitions clean; use separate held-out profiles for the paired stress conditions.
5. Integrate with Yuchen's common features and compare an all-clean baseline with the 30/70 augmentation arm on the same people and coughs. Run fixed paired `test_in` and `test_country` stress separately at participant level. Choose thresholds on validation only. This full model evaluation has **not** yet been performed.

No code in this package downloads from Google Drive or Synapse automatically; it reads paths supplied on a local filesystem or read-only mount. No credentials or patient files are embedded in the code.
