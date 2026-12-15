# Joint refinement selection with a prefix measurement

The same KN41 fit can help or harm perceptual fidelity. The experiment reuses the three complete captures per operating point described in KN41.md. It either keeps the original AA12 bytes or sends KAV1 containing the exact AA12 bytes plus the joint KAN model and all shared words. One mode bit in the 32 byte header identifies the RGB readout. The same vector still determines waveform and RGB corrections.

## Decision and its limits

The encoder compares the two corrections with the original on the first two thirds of each title. It maximizes the smaller of the VMAF and NEG gains. Ties favor preserved contrast. Both gains must be positive, signed PCM squared error on the same observations must not increase and total added bytes must be at most two percent of the actual base length. The overhead cap is an experimental choice. If a test fails the original file is used. Invalid measurement inputs fail the run.

This is an expensive offline encoder experiment on reused titles. Model fitting, candidate generation and metric evaluation require access to the source. The last third did not supply decision scores, although the model search used the source for each frame and metric features can span a frame boundary. This is neither an unseen title evaluation nor a causal live update. The fixed AA12 checkpoint and complete reference hashes are in the control evidence. There is no new base encode or new VMAF run. The score transfer uses exact recovery of the component bytes, mode and previously scored reconstructions. The metrics are means over four complete native titles, except audio means use three. The suffix columns measure the final third separately.

```text
target	used	actual	extra	base_V	base_NEG	d_V	d_NEG	d_RGB	d_APSNR	suffix_d_V	suffix_d_NEG
100	2	230.686224	0.609600	5.024258	4.345657	+0.607346	+0.303873	+0.481740	+0.005696	+0.600448	+0.362654
250	1	326.249275	0.290400	6.460411	5.804423	+0.000182	+0.001016	+0.067007	+0.000000	-0.000276	+0.001409
3000	2	3001.234673	0.667200	17.775885	13.642116	+0.004852	+0.004122	+0.042742	+1.277660	-0.003336	-0.004261
10000	1	10010.959071	0.319200	32.390849	27.974054	+0.050564	+0.133532	+0.199452	+0.070364	-0.015173	+0.092929
```

At 100 two streams were changed. The 4K stream at 615.9528 kbps gained 2.117819 VMAF and 1.019097 NEG. Big Buck Bunny at 101.3096 kbps gained 0.311566 VMAF and 0.196396 NEG. The other two were copied unchanged. Excluding the 4K overshoot reduces the mean gains at this target to 0.104 and 0.065. At 250 the full title result is effectively flat. The suffix lost VMAF at 250, 3000 and 10000 and lost NEG at 3000. This is exploratory evidence only. There is no matched rate or production speed claim.

## Replay

Use a fresh output directory. Extract the checkpoint as ../delivery beside a clean checkout. Validate SHA256SUMS first, since the analysis consumes the saved model and score files together.

```bash
set -euo pipefail
export WAVE_DIR="$PWD/../delivery/evidence/control"
export JOINT_DIR="$PWD/../delivery/logs567/models"
export KN_TRIALS="$PWD/../delivery/logs567"
export MEDIA="$PWD/../delivery/native"
make -s test-kn-choice test-kn-archive MEDIA="$MEDIA"
make -s select-kn MEDIA="$MEDIA" KN_SELECTED=build/selected
cat build/selected/summary.tsv
```

For each selected file compare the first four bytes with KAV1. For KAV1 run build/kn_archive with base, model and mode to recover the components. For ac set JOINT_KEEP_AC=1 and for full unset the variable. Follow KN41.md for the decoding commands. An unmodified AA12 file uses only the standard decoder. The research envelope is little endian and validates metadata, bounds and duration. It does not authenticate the two components or replace their decoders' checks. Use a trusted manifest. No changes to the deployed codec, site or WASM.
