# Adaptive Audio-visual Autoencoder (AAA)

[![Version](https://img.shields.io/badge/version-v0.5.0--AAA12-blue)](VERSION)
[![License](https://img.shields.io/badge/license-BSD--4--Clause-lightgrey)](LICENSE)
[![Languages](https://img.shields.io/badge/languages-MLIR%20%7C%20LLVM%20IR-orange)](src/)
[![WASM SIMD128](https://img.shields.io/badge/WASM%20SIMD128-27%20KB-brightgreen)](site/aaa_decoder.wasm)
[![Live Demo](https://img.shields.io/badge/live%20demo-miolini.github.io%2Faaa-teal)](https://miolini.github.io/aaa/)

**Native research branch.** The current experiment uses RGB and learned spline edges in analysis, joint coding, temporal prediction and synthesis. Browser work is paused. The deployed demo and its checked in decoder remain at AA10. Use the native executable for AA12 streams. The experimental files use a different pixel layout and packet semantics.

**100 kbps refinement.** [M100](M100.md) now refines the existing pose bytes in six silent native test clips. Sequential coordinate descent raised mean VMAF from 39.65 to 39.81 with no increase in stream size. The search uses full reference scoring offline.

**Current native target.** [W100](W100.md) learns extra spline responses under a single 100 kbps stream cap. Across four full native clips the mean scores rose from 33.89 to 35.02 VMAF and from 27.03 to 27.99 NEG at 74.93 kbps on average. Most of the gain came from the 4K chart. These results use reference selection on the development corpus. [J100 and U100](J100.md) and [K10C](K100.md) describe earlier states. The deployed decoder does not read these experiments.

AAA (v12 / `AA12`) is a hierarchical nonlinear joint audiovisual neural codec written exclusively in **MLIR** and **LLVM IR**. Full native-resolution video frames and full native-rate audio frames pass directly through a learned 4,096-parameter (16 KB) multi-scale nonlinear neural autoencoder with SiLU/tanh/sigmoid activations, bidirectional Cross-Modal FiLM, a residual GRU with a bounded output projection, a 3-output learned neural entropy model (`P_psi`) driving a 32-bit Laplacian range coder.

There are **zero** classical lifting wavelets, **zero** DCT/IDCT transforms, **zero** 3x3 CNNs, **zero** block splitting, **zero** video resizing, **zero** audio resampling, **zero** classical EWMA entropy gates, and **zero** C/C++/Rust/Python source files under `src/` or `tests/`.

See [the 1,000 item roadmap](ROADMAP.md) for ranked proposals. Run `make check-roadmap` for the recorded completion count. Each checked ID has acceptance evidence in [PROGRESS.md](PROGRESS.md).

### Native low bitrate results

These measurements compare AA12 at `9c25460` with revised RGB supervision and spline calibration. Both start from the same checkpoint trained on video.mp4. Each full clip has equal weight. Audio PSNR averages the three sources with PCM. All rates include the shared model and the joint payload.

| Target kbps | Measured kbps | Previous VMAF | Current VMAF | Previous NEG | Current NEG | RGB PSNR | Audio PSNR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 100.11 | 11.187 | 11.512 | 7.375 | 7.466 | 12.452 | 27.659 |
| 250 | 250.33 | 11.242 | 11.773 | 8.062 | 8.210 | 14.307 | 28.529 |

At 100 kbps standard VMAF improved on all three 1080p clips and the 4K stream stayed identical. Mean RGB and audio PSNR dropped by 0.068 and 0.110 dB. At 250 kbps the 4K score rose from 11.000 to 12.169, while Bunny fell from 16.208 to 15.986. Mean RGB and audio PSNR gained 0.105 and 0.019 dB. The small gains on NEG and the 10.895 dB audio energy deficit on the 4K clip at 100 kbps limit conclusions about fidelity. Absolute quality remains low. The four development clips were used for tuning. See [the experiment log](PROGRESS.md) for controls and per clip results. The live gallery uses an earlier codec.

## Architecture (`AAA12`)

- **100% Pure MLIR and LLVM IR**: Every kernel, activation, backpropagation pass, Adam optimizer step, entropy model, range coder, thread pool, CLI, and WASM decoder is written strictly in `.mlir` and `.ll`.
- **Freestanding activations** use rational approximations (`tanh_r`, `sigmoid_r`, `silu_r`) without `libm`. Native and WASM synthesis use the same MLIR. WebGPU has a separate shader and may round differently.
- **3-Scale Hierarchical Full-Frame Video + 2-Scale Audio Neural Autoencoder (`src/mlir/neural_av_ae.mlir`)**:
  - **Video Encoder `E^V_theta`**: Full-frame hierarchical residual pyramid at `H/8 x W/8` (6 ch, `6 -> 24 -> 6` + `A->V` FiLM + Residual GRU), `H/4 x W/4` (3 ch, `6 -> 16 -> 3` on zero-mean `q1 - q2` residual), and `H/2 x W/2` (2 ch, `6 -> 16 -> 2` on continuous centered-bilinear `q0 - bilinear(q1)` Nyquist residual).
  - **Continuous Full-Frame Neural STN Latent Warping**: Sub-pixel Gauss-Newton Spatial Transformer Network flow (`@aaa10_stn_estimate_flow` + `@aaa10_stn_warp_scale`) bilinearly warps `S2`, `S1`, and `S0` reference latents across P-frames (4 bytes/frame when active, 0 bytes on static frames).
  - **Video Decoder** uses an 11 input SiLU network with 24 hidden neurons, a continuous spatial skip connection and an optional additive spline layer. Six logits produce three full resolution color channels through a shared spatial component and softsign.
  - **Audio Autoencoder `E^A_theta / D^A_phi`**: Native-rate (`44.1 / 48 kHz`) 2-scale hierarchical 1D neural autoencoder (`N/8` 4 ch with `V->A` FiLM + `N/2` 2 ch -> `6 -> 16 -> 4` + skip).
- **Joint reconstruction training (`src/mlir/nash_adapt.mlir`)**:
  - Training computes video S2, the pooled video summary, conditioned audio S2 and the pooled audio summary on the same frame. Video reconstruction gradients pass through audio FiLM and the audio encoder. The combined gradient returns through the video summary into the coarse video encoder. The trainer replays the sampled video pass to avoid retaining its activations.
  - Quantization uses a straight through estimator. Video gradients use a stride of three latent positions in each direction to approximate the full spatial mean derivative. Recurrent prediction and entropy training use separate objectives. This is an approximation to joint rate and distortion optimization.
  - Matryoshka progressive scale dropout (25% S2-only, 25% S2+S1, 50% S2+S1+S0) with spatial-area-weighted L1 sparsity (`1x : 2x : 4x`) and `1.8x` green head perceptual weighting.
- **3-Output Neural Entropy Model `P_psi` + Range Coder (`src/llvm/bitstream.ll`)**:
  - Causal `8 -> 8 -> SiLU -> 3` MLP predicts `(mu, sigma, occ_prob)` conditioned on spatial neighbors, `scale_id`, neighbor activity, and frame type, replacing classical EWMA occupancy gates.
  - Paired with 1-bit scale/row activity skipping and a 32-bit carry-safe Laplacian range coder.
- **Live WebGPU Compute + Portable MLIR GPU Targets (`src/mlir/gpu_kernels.mlir`, `site/index.html`)**:
  - MLIR `scf.parallel` kernels lower to NVVM/PTX (`sm_80`), ROCDL/AMDGCN (`gfx1100`), and `spirv64`.
  - In the browser, the **27 KiB** freestanding `wasm32 + SIMD128` decoder exports `w[4096]` and decoded 3-scale latents (`z2`, `z1`, `z0`) directly to a live **WGSL WebGPU Compute Shader** that executes `D^V_phi` on the GPU (`WebGPU Compute -> WebGL2 -> WebGL`).

## Pipeline

```text
Full Video Frame (3840x2160 / 1920x1080)  +  Full Audio Frame (44.1 / 48 kHz)
                          \                    /
   E^V_theta (S2 H/8 + S1 H/4 + S0 H/2)   E^A_theta (S2 N/8 + S0 N/2)
                           \                  /
                 Bidirectional Cross-Modal FiLM (V <-> A)
                                    |
          Shared quantized A/V embedding and centered residuals
                                    |
     Residual GRU with bounded projection (S2) + Learned Temporal Recurrence (S1/S0)
                                    |
    3-Output Neural Entropy MLP P_psi (mu, sigma, occ) -> 32-Bit Range Coder
                                    |
                AA12 Bitstream (32B Header + 16 KB Weights + Latents)
                                    |
    D^V_phi (11->24->6+skip, CPU SIMD / WebGPU Compute) + D^A_phi (6->16->4+skip)
```


### RGB input and output

AA12 is a breaking change. The CLI reads and writes planar RGB in FFmpeg `gbrp` order. Each frame contains width × height unsigned bytes of green, then the same number of blue and red bytes. One RGB frame takes exactly three bytes per pixel. AA12 streams require an AA12 decoder. Use commit `3be5201` for AA11 streams and `418469c` for AA10.

```sh
ffmpeg -i source.mp4 -map 0:v -fps_mode passthrough -pix_fmt gbrp -f rawvideo in.gbr
ffplay -f rawvideo -pixel_format gbrp -video_size 1920x1080 -framerate 30 out.gbr
```

The MP4 sources store YUV, so FFmpeg converts once during source decode. The neural encoder reads every RGB sample. Its input projection retains three independent channel means and shares spatial variation across channels. The four green logits also provide a centered spatial component for the blue and red logits. The decoder evaluates softsign separately at every output sample. This sharing limits fine color detail. File adaptation backpropagates RGB reconstruction errors from every channel through these shared logits. The native output uses the same order as the input.

### Learned spline edges

The file encoder adds a residual Kolmogorov Arnold layer from six continuous coarse features to six output logits. Each of the 36 edges has a piecewise linear function with four trainable values at −1, −0.25, 0.25 and 1. The value at zero stays zero. Values outside the grid use the endpoint. The encoder initializes the 144 coefficients to zero and trains them with Adam at half the main learning rate, increasing to three times the main rate for four to fewer than eight nominal bits per coarse feature. The marker at weight 3455 enables the layer. Weights 3456 through 3599 fit inside the existing model header. PCM synthesis adds 24 edges with five knots each at indices 3840 through 3959. The six visual and four audio coarse channels each pass through a residual analysis spline before pooling. These 44 analysis coefficients occupy indices 3400 through 3443.

For sparse inputs with two to fewer than eight nominal bits per coarse visual feature, both visual spline paths use 0.95 for Adam’s first moment coefficient instead of 0.9. The current gradient contributes 0.05. The optimizer omits bias correction, so this also reduces the size of early steps. The effective history is about twenty nonzero updates, roughly the number of supervised frames in a ten second file. The base network, PCM splines and other densities keep the previous optimizer settings.

This is a hybrid KAN architecture. The SiLU networks and recurrent paths remain active. For seekable CBR files the encoder projects reconstruction gradients onto the analysis spline basis at reconstructed coordinates. From two nominal bits up to, but excluding, eight bytes per coarse feature, the RGB projection includes the local slopes of the decoder splines, the SiLU branch and the direct weights, all evaluated before the Adam update. Outside that range the visual encoder retains the earlier direct projection with updated weights. The audio projection still uses direct weights. This straight through approximation omits derivatives of recurrence, rate control and quantization. Updates affect subsequent packets. The full pipeline has no analytic VMAF gradient.

This experiment adapts the [learned edge functions of Liu et al.](https://proceedings.iclr.cc/paper_files/paper/2025/hash/afaed89642ea100935e39d39a4da602c-Abstract-Conference.html) to reconstruction. [KAN based image quantization](https://ieeexplore.ieee.org/document/11085566/) explores a different placement. Neither paper establishes gains for this codec.

### Shared embedding for synchronized video and audio

For each frame with PCM, the encoder pools the six coarse video features over the full frame and four coarse audio features over the corresponding native sample buffer. Two nonlinear layers mix the summaries before rounding. If the pooled summaries are `v` and `a`, the code is

```text
u = v + 0.5 (softsign(Wav a + skip(a)) + Kav(a))
t = a + 0.5 (softsign(Wva u + skip(u)) + Kva(u))
q_initial = round(64 [u, t])
```

The skip maps channels cyclically. The projections reuse the trained FiLM matrices. The current trainer learns them through reconstruction and does not train through this new quantized coupling. The encoder and decoder both invert the coupling on the same ten integers and undo the bounded summary activation. This gives both synthesis paths a shared prediction. The encoder subtracts those predicted means from the coarse features before residual coding. The decoder restores them after temporal prediction. The recurrent state stays centered. Fine spatial and waveform details still require residual features specific to each modality.

Kav and Kva sum learned univariate functions over the inputs, with 24 edges in each direction and five knots per edge. The encoder evaluates the initial vector and both neighboring integers per coordinate in one sequential sweep. It keeps changes that reduce the squared error of all ten means after the actual inverse. Both peers update the coupling splines from the reconstructed vector once per accepted packet to reduce coded magnitude. Rate retries do not commit learning. Each reference resets the 240 coefficients at indices 3600 through 3839, so the decoder needs no transmitted gradient.

AA12 packet flag bit 5 identifies this extension. A single range coder carries the shared vector followed by video and audio detail scales. Only the total length is stored after optional flow. The former audio step field is zero. A single Q12 step controls residuals, with fixed scale factors for layer units (1, 2.2, 4.5 for video and 1/8, 1/4 for audio). The shared vector has fixed precision. There are no reserved audio or video bitrates. Video only packets omit the common vector.

The file controller accounts for the weight header and measures complete packets. When the group can afford one byte per coarse activation but less than a byte per pixel, the controller retains the previous nine probe search and 24% reference target. Outside that range it probes twelve steps. For nonsparse groups outside that range the reference share follows `0.06 + 0.42 / (1 + 12d)`, where `d` is the group budget in bytes per native pixel. The encoder uses the following policy for seekable sparse streams. The density is the nominal joint budget after the header over 150 frames, divided by the coarse visual feature count. Reference shares apply to the entire joint group, using the actual group length for budgeting.

| Nominal bits per feature | Reference interval in frames | Reference share |
| --- | ---: | ---: |
| Below 1 | 150 | 8% |
| 1 to below 2 | 150 | 9.5% |
| 2 to below 4 | 50 | 24% |
| 4 to below 8 with a low cost trial | 30 | 40% |
| 4 to below 8 otherwise | 150 | 5.5% |

In the last two cases the encoder measures the complete first reference packet at unit quantizer step. If it fits within one quarter of the nominal 150 frame budget it uses the shorter interval for this file. This trial is discarded before updating the coupled KAN state. For a known duration, an unusually large predicted packet that would exhaust the remaining budget can be retried at coarser steps if the spatial transformer has left the reference intact. It recalculates the sustainable total cost over the remaining frames. This targets an average rate and allows bursts. The network encoder uses the same joint representation with its existing client feedback loop.

AA12 uses packet flag bit 6 on reference frames. The coarse residual coder predicts repetition, zero, sign and magnitude decisions with online binary neurons. Both ends update the same fixed point probabilities from previously coded symbols. The sparse reference target is 8% of the group budget. All modalities still share one packet budget.

### Shared temporal KAN

Bit 7 marks causal prediction of the ten coupled symbols. The previous reconstructed vector drives 100 spline edges. Every coordinate can influence every prediction. Each edge has nine linearly interpolated knots with constant tails. The residual branch starts at zero around an identity skip. The sender codes the difference between the current vector and the rounded prediction, and the receiver adds the prediction back. Both update the two active knots per edge using the clipped prediction error and a learning rate of 1/32. A retry discards tentative updates. A reference packet sends the absolute joint vector and resets the knots. These 900 learned coefficients are local state and cost no model bytes in the stream.

This predictor is lossless on the quantized vector. It can change reconstruction by changing the bits available to rate control. Quantization precision and spline learning are separate experimental variables. The 64 level scale was selected for audio quality on the two stereo clips. See PROGRESS.md for the comparison with learning disabled.

### Adapting the model to sparse packets

For CBR files the encoder centers the coarse features on the first full frame. When the nominal 150 frame budget after overhead is smaller than one byte per coarse activation, the encoder differentiates mean green through the decoder skip path and SiLU layer at the centered origin. It aligns one coarse neuron with this gradient by applying a Householder reflection to the encoder output weights and biases and both decoder input paths. This is a linear reparameterization of the trained network. It preserves those paths before quantization. Quantization, recurrent prediction and cross modal conditioning depend on the feature coordinates, so the reconstructed output can change. Denser streams retain the original orientation.

At every rate the encoder decodes the first CBR packet locally and takes one gradient step on the six final video biases. It uses every native G, B and R sample, differentiates through the softsign output, and treats rounding as having unit derivative. The four green outputs share the same update. These biases affect only synthesis, so the original packet and the existing model header suffice. The decoder format and the joint packet budget are unchanged.

For seekable CBR files the encoder also adapts the model to the clip. When it knows the source length and can rewind the PCM file, it first runs the neural audio encoder with neutral visual conditioning. It accumulates within frame variation for each coarse output, centers the most responsive output at its response to silence and scales it toward a standard deviation of 0.35. Gain is bounded between 1 and 64. The corresponding decoder input weights receive the reciprocal gain. This changes the coordinates presented to the joint quantizer. It introduces no separate audio rate or audio quantizer.

After rate control accepts a packet, the encoder restores the joint origin and trains the audio synthesis head on the quantized features and original PCM. Every real sample contributes, including the final partial buffer. Padding contributes no gradient. Audio adapts 92 base synthesis parameters, 120 synthesis knots and 20 analysis knots.

Every fifteenth frame starting at index 7, the encoder trains 504 base video synthesis parameters and 144 spline coefficients against the complete native G, B and R planes. It differentiates through softsign, the output layer, the rational SiLU activation and the hidden layer. The direct path uses the same subpixel coordinates as synthesis. The encoder averages each gradient over the full frame and applies the existing Adam update to weights 704 through 1207.

Let d be the nominal joint packet budget in bytes for 150 frames after header overhead, divided by the number of coarse visual activations in one frame. When d is below 0.125, the budget provides less than one bit per coarse activation and the learning rate is 0.016. Otherwise it is 0.008 / max(1, d). When d is below one, the encoder ties the four green outputs after each update by averaging the corresponding output weights, biases and direct path weights. Each output retains its own spatial coordinates. This operation acts on network parameters before transmission. For denser streams the four outputs keep separate parameters. The optimizer keeps its moments across the clip and never updates the recurrent predictor. Analysis updates can change future packet bytes.

Before the first bias update, the CBR file encoder scales the 144 weights from the hidden layer to the outputs and the 66 direct path weights. For d below one it starts at 1/16 of their trained values, except when the budget provides at least one but fewer than two bits per activation. In this range it uses 1/64 to limit the response to large quantized activations. For d of one or more, the initial gain is 1 + 0.5/d through four bytes per activation, stays at 1.125 through eight bytes and then decays as 1 + 1/d. These settings were selected empirically on the gallery corpus. The initial biases and hidden layer stay intact. The optimizer then fits the base parameters and the spline edges.

On each supervised frame, the encoder computes the mean μ of each full native RGB plane. For normalized sample t, the loss target is `t + g × (t − μ)`. This preserves the mean of the targets and increases their contrast. The floating point targets can exceed the decoder output range. Source pixels and evaluation references remain unchanged. The same loss drives synthesis updates and the surrogate gradients for the analysis splines. No frame statistics are sent. The gains were tuned on this corpus using the existing density ranges. With d in nominal bytes per coarse feature, g is 0.5 below 0.125, zero from 0.125 to below 0.25, 1.25 from 0.25 to below 0.5, 0.625 from 0.5 to below 1, and 0.5 thereafter.

The video training loss for prediction error e against this target is `0.5 e² + w sqrt(e² + 1/256)`. The Charbonnier term gives smaller errors more influence relative to large outliers while retaining the quadratic penalty. Its weight is zero for d below 0.25, 0.125 for d from 0.25 up to 1, and 0.5 for d of 1 or more. With fewer than two nominal bits per coarse activation the quadratic loss alone preserved more detail in the 4K trials. VMAF is measured independently after decoding. It is not a differentiable training objective here.

For seekable CBR files with PCM, the encoder also tracks the running mean of those 648 fitted weights after each visual update. At file close it applies `final + gain × (final − mean)` to the 504 base parameters and 144 KAN knots. Below two nominal bits per coarse feature the gains are 0.375 for base weights and 2 for knots. Otherwise both gains are 0.75. The mean costs 2592 bytes of temporary encoder memory and adds no stream bytes.

The encoder then adjusts the odd part of each of the 36 learned RGB splines. At each pair of opposite knots it keeps the pair mean and scales the difference by 6 from one to fewer than two bits per feature, 0.5 from two to fewer than four bits, and 1.75 from four to fewer than eight bits. Other densities keep the difference unchanged. This preserves the zero anchor and even component of each curve. The factors were selected empirically on the development corpus. The extrapolated parameters are used only at file close, preserving the packet decisions and audio synthesis. Video only trials lost VMAF at both low rates and retain the previous finalization rule.

After this step the file encoder adjusts the four learned green outputs to increase contrast around the response to a zero latent. It scales the hidden and direct output weights by g = 1 + 0.25 / max(1, d). For each hidden output row W it adds (1 − g) W SiLU(b) to the corresponding output bias, using the hidden bias b and the same rational SiLU as the decoder. This preserves the preactivation at a zero input. It does not guarantee that average brightness is unchanged. This is a fixed calibration rule on the trained model. This calibration leaves the two color base logits unchanged.

The encoder writes the final parameters into the existing 16 KiB model header when it closes the file. Playback therefore uses information from across the clip, including later frames. This adds an audio analysis pass and requires finalization before playback. The live network path does not perform this file adaptation.

### Reproducible native experiments

Run the following commands after preparing the full corpus and the 16 KiB starting checkpoint. The example assumes the checkpoint is in build/low/build. Choose an unused output directory for each run. Use the same starting weights for both sides of a comparison.

~~~sh
make native-test test-measurements
make test-sources
make test-evaluation GALLERY_WEIGHTS=build/low/build/aaa10_weights.bin
make experiment EXPERIMENT_DIR=build/trial EXPERIMENT_RATES="100 250 3000 10000" EXPERIMENT_CLIPS="video sample-10s Big_Buck_Bunny_1080_10s_5MB sample-10s-2160p" GALLERY_WEIGHTS=build/low/build/aaa10_weights.bin
make quality-audit audio-audit quality-curve GALLERY=build/trial
make source-rates test-packets GALLERY=build/trial
make compare-quality GALLERY=build/trial BASELINE=build/control
make test-paired GALLERY=build/trial BASELINE=build/control
~~~

The last command requires a previous run in build/control. Each evaluation uses an exclusive directory lock. Preflight checks the checkpoint length, source names, unique rate and clip pairs and the exact reference sizes. The fixed corpus includes 303 RGB frames and 1,802,104 PCM bytes for sample-10s. The summary is replaced only when all requests finish. Logs and individual outputs are written as each row runs. After an interruption, check those files before reusing the directory. Inspect failed FFmpeg logs with the .metrics suffix. Build failures propagate through lowering pipelines and linking. The clean target preserves build/resume-git when present.

The results.tsv columns identify the source, target and measured total kbps, native frame count, standard VMAF, NEG, aggregate and per channel RGB PSNR, RGB SSIM, encoder and decoder FPS and CPU percentages, joint waveform PSNR, two channel scores and checkpoint SHA256. Measured rate includes the header and uses the corpus clock of 30 frames per second. Audio PSNR uses a peak of 32767 and averages squared errors over all signed 16 bit samples before taking the logarithm. Exact matches produce infinity, absent channels produce NA. PCM is compared at the original rate and channel count. Runtime includes pipeline backpressure and concurrent loads. The three client test compares complete RGB byte counts and SHA256 digests of the first two clients and compares their PCM directly. It streams all RGB through pipes.

The .json files hold both VMAF models for every frame. The .psnr and .ssim files retain native RGB measurements. The audit checks order, sample counts, both named scores, finite values, pooled means, weight identity and stream rate. It writes diagnostics.tsv with the mean of the lowest ceiling of 10% of frames, zero fraction, longest run below 10 VMAF, standard minus NEG, population standard deviation of SSIM, percentage occupied by the 16 KiB model, and target error in basis points. The curve.tsv table averages clips equally and excludes absent PCM from audio means. For standard VMAF and NEG it identifies a competing target when a lower measured bitrate achieves an equal or better score. Inspect the raw scores to interpret ties.

The audio audit produces audio.tsv for every row with PCM. Sample values are in signed 16 bit units. It measures maximum absolute error, mean decoded minus reference bias, decoded RMS over completely silent reference buffers, decoded to reference energy in dB, the count of samples at either rail, and the largest per channel jump at an actual audio buffer boundary. The peak offset compares the earliest absolute peaks in sample frames. Changes in waveform shape affect this number, so it cannot establish synchronization latency. The last three columns give Pearson correlations between the source and its signed reconstruction error, between the source channels and between the reconstructed channels. Undefined correlations and missing silent regions produce NA.

The comparison writes candidate minus baseline changes to deltas.tsv. Set MIN_VMAF_DELTA, MIN_NEG_DELTA or MIN_AUDIO_DELTA to enforce a minimum change per clip and rate. Zero disallows any drop in that metric. A failed comparison leaves the previous table intact. Missing pairs, incompatible checkpoints, changed audio presence or different frame counts also fail. No quality threshold is imposed by default.

`make paired-quality` uses the same two directories. It writes intervals.tsv with the mean paired change and the 2.5th and 97.5th percentiles of the exact paired bootstrap distribution for each target and metric. It enumerates all ordered samples with replacement of whole clips, 256 resamples for four clips and 27 for three audio tracks. This describes sensitivity to the small development set. It cannot establish performance on unseen sources.

The accompanying matched.tsv compares scores at a common measured rate for each clip and target. It uses the geometric mean of the two measured rates constrained to their shared range. Each score is interpolated linearly in log bitrate, with both endpoint rates listed for inspection. Disjoint ranges return NA. Exact rate matches use observed scores. These are estimates between measured points. The comparison gates and bootstrap use the original observations. Run `make test-paired` to exercise these calculations and rejection paths.

Run `make bd-rate BASELINE=build/base GALLERY=build/trial` for Bjøntegaard delta rate per clip and metric. The resulting bd-rate.tsv uses the measured total stream rate. Negative values mean the trial needs fewer bits at equal quality. Sort each curve by increasing rate and retain only strict quality improvements. The two point counts show how much of each curve remains. The LLVM driver integrates a shape preserving cubic Hermite interpolant of log rate over the shared quality range. Two points give a straight line. It also reports a piecewise linear estimate for sensitivity. Treat large disagreements and very narrow overlap as uncertain. A single surviving point, disjoint ranges or a shared endpoint alone give NA. Duplicate actual rates fail. Run `make test-bd-rate` with the same variables to verify the integration and fixtures.

### Source timing and packet budget

`make source-audit` reads the original MP4 metadata and every video packet timestamp with ffprobe. It validates the fixed corpus dimensions, pixel format and range metadata, track layout, channel count, native frequency, duration, reference lengths and per channel PCM extrema. The extrema are exact for the current signed PCM references and can flag differences in the AAC decode environment. The report in build/source-audit contains sources.tsv with rational durations and pts.tsv in presentation order. This step uses the existing RGB cache. Run `make test-sources` for the corresponding fault tests.

`make source-rates GALLERY=build/trial` writes source-rates.tsv using each original video duration alongside the AA12 clock. The sample-10s source has 303 frames at 30000/1001 fps, lasting 10.1101 seconds. Its 450526 stereo sample frames last about 10.216 seconds. The current 30 fps codec clock shortens the video timeline by 10.1 ms. Every RGB frame and every PCM sample is retained. Clock corrections in this report leave the compressed stream unchanged.

`make packet-audit GALLERY=build/trial` validates packet framing and checksums against the complete native AA12 corpus. The packet-trace.tsv file lists total packet bytes, reset markers, joint quantizer, sample count, silent reference buffers and accumulated byte debt. Positive debt means the encoder has spent more than its target through that frame, amortizing 16416 bytes of header over the stream. In packets.tsv, the reset percentage divides total reset packet bytes by all packet bytes. Packet sizes use nearest rank percentiles. The rolling peak measures 30 consecutive packets, excluding the file header. Unused capacity counts only positive remaining bytes at the end of the clip. The longest saturation run counts consecutive maximum quantizer values. Silence cost includes every joint packet whose original PCM is entirely zero. Clips without PCM report NA for silence.

`make reference-audit GALLERY=build/trial` combines packet traces and independently checked per frame scores. The reference.tsv groups show quality at each reset, the next five frames, frames six through 29 and later frames. Use `make test-packets GALLERY=build/trial` on a complete evaluation to check weighted means against the full scores and exercise malformed inputs.

Run `make native-test` for CPU, GPU lowering, neural and joint packet checks. Run `make experiment GALLERY_WEIGHTS=path/to/checkpoint.bin` for the two complete stereo clips at 100 and 250 kbps. Override `EXPERIMENT_CLIPS`, `EXPERIMENT_RATES` and `EXPERIMENT_DIR` to isolate runs. Logs, streams and decoded PCM go to `build/experiment` by default. Full RGB video passes through a pipe to FFmpeg for RGB PSNR. Only the VMAF inputs are converted to YUV444 after decoding. Use the same evaluation path for the control and candidate.

## Codebase Layout

- [src/mlir/neural_av_ae.mlir](src/mlir/neural_av_ae.mlir): 3-scale video and 2-scale audio neural autoencoders, bidirectional Cross-Modal FiLM, Residual GRU, learned temporal recurrence, and 3-output `P_psi`.
- [src/mlir/nash_adapt.mlir](src/mlir/nash_adapt.mlir): Joint reconstruction gradients + STE + Matryoshka dropout, consecutive frame predictor training, 3-output `P_psi` NLL+BCE, Adam with Gershgorin spectral projection, and Nash equilibrium controllers.
- [src/mlir/gpu_kernels.mlir](src/mlir/gpu_kernels.mlir): Register-only MLIR `scf.parallel` GPU kernels lowering to NVVM (PTX `sm_80`), ROCDL (AMDGCN `gfx1100`), and `spirv64`.
- [src/llvm/](src/llvm/): 3-output neural-driven 32-bit Laplacian range coder (`bitstream.ll`), joint A/V codec & packet CBR/training driver (`codec.ll`), lock-free thread pool (`threadpool.ll`), freestanding 27 KB WASM decoder (`wasm_decoder.ll`), and CLI (`main.ll`).
- [site/](site/): Static interactive gallery (`index.html` with live WebGPU Compute neural synthesis), 27 KB `aaa_decoder.wasm`, and 24 Git-LFS `.aaa` streams.

## Quick Start

Requires LLVM/MLIR 23+ (`brew install llvm`), `wasm-ld`, and `ffmpeg` (for evaluation).

```bash
# Native experiments
make native-test
make experiment GALLERY_WEIGHTS=build/aaa10_weights.bin

# Run 4K 2160p throughput and CPU load benchmark
make bench

# Train 16 KB AAA12 neural weights on a planar RGB (+ optional PCM) stream
./build/aaa train in.gbr 1920 1080 320 build/aaa10_weights.bin in.pcm 44100 2

# Launch interactive browser gallery (WebGPU Compute -> WebGL2 -> WebGL)
python3 -m http.server 8765 --directory site
```

### Checking decoder changes

Each CPU worker transposes the three synthesis matrices once per invocation. MLIR vectors evaluate 24 hidden neurons and six output neurons in parallel, preserving the accumulation order within each neuron. The stream still contains the original weight layout.

Save the previous executable outside the build target and run `make test-decoder-parity REFERENCE_DECODER=/path/to/previous/aaa PARITY_STREAMS=/path/to/streams`. The directory must contain all four corpus clips as `<source basename without extension>_<kbps>.aaa` at 100, 250, 3000 and 10000 kbps. The test checks expected lengths and compares every RGB and PCM byte. Use two AA12 decoders and allow 16 GB of temporary space for the two 4K outputs. Both decoders run concurrently, so use `make bench` separately for timing.

### Sampling a single stream at different resolutions and frame rates

The native decoder preserves the original frame grid by default. Request a different output directly from the same AA12 stream. The examples write raw planar GBR and optional native PCM.

```sh
./build/aaa decode input.aaa native.gbr
./build/aaa decode input.aaa output.gbr 3 output.pcm --width 3840 --height 2160 --fps 120
./build/aaa decode input.aaa cinema.gbr --fps 24000/1001
make test-sampling
```

The CLI accepts positive even dimensions up to 8192 per axis and integer or rational rates up to 1000 FPS. Each omitted option keeps its source value. For fractional rates use a numerator and denominator, with the denominator at most 1000000. Set both dimensions to preserve aspect ratio. The output count is the ceiling of the declared duration times the requested rate. Raw files carry no timing metadata. Use the requested rate when playing them. The AA12 source clock is still integer. Custom sampling requires a declared frame count.

The gallery provides Output and Cadence selectors. Changing either restarts the cached stream. WebAssembly constructs the target feature grids. WebGPU runs the synthesis network, with WASM synthesis for WebGL2 and WebGL display. The requested cadence defines the number of samples. Playback can run slower on devices unable to compute or display that many frames. The gallery hides native quality scores for custom outputs.

#### Decoder model

* The decoder processes each source packet once. It copies the previous three latent fields before temporal prediction can overwrite them. Audio follows the input packets independently of video sampling.
* A separate set of 36 local parameters adapts online. Each of the six coarse channels has one spatial and one temporal softsign neuron. SGD predicts observed middle features from opposite spatial neighbors or the endpoints of three consecutive source frames. This supervision uses decoded features only. No model update is transmitted or applied to the shared prediction state.
* For a pair of latent values `a,b` and normalized position `t`, the learned correction to linear interpolation is `t(1-t) abs(b-a) gain softsign(weight (a+b) + bias)`. Bounding the gain to one preserves endpoints and prevents overshoot. Finer scales use linear latent interpolation. The packet's global displacement, when present, aligns both endpoints at the requested time.
* The existing nonlinear synthesis network decodes the new grids directly into the requested output. No intermediate RGB or YUV image is resized or blended. Native size source instants remain exact. Bidirectional sampling needs up to one source frame of lookahead. The last observation is held through the end of the stream.
* This is experimental neural upsampling and frame interpolation. It can soften texture or produce double images at cuts, occlusions and independent motion. There is no supervised high resolution detail recovery model or local neural flow estimator yet. Evaluate these capabilities against independently captured references before making quality claims.

#### WebAssembly field layout for the RGB prototype (temporal KAN pending)

After `aaa_wasm_init`, allocate a private arena using `aaa_wasm_alloc` and check for allocation failure. For source and output dimensions divisible by eight, let `S = sourceWidth * sourceHeight / 64` and `T = width * height / 64`. Allocate `144 + 224*S + 392*T` bytes. Use one arena per stream and recreate views after memory growth. The exports assume a valid arena, dimensions and phase.

Call `aaa_wasm_field_next(ctx, arena)` once per input packet. Consume PCM once on success. Call `aaa_wasm_field_sample(ctx, arena, width, height, phase, gpu)` as often as needed between advances. Phase 0 selects the previous endpoint and 1 selects the current one. Use 1 for the first frame. The result points to S2, S1 and S0 at byte offsets 0, `24*T` and `72*T`. With GPU mode disabled, planar GBR follows at `200*T`. The next query reuses the same memory.

### Audio framing and compatibility

The file trainer assumes 30 frames per second. The file encoder and network server use the CLI integer frame rate. For seekable RGB and mono or stereo PCM files, extra audio beyond the nominal video duration travels in the last packets, up to 4096 sample frames per packet. Nonseekable inputs use the nominal cadence. The container still lacks fractional frame timestamps.

AA12 frame flags in bits 2 through 4 carry the count of repeated edge samples for the final incomplete audio latent. The packet count includes padding. Native and WASM decoders exclude it from PCM output. Update both decoders before playing new streams. Older decoders can emit up to seven extra samples per packet. Existing streams cannot recover samples omitted by the old encoder.

For a complete 4K round trip use `make bench`. The CLI `bench` subcommand is a single frame microbenchmark. Run `make test-net` for two clients receiving the complete stereo clip and a third joining during playback.

### CLI

```text
aaa train      <in.gbr> <w> <h> <steps> <out_w.bin> [in.pcm] [sr=0] [ch=0]
aaa encode     <in.gbr> <out.aaa> <w> <h> <fps> [qp=8] [thr=0] [in.pcm] [sr=0] [ch=0]
aaa encode-cbr <in.gbr> <out.aaa> <w> <h> <fps> <kbps> [thr=0] [in.pcm] [sr=0] [ch=0]
aaa decode     <in.aaa> <out.gbr> [thr=0] [out.pcm] [--width W] [--height H] [--fps N[/D]]
aaa bench      <in.gbr> <w> <h> <frames> [qp=96] [thr=0]
```

## Native RGB experiment

The two full 1080p stereo clips average 2.29 and 2.22 VMAF at 100 and 250 kbps. Audio PSNR averages 31.08 and 32.40 dB. The same RGB codec without temporal prediction and at half the joint precision scored 2.29 and 2.14 VMAF, with audio PSNR of 30.03 and 31.19 dB. Absolute video quality remains poor. These development measurements use the same checkpoint trained on `video.mp4` and a different evaluation path from the published gallery.

## Published gallery benchmarks (AAA10)

All four clips retain their native resolution, full duration and native PCM format where present. Each row averages the four video scores and the three audio scores with equal weight per clip. The baseline is the gallery at commit `5fba600`. Both runs use the same checkpoint trained on `video.mp4`, so the corpus includes training material. Both runs include the model header in the bitrate. Both file encoders adapt the model using the clip being encoded.

| Target kbps | PSNR dB | Change dB | VMAF | Change | Audio PSNR dB | Change dB |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 15.25 | −0.15 | 3.45 | +0.18 | 29.66 | 0.00 |
| 250 | 16.51 | −0.42 | 12.31 | +1.23 | 30.12 | 0.00 |
| 500 | 17.78 | −0.15 | 6.29 | +1.67 | 30.33 | 0.00 |
| 1000 | 19.16 | −0.29 | 5.35 | +0.59 | 30.70 | 0.00 |
| 3000 | 21.62 | −0.12 | 8.46 | +0.42 | 30.79 | 0.00 |
| 10000 | 23.84 | −0.03 | 27.29 | +0.29 | 33.89 | 0.00 |

At 100 kbps all four VMAF scores rose, but 277 of 300 4K frames still scored zero. At 250 kbps the 4K score rose from 31.99 to 36.49 and Big Buck Bunny gained 0.53 points. The two stereo clips lost 0.04 and 0.09 points. Every 4K frame gained VMAF at 250 kbps, while PSNR fell by 0.095 dB and SSIM fell from 0.835 to 0.825. The same clip still scores lower at 500 kbps and 1 Mbps.

The contrast adjustment accounts for part of the improvement in standard VMAF. With the VMAF NEG model, which limits credit for enhancement, the mean rose from 3.15 to 3.26 at 100 kbps and from 6.78 to 7.05 at 250 kbps. The 4K clip alone remained at zero on VMAF NEG at 100 kbps. All frame packets and decoded PCM samples matched the baseline byte for byte. See [PROGRESS.md](PROGRESS.md) for individual scores.

### Portability

- **CPU**: Cross-compiles to `x86_64`, `aarch64`, `riscv64`, and native `arm64-apple-macosx`.
- **GPU**: Lowers MLIR `scf.parallel` kernels to NVVM, ROCDL, NVIDIA PTX (`sm_80`), AMD RDNA3 (`gfx1100`), and `spirv64`.
- **Web**: Compiles to a freestanding **27 KB** `wasm32 + SIMD128` module with zero libc and zero external imports, driving live **WebGPU Compute** neural synthesis (`WebGPU Compute -> WebGL2 -> WebGL`).

## Progress Log

See [PROGRESS.md](PROGRESS.md) for the per-task engineering log.

## License

BSD 4-Clause License, Copyright (c) 2026 Artem Andreenko. See [LICENSE](LICENSE).

### Native RGB diagnostics

Run `make rgb-profile` on the four complete GBR reference caches. The defaults write frames.tsv, summary.tsv and bands.tsv to build/rgb-profile. To compare a decoded buffer with its source, use `make rgb-profile CLIPS=video RGB_PAIR=build/decoded.gbr RGB_REPORT=build/comparison`. A pair must have the same dimensions, frame count and planar GBR layout. A FIFO is supported. A short or extra frame fails the run. Source only runs compare each frame with itself and yield zero errors by construction.

Each source frame is classified by its mean absolute difference from the preceding frame and its mean absolute horizontal and vertical neighbor differences. These are proxies for motion and texture. Motion includes exposure changes and cuts. Frame zero has no motion observation. Both axes use low below 2, medium from 2 to below 8 and high from 8 in byte units. The bands table aggregates errors by source content. Dark and bright percentages count channel samples below 32 and at least 224. Channel values of 0 or 255 count as rail hits.

The paired report gives absolute error and signed output minus input bias for each RGB channel. Brightness is the simple mean of all RGB samples. Drift compares mean bias over the final and initial 30 frames. Rolling hue bias uses the signed angle from the source to the output mean color over the latest 30 frames, in the plane with coordinates (2R − G − B, √3 × (G − B)). Windows with either vector shorter than two code units and incomplete windows return NA. This measures global color cast and can miss local errors. The test target `make test-rgb-profile` uses complete source buffers and an intentionally mismatched pair to verify measurement symmetry. That pair is never used as a codec result.

### Checking native sources and published assets

Run `make check-corpus` after checkout. It compares the working MP4 files against the canonical LFS pointers in the current index and publishes build/assets/corpus.tsv with byte counts and SHA256 values. Use `make check-assets` to include the indexed gallery streams in assets.tsv. The checks require actual media. Run `git lfs pull` if a checkout contains only pointers. Neither target changes the media or the index. A staged binary replacement must match the working file, so check again after staging.

Use `make verify-origin` after pushing to compare the active symbolic branch and HEAD with a fresh read of the same branch on origin. Detached checkouts and unpublished commits fail. `make test-assets` exercises missing files, corrupt materialization, nonpointer index entries and remote divergence in an isolated repository.

### Native experiment preflight

Run `make native-preflight GALLERY_WEIGHTS=build/low/build/aaa10_weights.bin` after materializing the MP4s and preparing the native caches. This checks the native compiler tools, FFmpeg filters, source hashes, checkpoint and cache durations without building the codec. To pin a comparison, set `EXPECTED_WEIGHTS_SHA256=db6a021a1043be67cc130d3cea13ce7a4081047e338eb9fe2a4daad64fe0a749` for the recorded sparse RGB experiment. Both preflight and native-evaluate check the optional digest. An absent digest leaves only the 16384 byte checkpoint length check. Neither check establishes that a model was trained correctly.

`make timing-audit` records all source and cache clock discrepancies in build/source-audit/timing.tsv. Sample counts are per channel. Clock error compares the 30 fps codec duration with the original video duration. The original audio end offset includes the original track start times. These two values are informational. Missing, partial or incorrectly sized cached data fail the audit. For example, FFmpeg 7.1.6 on the Linux validation host emitted the entire final AAC packet for each source, including samples beyond the declared duration. The audit leaves these buffers untouched and unsuitable for the controlled native comparison. Run `make test-preflight` to test the diagnostic paths.

### Native learning regression tests

`make test-video` checks that an absent or incorrect KAN marker leaves stale spline coefficients dormant during RGB decoding, gradient computation and optimizer updates. The enabled control uses identical weights and input to verify that the knot actually contributes.

The optimizer sequence in `make test-video` checks the same visual knot through a cold start, a missed update, a clipped sign change, a density transition and a fresh file fit. It checks the weight and both moments against the uncorrected Adam equations.

Run `make test-cleanup GALLERY=build/trial` with a complete sample-10s_100.aaa. The test instruments native decoder and thread pool objects in a separate link. It repeats failures opening the two outputs and processing a packet with a corrupted checksum in one process. Each call must fail and leave all tracked resource counts at zero.

### Decoded input identity

Each native evaluation records inputs.tsv with separate SHA256 digests of the full planar RGB file, native PCM or NA, and initial checkpoint. This detects differences between native decodes of the same MP4. `make compare-quality BASELINE=build/base GALLERY=build/trial REQUIRE_INPUTS=1` requires both manifests, checks their rows against the results and distinguishes changes to RGB, PCM and model. With the default setting, paired manifests are always checked and older runs can be compared without establishing decoded source identity. `make compare-inputs` always requires both. `make test-inputs` exercises corruptions using temporary copies.

### 4K operating limits

`make envelope-report GALLERY=build/trial` checks the 300 frame native 4K results and emits envelope.tsv. `make check-envelope` requires every measured encode and decode to achieve at least 120 fps at no more than 30% system CPU. All four required rates must be present. A low CPU reading cannot compensate for insufficient throughput. Use `make test-envelope` to exercise boundary and malformed rows.

### Protect an accepted baseline

Run `make pin-baseline BASELINE=build/base` once after reviewing a run. Save the printed SHA256 independently. Each comparison verifies a present baseline.sha256 against results, checkpoint, input manifest when present, encoded streams, frame metrics, logs and decoded PCM. Set BASELINE_SHA256 to the saved value to require the original manifest even if it was removed or replaced. Use `make verify-baseline` for a standalone check. Derived reports remain writable. Native evaluation refuses a pinned destination, so use a fresh trial directory.

### Model rewrite boundaries

Run `make test-rewrite GALLERY=build/trial GALLERY_WEIGHTS=path/to/checkpoint.bin` with the corresponding native 100 kbps stereo result. This links a test observer at the encoder write sites and reencodes the entire stereo source. It verifies every offset, requires the learned model to change, and compares every output byte with the ordinary encode.

The same test separately checks reference integrity inside the fitting functions. It snapshots all three source planes at the initial fit and every supervised RGB frame, plus every valid interleaved PCM sample at the audio fit. It compares the in memory inputs after each call and requires full coverage of the expected updates.

### Verify native RGB plane order through codec input and output

`make test-planes` checks the cache format against a known packed RGB image, inspects the green, blue and red planes in memory and compares the native writer with the original planar bytes. This is an input format test only.

### Detect accidental RGB range changes

`make test-range` checks the RGB extraction options with synthetic neutral ramps. It tests how the installed FFmpeg interprets range metadata. Use source and input digests separately for cached footage.

### Check native geometry at metric inputs and outputs

`make metric-geometry GALLERY=build/trial` checks archived FFmpeg and codec logs against the native corpus dimensions. New evaluations run the same check for each row before publication. `make test-geometry` requires the video result at 100 kbps.

### Record the scoring models and metric tool versions

`make metric-versions GALLERY=build/trial` writes `versions.tsv` from native evaluation logs and JSON. It fails on older runs without an explicit model record. The report identifies the requested models and tool versions without assuming the current installation scored an older run.

### Validate standard and NEG VMAF identities

`make verify-models GALLERY=build/trial` requires the standard and NEG v0.6.1 options and both feature families per frame. It rejects unrecognized feature naming. Check compatibility before switching libvmaf versions.

### Expose actual joint group budgets

`make trace-groups CLIPS="sample-10s sample-10s-2160p" RATES=100 GALLERY=build/trial GALLERY_WEIGHTS=path/to/checkpoint.bin` reencodes full native inputs through an instrumented test binary. `build/trace/groups.tsv` reports packet bytes excluding the 16416 byte file header and embedded model. Overspend is measured against the original planned span. A short tail can extend a group.

### Report actual retries for each joint frame

`make trace-groups` also writes `retries.tsv` with one row per committed packet. Use `make verify-retries GALLERY=build/trial` against the matching ordinary streams. `TRACE_DIR` selects the trace directory. Actual attempts before commit are only observable in the test encoder.

### Reconcile final group debt with irregular duration

After `make trace-groups` and `make packet-audit`, use `make tail-debt GALLERY=build/trial` to read `tail-debt.tsv` in the trace directory. Positive values represent bytes owed under the native codec clock. The report reconciles the planned span with the full serialized tail, including debt carried into its final reference.

### Compare scores at verified equal model overhead

`make equal-model BASELINE=build/control GALLERY=build/trial` reports quality deltas after proving equal serialized AA12 model charges. `equal-model.tsv` gives joint packet rates excluding the 32 byte container header and model. This check matches model cost, while actual packet rates can differ.

### Trace changes to the finalized model by coefficient

`model.tsv` in `TRACE_DIR` gives the complete bit changes at file close. Stages 1, 2 and 3 correspond to history projection, synthesis calibration and joint reset. The slot number is zero based. Both values are hexadecimal IEEE 754 single precision bit patterns. Unchanged slots are omitted.

### Track the fitted RGB and spline coefficient norms

`norms.tsv` in the trace directory measures RGB base slots 704 through 1207 and KAN slots 3456 through 3599 around each fitted frame. Those are coefficient norms before file finalization. They do not measure gradient magnitude or actual spline use. `make test-norms` checks the excluded marker and both interval boundaries.

### Export a portable per source comparison table

`make portable-comparison BASELINE=build/control GALLERY=build/trial` writes `comparison.tsv` in the trial directory. Each row includes source and model digests, SHA256 of each stream and VMAF JSON, absolute rates and scores, performance readings and signed candidate changes. Rates include file and model overhead. The table uses NA for missing audio and contains no machine paths.

### Declare training validation and held out inputs explicitly

`make source-splits GALLERY=build/trial TRAIN_CLIPS=video VALIDATION_CLIPS="sample-10s sample-10s-2160p Big_Buck_Bunny_1080_10s_5MB"` writes `splits.tsv`. Use `HELDOUT_CLIPS` only for sources reserved from training and tuning. The declaration describes exposure of the starting checkpoint and evaluation design. Per file adaptation still runs when encoding.

### Enforce declared corpus isolation before encoding

Set both `SPLIT_MANIFEST=path/to/splits.tsv` and `EVALUATION_ROLE=heldout` on `native-evaluate` for a restricted evaluation. `make check-split` can check an existing `SPLIT_INPUTS` manifest against that declaration. This enforces exact byte isolation across the declared inputs. It cannot infer historical training exposure or detect near duplicates.

### Order worker parking against generation publication

`make test-wakeup` exercises the production spin threshold and a separate build that parks after one poll. Each uses a 40 second process alarm. The test checks every callback for generation visibility and exactly one visit per participant.

### Recover from incomplete thread pool startup

`make test-pool-startup` links the real pool against a failure injector. When a worker cannot start the caller and the successfully created workers finish the file with fewer participants. Failure on the first spawn falls back to the calling thread.

### Reproduce native streams from a clean committed tree

Run `make test-clean-native GALLERY=path/to/reference` with the reference checkpoint, native media and the 100 kbps sample-10s stream and PCM available. This uses the sources committed at HEAD, reruns native tests in a temporary tree and checks byte identity of the encoded stream and decoded stereo PCM. It checks the decoder frame count but does not compare decoded RGB bytes.

### Bind experiment decisions to paired measurements

Use `make record-selection BASELINE=control GALLERY=trial REQUIRE_INPUTS=1 EXPERIMENT_ID=A0034 SELECTION=reject SELECTION_REASON="Both low rate models regressed"` after a complete comparison. Supply the actual ID, decision (accept, defer or reject) and reason. Run `make verify-selection` with identical settings to recompute and check the comparison digest, rate summaries and reason. Preserve each experiment directory separately. Decisions never modify the roadmap.

### Bound shutdown while draining final decoder feedback

After the last frame the server ends the write side on every live socket and drains pending feedback concurrently for up to five seconds, subject to scheduler delays. `make test-shutdown` exercises the common deadline and cleanup with stalled peers. `make test-net` checks full native RGB hashes and PCM for the initial clients. Blocking sends during streaming are outside this shutdown bound.

### Validate joint bitrate before opening files

Use a positive whole number of joint kbps for encode-cbr. Omission, signs, units, trailing characters and values above 9223372036854775807 return status 2 before opening the output. Run make test-bitrate for the command line cases.

### Report unsupported thread counts consistently

The optional thread count on encode, encode-cbr, decode, bench, serve and client is decimal 0 for automatic or 1 through 16. Values above the pool capacity now return status 2 instead of being silently reduced.

### Check native PCM metadata before dispatch

Supply the PCM path, integer sample rate and one or two channels together. The native frame clock must be 1 through 1000 and each video frame must accommodate at least one and at most 4096 nominal PCM sample frames. Training uses 30 fps. For video only, omit PCM or use a dash and zero metadata. Invalid layouts return status 2.

### Validate native source dimensions before allocation

For encode, encode-cbr, bench, train and serve, native width and height must each be a multiple of eight from 8 through 8192. This is the source tensor constraint. Decoder display requests keep their own validation.

### Show native RGB plane offsets and frame size

Run `aaa layout 3840 2160` to calculate the required byte offsets for planar unsigned RGB before encoding. Each frame stores all green samples, all blue samples and then all red samples. No row padding is included. The query reads no media.

### Locate the first irreversible joint rate overrun

After make packet-audit, use `make feasibility GALLERY=path` to build feasibility.tsv from the validated packet trace. Zero means even mandatory framing exceeds the budget. A positive count identifies the first committed prefix that cannot fit even if each remaining packet uses only its 16 byte header and 4 byte length. NA means the completed stream fit. The bound assumes the AA12 30 fps measurement clock.

### Capture exact encoder arguments and working directory

Each new native-evaluate log starts with the encoder working directory and exact invocation, including the PCM path and native metadata when present. These are diagnostic text. Treat logs from external sources as data.

### Invalidate native objects on compiler flag changes

The SHA256 in build/native.flags identifies the lowering, optimization, synthesis, code generation and link settings used by native builds. A changed digest invalidates generated IR and native objects. The digest identifies options only. Compiler versions and actual executable identity are separate properties.

### Distinguish modified source trees from clean revisions

Run make native-revision to see the source identity recorded before a native evaluation. The dirty status covers Makefile, src and tests. An exported tree outside its own Git checkout reports unknown export and still receives a digest. This identifies the evaluation source snapshot, independently of executable identity.

### Detect changes of executable during evaluation

Run make audit-executables GALLERY=path on a new evaluation. The table labels rows relative to the first executable and the command fails if they differ. The comparison samples file identity at command boundaries. It cannot detect a binary swapped and restored between samples. Older logs without executable hashes are rejected.

### Report VMAF and NEG around abrupt reference changes

Run make scene-loss GALLERY=path on VMAF JSON results. The heuristic labels a reference motion SAD of at least 12 and more than three times each adjacent value as a cut candidate. Otherwise it reports the largest interior motion event as peak. Neither label confirms a scene boundary. Windows need five prior frames and five starting at the event. Negative changes mean quality loss.

### Gate comparisons on measured joint rates

Use make wire-rates on each AA12 gallery, then make rate-tolerance BASELINE=base GALLERY=trial. To fail on any mismatch run require-rate-match. RATE_LIMIT_BP defaults to 100, or one percent of the nominal rate. External RATE_REFERENCE and RATE_TRIAL files may use the wire.tsv schema with all container bytes and a rational number of seconds. AA12 uses its 30 fps packet clock. This checks rates only.

### Compare frame level NEG only at observed matched rates

make measured-neg BASELINE=base GALLERY=trial uses rate-tolerance and reports per clip mean and worst observed NEG change, zero based worst frame and count of degraded frames. Excluded rates show NA. Both sides require native input hashes, wire.tsv or equivalent, results.tsv and the original metric JSON and model logs. This uses observed scores without interpolation.

### Compare paired PCM errors on the native sample clock

Run make paired-pcm with the same baseline and gallery as measured-neg and the native PCM references in MEDIA. Each row records rate comparability. Smaller absolute error is better. Ties count towards neither improved nor worse. Values are signed 16 bit sample units. Video only sources have no waveform rows.

### Identify the embedded model without running inference

Run `aaa inspect clip.aaa` to identify the AA12 model revision and RGB spline marker. The checksum is for quick comparisons only. AA12 has no embedded training commit. This mode reads only the header and weights and does not certify packet integrity.

### Inspect complete joint packet streams without source media

Use `aaa packets path.aaa` for packet and reference counts, complete file size, largest packet, native PCM frame count after padding and saturated Q12 count. The command scans current joint AA12 framing without decoding symbols. It returns status 1 without a summary on malformed or incomplete packets.

### Count active embedded KAN coefficients by role

The second line of aaa inspect counts finite nonzero KAN coefficients in the embedded model, conditional on the exact marker and declared channels. These counts describe structural support. They do not measure knot visits or include the evolving cross modal state reset at references.

### Require at least one complete packet at decoder EOF

A zero header count is permitted for unpatched streams with at least one complete packet. It does not describe an empty recording. Run make test-empty-stream GALLERY=path on the native comparison directory.

### Reject nonfinite models on file input and finalization

The file encoder checks all 4096 checkpoint and finalized model slots for nonfinite values. The decoder reads and validates the entire model before opening RGB or PCM destinations. An invalid starting checkpoint may leave a 32 byte encoder header. Run make test-model-input GALLERY=path to verify rejection.

### Require complete native evidence before accepting a comparison

Run `make release-coverage GALLERY=path` before using native results. It validates mandatory pairs, inputs, model identities, metric geometry, packet accounting and waveform evidence. New accept records require this check for both directories. Coverage alone does not establish quality or authorize a site update.

### Version native checkpoint descriptions

Run `make describe-model` once at checkpoint creation. `make verify-metadata` checks the saved descriptor against GALLERY_WEIGHTS. MODEL_META defaults to the model path with `.meta.tsv` appended. Version 1 identifies the raw weights only. Keep the descriptor independent of the model when checking later copies.

### Bind the training corpus digest to a checkpoint

After describing the model, run `make describe-training TRAIN_CLIPS=video TRAINING_INPUTS=path/to/inputs.tsv` and retain the resulting `.corpus.tsv`. Use verify-training with the same variables to recompute it. The record binds declared membership and native source bytes. It does not infer training history or encode sample order.

### Map and fingerprint model regions

`make -s model-regions` prints zero based starts, lengths and SHA256 values. The fine, middle and coarse RGB and two PCM encoders, their synthesis heads, recurrent state parameters, coupling weights and entropy model own their full reserved spans including padding. The analysis splines start at 3400 and 3424. Slot 3455 activates the spline path when set to −1234.5. RGB synthesis starts at 3456 and PCM synthesis at 3840. The two 120 float coupling banks starting at 3600 and 3720 adapt during the stream and clear on key reset and model finalization. Spare spans carry no assigned tensors. A raw training snapshot can contain initialization values in these spans.

### Validate declared checkpoint tensor layouts

Use `make describe-shapes` at creation and `make verify-shapes` at import after verify-metadata. The `.shapes.tsv` schema records group and ordinal, starting float, physical storage dimensions and element count. The raw flat file cannot independently reveal axis order. Verification requires the producer descriptor.

### Serialize both Adam moments with the working model

`aaa_optimizer_state` transfers the working 4096 float model and both 4096 float Adam arrays in order. A zero result means that the private training state must be discarded. Keep optimizer records outside delivered streams. `make test-optimizer-state` checks ordering and truncation.

### Capture native training positions across epoch boundaries

The training cursor stores the completed step, consumed frames within the current pass, RGB byte position and PCM byte position. `make test-training-position` checks the penultimate boundary of the second pass over the full stereo source. Capture requires seekable native files and restores the original RGB position after measuring the extent.

### Restore full temporal predictor state during native training

For a native training run set AAA_TRAIN_EXPORT to a new file separate from the final model and AAA_TRAIN_AT to an interior completed step. The original schedule continues through the requested total. Restart the same command with AAA_TRAIN_IMPORT pointing at that snapshot. An optional new export must follow the import step. Use exactly the same binary and seekable sources. Native snapshots contain training data and a rolling integrity check and should remain private. They are unsuitable for network interchange. To test corruption set TRAIN_STATE to the snapshot at step 149 of a 303 step sample stereo run and run `make test-resume-corruption`.

### Verify learning configuration before restarting training

Create the descriptor with `make describe-recovery TRAIN_STATE=path` when the snapshot is made. Then use `make resume-training TRAIN_STATE=path RECOVERY_OUT=newdir`. RECOVERY_CLIP and RECOVERY_STEPS default to sample stereo and 303. Use the same settings for both operations. This path requires identical native caches and executable bytes. Direct environment imports only validate the internal header, positions and checksum.

### Record explicit checkpoint ancestry

After describing each model, run `make record-lineage PARENT_MODEL=cold` for a confirmed fresh initialization or set PARENT_MODEL to the actual parent checkpoint with a saved lineage. `make verify-lineage` reconstructs the expected ancestry. This is declared provenance and requires retaining the parent and its chain.

### Verify benchmark evidence against an exact source revision

Set BENCHMARK_COMMIT to the exact revision used and optionally BENCHMARK_PATCH to a patch relative to that revision. Run `make bind-benchmark GALLERY=path` to reconstruct the source and match every log. `make verify-benchmark` with the same variables verifies the resulting benchmark.tsv. This associates the run with the native build inputs even when its exported working tree had no Git metadata.

### Compare resumed training with uninterrupted learning

Run `make test-warm-training` with the reference checkpoint to train all 303 frames twice and replay both suffixes from saved state. It checks every reported loss excluding elapsed time and all final model bytes. Use the same native host and build for this deterministic test.

### Compare encoder and decoder cost independently

`make compare-compute BASELINE=path GALLERY=path` writes compute.tsv. Elapsed seconds are reconstructed from frame count and rounded throughput. Machine seconds multiply elapsed time by the reported fraction of host capacity. Speedup divides baseline time by trial time. Compare identical environments without concurrent workloads before drawing performance conclusions.

### Verify paired native metric timelines

Run `make compare-clocks BASELINE=path GALLERY=path` for paired native FFmpeg logs. clocks.tsv records first and last presentation timestamps in ticks of one thirtieth of a second. The check uses the zero based raw frame clock and verifies the VMAF, PSNR and SSIM sequence numbers. It makes no claims about variable rate streams.

### Match color declarations across reference measurements

`make compare-colors BASELINE=path GALLERY=path` exports colors.tsv for native raw RGB and scoring branches. Both raw inputs and both RGB metric branches must agree within each log. Corresponding declarations must also match between runs. Untagged inputs remain explicitly untagged. The check cannot recover an unreported upstream conversion.

### Match cumulative native PCM time across compared streams

Run `make compare-audio-time BASELINE=path GALLERY=path` with native AA12 streams and PCM. The audio-time.tsv file lists the exclusive PCM endpoint for every video frame. A zero rate denotes the silent video only source with no audio track.

### Account for full reference and joint container bytes

`make container-cost GALLERY=path` reports both delivered byte totals and measured rates in containers.tsv. REFERENCE_DIR defaults to videos. The common denominator is the full native frame count at 30 fps. AA12 packet totals include packet framing. The MP4 breakdown uses every demuxed packet and attributes the remaining file bytes to container cost. These original files are reference sizes and do not constitute matched quality comparisons.

### Distinguish original encoder versions from container versions

Use `make reference-versions GALLERY=path` for MP4 references under REFERENCE_DIR. reference-versions.tsv preserves the container SHA256, stream index, codec and declared encoder tag separately from the muxer. The Lavc tag identifies the wrapper version where present. None of these files declares the underlying x264 revision. Missing encoder versions are unknown.

### Audit completed trial storage by evidence type

`make -s trial-space GALLERY=path` prints trial file counts and logical bytes by class with total allocated KiB reported by du. It skips links, counts each named regular file and refuses a currently evaluating directory. Redirect the table outside the trial directory.

### Exclude competing native optimization batches across worktrees

Use `make optimization-batch GALLERY=path` for one native campaign including the final release coverage audit. The mutex defaults to the common Git directory. Exported checkouts should set BATCH_ROOT to the same existing directory. The ordinary per output lock also remains active. A hard kill can leave the host and process record behind. Inspect ownership before clearing a stale lock.

### Build a chronological corpus quality table

Run `make quality-history TREND_RUNS="build/run1 build/run2 build/run3"` in chronological order. Each directory needs benchmark.tsv and matching results and inputs. The report retains the four mandatory rates per source and includes unweighted video means and three source audio means. Use bind-benchmark at creation and verify-benchmark to validate provenance before importing an external run.

### Alert on accumulated perceptual quality losses

After generating quality history, run `make check-drift`. DRIFT_LIMIT defaults to 0.25 points for both VMAF and NEG. The command returns failure for a loss at or above that magnitude from the anchor, or a rate difference above RATE_LIMIT_BP. The latter remains inconclusive for the rest of that source and rate series. The report preserves intermediate alerts even if a later result recovers.

### Archive bound native benchmark manifests for replay

Run `make archive-run` after bind-benchmark with the original GALLERY, BENCHMARK_COMMIT and optional BENCHMARK_PATCH. Preserve the reported archive hash independently. `make verify-run-archive RUN_ARCHIVE=path ARCHIVE_SHA256=digest` recomputes the inventory offline. The archive retains the starting weights, streams and PCM hashes, per frame metrics and commands. Reproduction also requires the identified Git source, native caches and toolchain.

### Export independent native training and decoder objects

`make native-exports` emits separate build/decode and build/train objects and LLVM IR files with the sole public entry points aaa_decode_file and aaa_train_file. No CLI or network object is linked. `make test-exports GALLERY=path` requires video_100.aaa and its PCM, the full video training caches and the matching 300 step cold GALLERY_WEIGHTS on the same platform.

### Protect neutral RGB during joint KAN fitting

The native KAN fitting loss gives nearly gray pixels a penalty for disagreement among their three RGB reconstruction errors. The correction has maximum gain 0.125 and vanishes outside the neutral range or in the slow high contrast knot band. The decoder and packet format are unchanged. Run `make test-neutral` to check the channel derivatives. On this checkpoint, rate matched quality improved at 250 kbps while the two qualifying 100 kbps cases remained byte identical. Mean audio fidelity regressed slightly. See A0026 in PROGRESS.md for complete measured rates and limitations.

### Bound joint softsign error against binary64

`make test-softsign` compares inference and adaptation with x/(1+abs(x)) in double precision every 1/256. The bound applies to this grid where the denominator is exactly representable.

### Test SiLU gradients across finite exponent extremes

`make test-silu` checks the derivative of the rational SiLU used for adaptation at each normal power of two and both finite endpoints. It allows absolute rounding error near a vanishing gradient.

### Check activation monotonicity and report plateaus

`make test-monotonic` sweeps the two rational tanh substitutes in steps of 1/4096 between ±64. A decrease, nonfinite output, range violation or at least one percent equal transitions fails the test.

### Exhaust signed half ties in the joint predictor

`make test-ties` checks the wire symbol directly. Ties round away from zero before narrowing modulo 65536, including the positive endpoint.

### Verify exact clipping in all joint spline updates

`make test-clipping` checks the production predictor update at ±8, with one step inside and outside each limit. Saturated active knot increments must equal ±0.25.

### Check vector prediction against rational interpolation

`make test-nearest` tests interpolation and the skip term against integer arithmetic across all sixteenth fractions, including residual wraparound. The receiver uses the oracle bytes independently.

### Bound inversion error of both joint coupling maps

`make test-coupling` isolates the continuous coupling before quantization. A fixed seed covers interior and saturated basis values. The stated bound applies to these inputs and weights.

### Audit native contraction flags after optimization

`make audit-contraction` checks optimized native IR, fused multiply add intrinsics and backend options for numeric drift risks. `make test-contraction` exercises the failure path. This audit does not establish cross CPU identity.

### Check bare pointer ABI across native imports

`make test-bare-abi` verifies the native MLIR interface before link time. It checks every imported AAA kernel and rejects aggregate returns, missing kernels, duplicate definitions and conflicting declarations.

### Measure joint KAN prediction hits before restoration

`make test-hits GALLERY=build/matrix TRACE_CLIP=sample-10s TRACE_RATE=100` writes per frame masks and cumulative hit ratios under build/trace. Bit zero represents coordinate zero. Reset packets are logged and excluded from the denominator. Use a complete native AA12 stream with temporal prediction.

### Trace entropy probability and observed confidence

`make test-confidence GALLERY=build/matrix TRACE_CLIP=sample-10s TRACE_RATE=100` reports the bit weighted averages of max(p0, p1) and probability assigned to the observed symbol. The raw integer totals allow recomputation. Neither column estimates visual quality.

### Measure cross modal influence through the live joint inverse

`make test-influence GALLERY=build/matrix TRACE_CLIP=sample-10s TRACE_RATE=100` reports the norm of the response from coordinates 0 through 5 to summaries 6 through 9 and vice versa. Units are decoded summary change per integer symbol. The derivative uses one sided differences at i16 limits. It measures local coupling, not perceptual importance.

### Verify widening of dynamic joint tensor offsets

`make test-dimensions` checks the generated address width and a row offset crossing the unsigned 32 bit boundary. This arithmetic probe never dereferences an oversized tensor.

### Identify residual dialect operations before translation

`make test-dialects` audits both native kernels. It allows the module container and LLVM operations, lists residual names on failure and verifies the resulting LLVM IR.

### Publish module specific lowering diagnostics

A failed native lowering writes the input module, stage and stderr beside the intended LLVM file with suffix `.failure`. A successful retry clears it. `make test-lowering-reports` forces optimizer, translator and verifier failures in isolation.

### Compare canonicalized kernels with production observations

`make test-canonicalization` compares the active build with canonicalization, common subexpression elimination and explicit UB lowering. It exercises recurrent resets every 61 vectors and includes all 910 state floats in each observation.

### Check ordered floating reductions across kernel widths

`make test-reduction-order` checks strict LLVM reductions and the result of adding 16777216, 1, negative 16777216, 1 followed by zeros in f32 order. It rejects untested widths and fast math flags.

### Reject undefined shuffle selections in generated kernels

`make test-shuffles` audits fixed width shuffles before optimization. Each selected index must reference a defined operand within its declared width. This checks masks and literal operands, not arbitrary data flow.

### Compare device pointer spaces with outlined descriptors

`make test-address-spaces` checks the current generic address convention for outlined synthesis and Adam descriptors and rejects pointer integer round trips or implicit space changes. It does not launch a GPU kernel.

### Report native decode modes without opening media

`aaa decode-modes` lists the native default, independent display dimensions, rational frame cadence and optional native PCM output. It takes no paths and does not load a model.

### Document and exercise native process status meanings

Native CLI exit 0 means command completion. Exit 1 covers usage errors, malformed display options and failed operations including media reads. Exit 2 covers dedicated dimension, thread, PCM layout and target bitrate validation. Use the message to distinguish failures sharing a code. `make test-exit-codes` checks ten representative invocations.

### Recover native evaluation rows after interruption

Run `make native-evaluate RESUME=1` from the first invocation and repeat with the same directory and build after interruption. Only matching complete rows are reused. The ordinary directory lock remains mandatory. The local seals detect accidental changes and provide no authentication against deliberate replacement. Reused timing fields describe the original run.

### Cross check the serialized KAN marker at float boundaries

`make test-marker-abi` compares the training initializer, RGB and PCM analysis and native header inspection at slot 3455. The two neighboring float encodings must leave both edge corrections disabled.

### Count live spline basis visits by decoder stage

`make test-knots GALLERY=build/matrix TRACE_CLIP=sample-10s TRACE_RATE=100` writes 474 basis visit counts. Temporal counts share locations across ten outputs and coarse RGB shares across six. Each positive interpolation weight counts once, including a zero valued learned coefficient. The middle and fine RGB scales currently have no separate synthesis knots. The trace uses one worker.

### Pin a full native x86 stereo reconstruction

`make test-x86-fixture X86_STREAM=path/to/sample-10s_100.aaa` decodes the pinned control produced at 79392b5 under LLVM 23 on Linux x86_64. The fixture checks exact RGB and PCM hashes. A different stream cannot establish this regression result. Other CPU families require their own native executions.

### Test and document model compatibility by container release

`make test-release-models GALLERY=build/matrix` checks the current release contract against the stereo 100 kbps stream. AA10 used an earlier three scale representation with the same 4096 float count. AA11 introduced full RGB planes. Both require their matching historical decoder. Release `0.5.0-AAA12` expects AA12 revision 12, a 32 byte header and 4096 embedded f32 values. Slot 3455 identifies the spline extension. A raw `aaa10_weights.bin` has neither a stream header nor a release identity. Use the checkpoint digest and lineage for training compatibility. Run `aaa inspect` and `aaa packets` before decoding unfamiliar files for a detailed structural report. The native file decoder now checks both magic and revision before opening output files.

### Enforce numerical parity for representation preserving changes

For a representation preserving experiment use `make verify-numeric-parity BASELINE=build/control GALLERY=build/candidate`. With the same inputs, weights, metric versions and host, require identical joint packets and decoded PCM, per frame JSON metrics, RGB statistics and reported quality fields at recorded precision. Throughput and CPU can differ. RGB source and metric parity alone cannot prove decoded RGB byte identity. Use decoder byte comparisons for that assertion. Quality research can change outputs and must instead report signed deltas and actual rates. Kernel tolerances remain specific to each fixture.

### Check native data widths in generated target objects

`make test-abi-sizes` reads backend emitted constants for native structures and pointer widths. The 32 bit control is intentionally outside the supported ABI. This is an object layout check, independent of target execution.

### Compare serialized header and marker byte order

`make test-byte-order` checks stream and packet layout and the f32 KAN marker. Existing direct loads rely on little endian storage. The big endian control demonstrates why native word access there would require conversion.

### Exercise both host shims against independent layout fixtures

`make test-platform-shims` exercises pure LLVM shim functions for both layouts on the build host. It checks a nonuniform port and byte pattern without opening sockets. Actual OS integration requires that host.

### Distinguish incomplete model payloads from short headers

`aaa inspect` and `aaa packets` report header bytes when fewer than 32 are available. With a valid AA12 header they report the exact embedded weight count in bytes out of 16384. An intact model prefix does not establish packet completeness. `make test-model-prefix GALLERY=build/matrix` exercises both inspectors.

### Check documented commands against the native build

`make test-examples` checks simple inline and fenced examples for known Make goals before variable assignments and known native CLI subcommands. It does not execute examples, validate paths or parse general shell syntax.

### Measure waveform spline contribution on fixed joint packets

`make replay-pcm-edges verify-pcm-edges GALLERY=build/matrix` measures the trained PCM output spline contribution without changing the packet, temporal state or RGB reconstruction. Run replay first if using parallel Make. Positive gain in build/pcm-replay/pcm.tsv means higher full synthesis APSNR. These are objective waveform scores, not listening tests.

### Prune losing joint symbols after the first inverse coupling

`make test-pruning` checks the joint search against the full inverse, including ties and saturation. The partial path is valid only for scoring against the incumbent. The final selected vector always goes through both coupled KAN layers. `make verify-numeric-parity` checks complete control and bounded search matrices.

### Specify the shared Q12 rounding contract

For finite encoder steps in the supported range, multiply by 4096 in binary32, truncate toward zero and clamp to 1 through 65535. The stored unsigned Q12 step divided by 4096 drives recurrent feedback. The temporal KAN predictor instead rounds to nearest with half ties away from zero before narrowing to 16 bits. `make test-wire-rounding` checks both rules.

### Audit unaligned packet checksums on strict targets

`make test-strict-alignment` checks checksum address alignment independently of payload size and contrasts strict AArch64 code generation with a deliberately incorrect alignment annotation. The runtime sweep runs on the build host.

### Measure native RGB spline contribution on fixed streams

Run `make replay-rgb-edges GALLERY=build/matrix` then `make rgb-edge-report GALLERY=build/matrix` with the original native caches and checkpoint. `build/edge-replay/rgb.tsv` reports actual joint rates and active minus muted scores. The diagnostic zeros only slots 3456 through 3599 in a temporary decoder model. It measures the final head at fixed joint decisions. It cannot predict the effect of retraining without those splines. `EDGE_RATES` and `CLIPS` can resume missing rows. The report requires all 16.

### Retain native audio and video packet presentation clocks

`make source-presentation` writes `build/source-audit/presentation.tsv` in display order per native track, preserving the original packet ordinal. Multiply integer PTS and duration by the time base for seconds. Negative audio PTS records preroll. The final compressed packet can have a shorter duration. Run `make test-presentation` against all four MP4s.

### Detect gaps and overlaps on both native clocks

After `make source-presentation`, run `make audit-continuity` to validate each track in `PRESENTATION`. A single initial audio packet may end exactly at the declared start. The ledger must cover the full span without holes or overlaps. `make test-continuity` exercises eight corruptions.

### Gate native file decoding on the complete AA12 revision

The native file decoder rejects a revision other than 12 before opening output paths. `make test-decoder-version GALLERY=build/matrix` checks stale and unknown revisions while retaining both output files. `make test-decoder-parity` takes `REFERENCE_DECODER` and `PARITY_STREAMS`. It streams full RGB into a byte comparison while checking length and native PCM independently.

### Cross check packet audio presence against the stream clock

`aaa packets` now requires a zero rate when channels are absent, or a declared rate from fps to 4096 times fps for mono and stereo. Frame cadence must be 1 through 1000. The packet flags and sample fields must agree with this declaration. Run `make test-pcm-presence GALLERY=build/matrix`.

### Validate each packet against remaining native PCM capacity

`make test-packet-counts GALLERY=build/matrix` checks opposite trim changes that preserve file length. The corpus packet audit uses the original seekable PCM and 30 fps file encoder schedule. It limits future packets to 4096 samples per channel and verifies the current unpadded count before reading that interval. Standalone inspection without the source cannot establish this schedule.

### Measure stereo collapse and side signal retention

`make stereo-audit GALLERY=build/matrix` writes stereo.tsv from the complete stereo pairs. Power columns contain sums of squared left minus right values. A collapsed output has zero side power with nonzero source side power. Attenuated means at most 1% of the source power. Distinct means only that this test found neither condition. The projection is the signed cross product divided by source side power, with 1 for identity, −1 for a swap and NA for dual mono input. `make test-stereo` checks both arithmetic and classification.

### Track native PCM peak error over packet time

`make pcm-peaks GALLERY=build/matrix` produces pcm-peaks.tsv. Frame, absolute sample position per channel and channel index start at zero. Signed error is decoded minus reference. Equal magnitudes select the first interleaved sample. Running peak includes the current frame. `make test-pcm-peaks` checks clipping extremes, ties and a partial final interval.

### Exhaust Q12 interval endpoints at normalization boundaries

`make test-interval` probes the first and last code on each side of every Q12 split. The zero interval contains floor(width / 4096) times p0 integer codes. The one interval gets the remainder. The regression test also links a deliberately wrong inclusive comparison.

### Verify terminal range flush length and exact consumption

`make test-flush-size` checks the complete range suffix and matching read position. An empty range stream needs five bytes. Each extra byte pending behind the initial cache byte adds one to the terminal output. The fixture tests sufficient capacity only.

### Stress deferred range carries at byte capacity boundaries

`make test-carry` runs 68 synthetic pending digit cases including zero writable bytes. A carry advances the FE lead to FF and turns deferred FF bytes into zeros. Without a carry those digits remain FF. The check validates the write boundary and cache transition only.

### Measure probability rounding cost in the live joint range decoder

`make test-redundancy GALLERY=build/matrix TRACE_CLIP=sample-10s TRACE_RATE=100` writes a round.tsv trace. For neural decisions only, expected bits sum binary KL from Q12 mass to interval mass. Observed bits sum log2 of their ratio for the actual outcomes. These measure integer split rounding after prediction, excluding model quantization, bypass symbols, termination and framing.

### Trace the adaptive reference context before and after coding

`make test-context GALLERY=build/matrix TRACE_CLIP=sample-10s TRACE_RATE=100` writes context.tsv alongside the other joint traces. Rows are indexed by packet and include reference positions, width and initial and final checksums of the adaptive state. These are debugging fingerprints. Collisions are possible. The regression also compares reconstructed symbol arrays directly.

### Record separate peak resident sizes for native evaluation

Set `PROFILE_RSS=1` on `make native-evaluate` for a separate profiled run. `make resource-peaks GALLERY=build/profile` then writes resources.tsv with byte peaks for each codec process. FFmpeg and pipeline buffers outside those processes are excluded. `make test-resource-peaks GALLERY=build/profile BASELINE=build/control` expects corresponding full sample-10s at 100. Keep profiled and plain runs separate because they use distinct executable digests.

The native source audit recognizes the second verified sample-10s AAC decode only for the exact MP4 and PCM digests recorded in the Makefile. The pinned Linux stereo peaks are −2627, 2286, −2755 and 2642. The original extrema remain supported. A changed buffer with the same alternate extrema fails the digest check. For comparisons, require identical inputs.tsv digests across runs.

### Regularize excess endpoint power in the fitted RGB KAN

At model finalization the enabled RGB synthesis head receives a common gain based on excess endpoint power. If the mean squared outer coefficient exceeds the corresponding interior mean by d, the gain is 1 / sqrt(1 + (64d)^2). Otherwise it is 1. This adjusts a fitted bank of spline edges without changing joint decisions or the decoder. Run `make test-excess` for analytical fixtures. Use `make test-excess-files BASELINE=build/control GALLERY=build/matrix` on matching full matrices to check serialized coefficients against the reference head and verify every other stream byte and all decoded PCM. The corpus gain was largest at 250 kbps and small at 100. Both low 4K rates still exceed target.

### Require agreement between frame kind and reference entropy mode

`make test-reference-flags GALLERY=build/matrix` checks the current AA12 encoder convention in `aaa packets` and the corpus auditor. The reference coder flag must agree with the packet kind even when the checksum is valid.

### Require history before temporal prediction

Run `make test-temporal-prerequisites GALLERY=...` to check reset and predictive packet history. Both packet inspection and the trace reader reject motion on a reset.

### Verify the joint range initializer

`aaa packets` and the trace reader check the five byte initializer before counting a packet. `make test-range-prefix GALLERY=...` tests the size and leading byte independently.

### Locate the first failing AA12 packet

`aaa packets` prints a one based packet number on standard error when a packet fails. At premature EOF the number identifies the next expected packet. `make test-packet-ordinal GALLERY=...` checks the diagnostic.

### Replay full joint entropy scales with guarded extents

Build `make build/entropy_audit` and run `build/entropy_audit file.aaa` to replay a capture with its embedded parameters. The verifier tracks the ten shared coordinates when present, three full RGB scales and both native PCM scales on one range state. `make test-scale-extents GALLERY=...` exercises the four source layouts. The quick `aaa packets` path skips entropy replay.

### Expose exhaustion in native entropy replay

`make test-range-exhaustion GALLERY=...` exercises short joint payloads. Only the deep audit emits the exhaustion diagnostic. The playback decoder retains its existing fallback.

### Reject trailing bytes inside a joint range stream

`make test-range-surplus GALLERY=...` distinguishes bytes left inside the entropy stream from a trailing packet. The verifier requires exact consumption once per joint vector.

### Require the canonical final interval endpoint

AA12 terminates each joint stream at its arithmetic interval lower endpoint. `make test-range-terminal GALLERY=...` validates zero residual independently of input exhaustion, byte count and the container checksum.

### Compare predicted residual cost with emitted joint bits

`make test-residual-cost GALLERY=...` writes `build/entropy/residual.tsv` after complete replay. Columns distinguish ideal probability cost, actual interval cost and the complete coded vector in bits. Set COST_RATES to restrict rates and COST_DIR to isolate reports. `build/entropy_audit file.aaa --cost` prints the underlying decisions aggregated per packet.

### Estimate rare escape events from the joint entropy prior

`make test-escape GALLERY=...` adds eligible symbol counts, expected escapes and observed escapes to the cost report. Expected counts are sums of conditional probabilities over visited neural innovation contexts. They exclude the reference predictor alphabet and row skips.

### Train causal KAN edges for joint zero token probabilities

`make test-prior-learning test-prior GALLERY=...` tests the spline gradients and packs and unpacks complete captures at all four rates. `build/prior_replay pack input.aaa output.kan` writes a private experimental file with revision 1263538177. Restore with `build/prior_replay unpack output.kan restored.aaa` before normal decoding. Both destinations must be new files. The model learns from already coded decisions with no side information. Same build replay only. Floating point interoperability across hosts remains unverified.

### Separate startup and steady joint entropy costs

After `make test-residual-cost GALLERY=...`, run `make test-entropy-phases` with the same COST_DIR. The phase report compares predicted and emitted bits and the per packet residual. Reset and first prediction phases are separate from steady predictions, even when resets are adjacent.

### Calibrate rare continuation logits inside the joint KAN prior

Use `make prior-quality GALLERY=... PRIOR_MODE=pack-tail COST_DIR=build/tail` with the complete native 30 fps corpus to compare actual packed rates against source quality. The source metric columns reflect exact reconstruction of the AA12 file. For one stream use `build/prior_replay pack-tail input.aaa output.kan` and `build/prior_replay unpack output.kan restored.aaa`. Private revision 1263538178 adds learned unary continuation corrections. Existing playback requires the restored file. Shared bitrate allocation and the native source resolution and clocks are unchanged.

### Exercise real cross revision entropy fixtures

`make test-prior-format GALLERY=...` regenerates both private fixtures from the complete stereo 100 kbps stream. Unpack accepts only the two experimental versions. The regular decoder remains on AA12.

### Measure joint context transfer between latent scales

`make test-context-transfer GALLERY=...` creates shared and isolated reports under COST_DIR plus transfer.tsv. Positive saved_bytes means the shared state used fewer bytes. Both variants retain one uninterrupted arithmetic stream per packet. The isolated version is a measurement fixture only.

### Cache nondominated joint stream candidates

Build `make build/portfolio_cache`. Supply one clip at a time as whitespace separated rows of ID from 0 through 63, full file bytes, VMAF, NEG and audio PSNR. Use a constant zero for the last field for a video only source. The cache emits surviving IDs in order. `make test-portfolio-cache` covers online insertion and rejection.

### Select a complete joint stream under an exact byte cap

Pass the exact total byte allowance to `build/portfolio_cache` to emit SELECT with the winning ID and byte cost, or INFEASIBLE. At 30 fps the 100 kbps ceiling is 125000 bytes over 300 packets and 126250 over 303. No individual packet is spliced or truncated.

### Protect native waveform quality during portfolio search

With `build/portfolio_cache BYTES protect` supply the minimum of mix and channel PSNR changes as the final column. For video only use zero. The pcm_margin Make rule computes this coordinate from aligned source metrics and rejects a track layout change. `make test-wave-selection` exercises sensitivity at the audio floor.

### Score perceptual shortfalls at every packet

`make test-packet-loss GALLERY=...` checks every source at the 100 setting. The LLVM reducer takes frame index, VMAF and NEG in display order starting at zero. It prints count, both means and both RMS shortfalls. Smaller shortfalls are preferred.

### Search nonmonotone joint rate ladders by measured file size

`make joint-offers BASELINE=... GALLERY=... COST_RATES='100 250' COST_DIR=...` requires paired native benchmark directories with complete files, per frame JSON and measured results. choices.tsv gives exact cap, ID and source rate, plus the selected measured scores. IDs alternate baseline and trial in COST_RATES order. An INFEASIBLE row means no tested option met every constraint. The baseline at the requested setting supplies the score floors even if it exceeded budget.

### Verify packet resets across learned range retries

Build `make build/aaa_live test-live-retry` to exercise direct cost feedback. Use only native file encode and decode with this private revision (1263538178). Every trial starts with three fresh learned edge banks for joint occupancy and continuation depths. Use `prior_replay unpack` to restore AA12. Quality and budget acceptance are separate checks.

### Reject out of domain absolute reference coordinates

Run `make test-reference-bounds`. Deep entropy verification checks AA12 absolute coarse reference activations before narrowing to i16. This check applies to the offline auditor and prior repacker. It does not change the public playback path.

### Validate neural deltas before addition in deep replay

`make test-delta-bounds` exercises the predictive decoder in the deep checker. It accepts representable cancellation and rejects sums outside signed i16 before conversion. The permitted residual depends on the neural prediction. This is independent of the absolute reference check.

### Keep rare Q12 paths nonempty during repeated normalization

Run `make test-range-chain test-interval` for synchronized range partitions. For widths below 4096 the two peers use the same bounded Q12 product. Old decoders lack this correction on pathological rare sequences. The ordinary split is unchanged.

### Forecast final joint bytes from observed step saturation

After `make wire-rates packet-audit`, use `make test-forecast forecast-cost` on the same native capture. The offline forecast.tsv gives spent, projected remaining, projected final, nominal final and actual bytes for every packet. Only the last column uses final measured size. The estimator expects 30 fps AA12 with its 16416 byte header. Predictions are diagnostics and cannot guarantee a cap.

### Validate the final frame count seek before writing

`make test-count-seek` exercises output positioning. Seekable files require a successful final frame count patch. A FIFO keeps a zero count and ends immediately after the last packet. If a file loses seek support after initialization, discard the incomplete output.

### Report output errors before declaring an encode successful

Use `make test-output-drain` to check delayed write failures. File encoding now returns failure on incomplete header or buffered output errors. Discard partial files on failure. Successful close does not promise durability after power loss.

### Distinguish complete RGB input from a partial final frame

`make test-rgb-eof` exercises native planar reads. File encoders now require complete triples of RGB planes through EOF, a matching known frame count and a clean input stream. Unknown length pipes can still end exactly between frames.

### Size packet inspection buffers after validating lengths

`make test-packet-allocation` exercises the packet inspector over all native rates. Payloads up to 16416 bytes reuse model scratch after setup. Larger validated bodies reuse a dynamically grown buffer until the walk ends. The existing 16777200 byte payload bound remains in force.

### Check coefficient exponents before packet walker callbacks

Use `make test-packet-weights` to verify the common packet preflight. The packet walker rejects nonfinite embedded coefficients before neural setup, including private repacking. The `inspect` command remains a descriptive diagnostic for damaged models. It is not an acceptance check.

### Bound deferred carry work by writable capacity

`make test-carry` exercises deferred byte propagation into full and partial buffers. A flush performs at most one leading store and a bounded fill. Pending digits past capacity are discarded without walking them. The position remains capped as before.

### Learn residual signs from shared causal KAN history

`make test-prior PRIOR_MODE=pack-sign` tests revision 1263538181. It learns sign probabilities from decoded neighbors and past decisions in the shared joint traversal. `build/prior_replay pack-sign source.aaa file.kan` writes the research format. Use `build/prior_replay unpack file.kan restored.aaa` before playback. The isolated scale control uses a separate revision.

### Separate the innovation KAN from token occupancy

Use `make test-prior PRIOR_MODE=pack-role` or `build/prior_replay pack-role source.aaa file.kan` for private revision 1263538182. The token and innovation roles have independent causal state while still sharing one packet, one vector and one range coder. Use `unpack` before native playback. This research revision includes the sign and continuation changes.

### Reinvest KAN entropy savings in offline joint quantizer selection

Run `make live-evaluate LIVE_GALLERY=build/feedback` using the same checkpoint as the native control. Then `make packed-offers BASELINE=build/matrix GALLERY=build/feedback PACKED_DIR=build/picks` writes the verified candidates, receipts, choices and selected private streams. Use a new output directory. `COST_RATES` controls the ladder. Even candidate IDs come from the control and odd IDs from feedback. Each budget can use a different source rate. Decode selected files via `prior_replay unpack`. Keep the original reports for the linked metric JSON. Repacked rows inherit quality only after byte recovery and omit timing. This is an offline search over measured quality. It protects VMAF, NEG and native waveform scores, with no RGB PSNR or SSIM floor. Infeasible targets produce no file. The normal encoder stays on AA12.

### Score sustained native quality losses

Set `SUSTAINED=1` for joint or packed offers to penalize one second of persistent VMAF or NEG loss at 30 fps. Shorter sequences retain RMS. The default score, measured means and hard audio floors stay unchanged.

### Bound native search before capture or replay

`SEARCH_LIMIT` defaults to 32 complete candidates across the requested clips, counting both sides of each rate comparison including when preparing feedback captures. Use `make search-budget` to preflight the same `CLIPS` and `COST_RATES` as the search. The absolute maximum is 256 candidates across four clips.

### Require complete synthesis before admitting packed offers

`make packed-offers SYNTHESIS=1` validates every candidate before selection and stores side, source stem, frame count, RGB and PCM bytes and checkpoint digest in `synthesis.tsv`. It needs both complete galleries with their original PCM and evaluated weights. `make test-synthesis GALLERY=…` takes a private feedback gallery.

### Reuse both neighbors of a measured winning request

Use `make bracket-rates PACKED_DIR=… SEARCH_CLIP=video SEARCH_TARGET=100` for interior requests on either side of the selected source rate. `bracket-evaluate` runs these requests with the same encoder into a fresh `BRACKET_DIR`. Recheck inputs, pack and rescore before selecting. An infeasible prior choice has no reusable bracket.

### Probe discontinuities in measured entropy cost

`make jump-rate PACKED_DIR=… SEARCH_CLIP=video SEARCH_TARGET=100 JUMP_SIDE=feedback` returns at most one new request. Without a crossing or reversal the absolute difference in bytes per requested kbps divided by the sum must exceed 0.125. `jump-evaluate` creates a fresh `JUMP_DIR` and runs the chosen encoder. The requested rate is a probe, never an admission decision.

### Estimate the incremental packet cost of predictor resets

`make reset-prices GALLERY=… COST_DIR=…` reads `wire.tsv` and `packet-trace.tsv` and publishes `resets.tsv`. Prices exclude the model and first reference. Each row reports the measured reference, prior eight packet mean, signed difference and preceding payload size. Short history fails closed.

### Learn reference share from completed joint groups

`make reference-shares GALLERY=… COST_DIR=…` writes `shares.tsv` from the packet trace. Prediction precedes observing each complete group. The first estimate assumes equal packet sizes. Add `next_offset` to the last actual share to obtain the next forecast, clamped to the unit interval. Each file starts with fresh spline weights.

### Reserve future joint references before allocating inter bytes

`make reset-reserve GALLERY=… COST_DIR=…` writes `reserve.tsv` for native 30 fps AA12 groups. The offline planner deducts the model prefix once and uses only closed groups to forecast the next reference. The debt column reports a shortfall even when no discretionary bytes remain. Reference estimates do not guarantee a future fit.

### Separate offline and causal quality comparisons

For a homogeneous run declare the allowed future access with `make capture-mode FUTURE_FRAMES=0 PREPASSES=1 FINAL_MODEL=1 GALLERY=…` for native file fitting. `make compare-mode BASELINE=… GALLERY=… MODE_DIR=…` writes either `offline.tsv` or `causal.tsv` and rejects cross class pairs. Declare all three fields zero only if no future samples, earlier pass or retrospective weights are used. This is a declaration bound to a result digest, not an audit of implementation.

### Update a single rate multiplier after each complete feedback offer

`make tune-offers GALLERY=… TUNE_DIR=… SEARCH_CLIP=sample-10s SEARCH_TARGET=100 TUNE_STEPS=1 SYNTHESIS=1` starts from an evaluated private feedback stream. The online update runs once per completed encode in the offline search. It multiplies the shared request by 0.98 times the ratio of capacity to measured bytes, limiting changes to one eighth with a one kbps minimum step. Inspect `path`, `offers`, `decision` and optional `selected.kan` in the new directory. Unpack the private file before AA12 playback. One to four additional captures are supported.

### Exercise every uneven PCM token length through KAN fitting

`make test-pcm-tails` tests both analysis scales and online audio gradients at all eight terminal lengths with distinct mono and stereo signals. It also checks that the two output arrays stop at the rounded token boundary.

### Compare sparse coupling splines against a dense vector oracle

`make test-basis-sums` checks the trained coupling basis on a binary grid from negative one to one. It tests cell bounds before indexing, so an invalid edge cannot turn into an out of bounds read in the oracle.

### Check signed zero through joint analysis and synthesis

`make test-zero-sign` runs the native joint encoder and inverse with every zero sign mask over six visual and four PCM coordinates. Comparisons use byte identity to detect otherwise invisible state changes.

### Verify every lane of the actual joint distortion reduction

`make test-joint-reduction` compares the search kernel to a scalar distance calculation on decoded outputs. It covers the ten lane horizontal sum, all individual coordinates and every combination of visual and waveform errors.

### Exercise AA12 prefix reads across cache line offsets

`make test-unaligned-prefix GALLERY=…` needs the public sample-10s capture at 100. It checks the prefix reader across every byte position in a 64 byte line, including incomplete model reads at unaligned addresses.

### Verify PCM phase routing in both directions

`make test-phase-lanes` checks L0 L1 R0 R1 synthesis rows against the L0 R0 L1 R1 memory layout, mono omission of right lanes and the reverse training mapping.

### Check nonlinear PCM skip gradients numerically

Run `make test-skip-gradient` to compare the synthesis skip gradient with finite differences for every knot.

### Vectorize native RGB plane sums with exact integer widening

The MLIR plane mean uses 32 byte blocks with an integer reduction. Only the last incomplete block needs a mask. This changes no packet fields.

### Check partial RGB blocks against a protected page

`make test-masked-planes` exercises every remainder around the first three 32 byte block boundaries.

### Bound RGB mean drift across four lane widths

`make test-mean-widths` checks every native plane. The output lists planes and host clock ticks for the scalar and 32 lane paths.

### Check scalable RGB reduction lowering on SVE and RVV

`make test-scalable-mean` uses LLVM backends for AArch64 SVE and RISC V vectors. It requires no cross linker.

### Validate RGB spline input derivatives including knot conventions

`make test-spline-jacobian` uses central differences between knots and outward differences at knots, taking the positive side at zero. It tests the RGB residual branch before mixing in the other branches.

### Compare partial entropy rollback with full replay

`make test-live-retry` now covers both discarded full probes and speculative suffixes at all 4095 interior cuts. The snapshot experiment is confined to the test.

### Report versioned parameter spans and KAN edge strides

Run `make build/edge_header` and `build/edge_header inspect < capture.aaa`. The first row identifies the revision. Region rows use half open float indices including padding. Edge rows give ID, first float, knot count, stride and presence of any nonzero bit pattern. This inspects the header only. It supports KAN AA12 and the five private prior revisions.

### Store only present KAN curves in a private model envelope

`build/edge_header pack < capture.aaa > capture.kse` emits private KSE1. `build/edge_header unpack < capture.kse > restored.aaa` reverses it before the original decoder. Use only successful complete output and compare the restored stream. The wrapper preserves the packet suffix opaquely. A fully active model costs 19 extra bytes, so keep the original whenever smaller.

### Reject incomplete PCM samples before joint encoding

`make test-short-modalities` checks both RGB and PCM inputs including FIFOs. An incomplete channel tuple is an error even if earlier complete samples were available.

### Refuse empty packets on declared audio tracks

`make test-track-duration` covers aligned EOF before the final packet and the last packet capacity. A track must cover every video packet when audio is declared. This uses packet coverage and permits unequal final durations within that capacity.

### Propagate incomplete model writes from every file path

`make test-model-writes` checks initial serialization, fitted model replacement and training output. A failed write can leave a partial file. Only successful exits denote usable results.

### Learn escaped magnitude lengths with causal KAN priors

For offline use, `make pack-smallest AA12_INPUT=input.aaa PACK_OUTPUT=output.kan` tests role and escape priors, checks both inverses and publishes the smaller file. Ties retain role. Restore through `build/prior_replay unpack output.kan restored.aaa`. Revision 1263538185 is private. The additional work includes two pack passes and two unpack passes.

### Reserve variable model bytes before accepting a joint stream

`make budget-edges EDGE_INPUT=capture.kan EDGE_OUTPUT=chosen CAP_BYTES=126250` prints mode, cap, model bytes including optional wrapper, packet allowance, joint packet bytes and remaining bytes. Negative remaining bytes fail without publishing. In sparse mode unpack KSE1 before the original inverse. Dense output is the unchanged input. Supply a complete validated capture.

### Observe each optimizer call and validate its applied rate

Run `make observe-training TRACE_DIR=build/first` with full native media. The directory must be new. TSV columns are step, call site, applied rate and diagnostic fingerprints of the weights, first moments and second moments. Site 1 is PCM, 2 is RGB, 3 is recurrent and 4 through 9 cover the inter and reference entropy updates in coarse to fine order. `make verify-training-rates TRACE_DIR=build/first` checks every step.

### Record LLVM and MLIR versions and executable identities

`make llvm-versions` writes build/llvm.tsv. Set LLVM_REPORT to archive a separate tool identity record for an experiment.

### Validate one consistent LLVM installation

`make check-llvm` captures and validates the installation. `make check-llvm-record LLVM_REPORT=...` checks an existing manifest against the current files. This strict diagnostic expects the four tools under a single resolved bin directory.

### Exercise the actual MLIR lowering pipeline before benchmarks

`make probe-mlir-passes` checks the configured MLIR_PASSES against the neural module without assembling a binary.

### Diagnose native KAN compilation through execution

`make native-doctor` reports where setup, lowering or execution fails. It needs no media and leaves the normal build directory intact.

### Separate native objects by target triple and CPU

`make variant-build` links under build/targets/TRIPLE/CPU. `make variant-objects TARGET_TRIPLE=aarch64-unknown-linux-gnu ARCH_CPU=generic` compiles without a target linker. Override VARIANT_ROOT to move the tree.

### Measure continuous joint coupling inversion on accepted frames

Use `make capture-joint GALLERY=...` with a complete control outputs.sha256, then `make inverse-audit`. Capture needs a new JOINT_RECORDS directory. Frame records contain the source summaries, ten integers, origin, linear parameters and learned coupling knots in native byte order. Video only streams have no audio conditioned origin and produce zero records. The audit reports clip, rate, coordinate count, peak and RMS error before mean expansion.

### Measure nearest rounding separately from joint refinement

`make rounding-audit` prints clip, rate, coordinate count, initial and refined RMS and improved frame count. The per coordinate TSV adds the mean target and unrefined reconstruction after the accepted origin. It checks the joint squared error per frame, allowing individual lanes to trade error.

### Separate temporal prediction error from integer reconstruction error

`make prediction-audit GALLERY=...` checks capture hashes and consumes the control packet trace. The last two columns are the inter coordinate RMS before and after receiving innovations. Reference frames update the replay state and are excluded from these errors. The temporal file adds reset and predicted origin to the rounding columns.

### Identify poorly constrained latent intervals between resets

`make latent-coverage GALLERY=...` groups accepted decoder updates by reset. The .coverage tables identify intervals with no hits, fewer than four hits, or a normalized determinant below 0.0001 despite at least four hits. These diagnostic thresholds flag weak supervision. Shared knots may also receive gradients from adjacent intervals. The replay columns 11 and 12 are segment index and right coefficient.

### Check independent training trajectories at every Adam update

`make repeat-training` runs two fresh passes. `make compare-training-replay TRAIN_RUN_A=... TRAIN_RUN_B=...` rechecks saved trajectories. `make test-training-replay TRAIN_PLAIN=...` also requires ordinary training outputs named CLIP.bin including video for mutation controls. Fingerprints are diagnostic word hashes. Final models are compared in full. This establishes repeatability within the tested build.

### Estimate storage for full native comparisons

Run `make estimate-space SPACE_DIR=build` on the destination filesystem. COST_RATES defaults to the four benchmark rates. The estimate assumes piped decoding, 4096 bytes of metrics per frame plus 65536 per row, requested stream rates and a 64 MiB SPACE_RESERVE. Increase the reserve for rate overshoot. A size match does not verify input content. SPACE_LIMIT supplies a test capacity in bytes.

### Stream benchmark synthesis into separate byte counters

`make bench` retains the stream and counts both outputs in pipes. `make test-bench-count BENCH_CAPTURE=...` checks an existing AA12 300 frame 4K capture and early failure. Use ordinary decode for retained raw output.

### Bind trial inventories to programs and measured outputs

Use make inventory-trial then verify-trial with GALLERY, TRIAL_PROGRAM, TRIAL_FLAGS and optional BENCHMARK_PATCH. Archive the resulting trial.tsv with the original outputs and executable. Verification independently recomputes the index and requires empty PCM only on the silent source.

### Identify unclaimed gallery outputs without deleting files

make check-orphans GALLERY=... lists unexpected native streams, measurement files and row receipts and fails without cleanup. Pair with verify-trial to detect missing files.

### Collect every streaming benchmark exit status

bench-count reports the decoder, RGB counter and PCM counter statuses even on failure. Set BENCH_STATUS to a fresh file for a TSV receipt. The independent byte checks still reject incomplete output after successful process exits.

### Reuse verified read only native corpus files across trials

make share-references BASELINE=... REFERENCE_VIEW=... verifies and hard links a read only MEDIA corpus. Use the resulting directory as MEDIA in sibling experiments on the same filesystem. File modes prevent ordinary writes. Owners can still change permissions, so keep comparing input hashes.

### Relink native programs when the driver or library search changes

make test-link-identity checks link.identity in BUILD_DIR. It covers the driver and its default ld plus environment search settings. Explicit flags remain in native.flags. Alternate linkers behind wrappers and individual libraries are outside this digest.

### Propagate optimizer settings to auxiliary native objects

Run make test-aux-flags to check optimizer invalidation for the range audit, entropy model, spline prior, mean width and both cleanup probes in an isolated directory.

### Verify a native checkout and media paths containing spaces

make test-space-paths GALLERY=... needs a reference outputs.sha256 containing video_100.aaa and video_100.pcm plus the same GALLERY_WEIGHTS. It tests spaced working directory and native CLI paths. Keep relative BUILD_DIR simple because Make still splits target names.

### Reject invalid gradient words before optimizer mutation

make test-gradient-guard checks the observer. make observe-training stops with exit 65 on a nonfinite gradient before changing optimizer state. Finite training retains the six field trace format.

### Detect binary32 Adam updates lost before projection

After observe-training TRACE_DIR=build/first, run make observe-stalls. Each lost row contains index and original weight and step bits in hex. The following step record contains optimizer step, call site, active count, zero deltas and stalled deltas. verify-stalls checks the record totals and exact reference training states.

### Measure local and cross modal gradient conflict at identical weights

With build/first as the reference trace, run make observe-conflict and verify-conflict. The pairs file reports step, site (1 PCM or 2 RGB), negative dot indicator, overlapping and opposing coordinates, squared local and incoming norms and dot product. The incoming contribution includes the effects of floating point accumulation. Only the original joint gradient reaches Adam.

### Bound cadence verification storage with synchronized pipes

make test-sampling-storage SAMPLING_CAPTURE=... runs the native cadence regression with a per file size limit and checks cleanup after a short header. Use a full 303 frame AA12 stereo stream. The default gallery input remains read only.

### Check every sparse presentation instant against full native RGB

Run make check-sparse-display DISPLAY_STREAMS=... DISPLAY_RATE=100 on native AA12 captures. The comparator reads the whole original timeline and every 45th RGB observation at full size. make test-sparse-reader tests shifted, incomplete and excessive data.

### Verify uninterrupted native audio beyond the last display request

make test-display-audio GALLERY=... uses outputs.sha256 from native reference decodes. Set DISPLAY_STREAMS and DISPLAY_RATE to select the AA12 captures. Both sparse display cadences must independently match the complete PCM including final samples.

### Isolate the effect of RGB mean subtraction during KAN fitting

make isolate-centering disables RGB mean subtraction while preserving the original gain and KAN update. The diagnostic build uses a fresh ABLATION_DIR under build, the original GALLERY_WEIGHTS and a link to MEDIA. Run native-evaluate in that directory with GALLERY=build/matrix and RATES="100 250 3000 10000", then make isolation-report in the original checkout with GALLERY pointing at the result and BASELINE at the matched AA12 matrix. It requires all rates, input hashes, the same model and all four sources. Columns report candidate minus baseline means, including three audio sources, and counts of simultaneous VMAF and NEG gains or losses.

### Measure visual analysis spline contribution before joint coding

make isolate-rgb builds the visual analysis control with unchanged PCM analysis. Use isolation-report as for isolate-centering. Use the full joint analysis in production. The control cannot isolate decoder behavior because the encoder refits the shared representation.

### Isolate PCM analysis without splitting the joint stream

make isolate-pcm builds an attribution experiment with the visual analysis residual intact. Use isolation-report and verify the silent source as the negative control. The fitted video can change because both inputs affect one vector.

### Attribute distortion around a moved joint reference

Use make isolate-placement and score it as for isolate-centering. Run packet-audit on both AA12 matrices then test-placement with BASELINE and GALLERY. The resulting placement.tsv includes total packet byte differences and mean VMAF and NEG deltas in each interval. Whole file refitting may change even earlier predictions. This control measures the full change including rate feedback.

### Reverse both continuous joint KAN maps

Run `make test-coupling-vjp JOINT_RECORDS=path` on capture-joint records. The six columns give source, rate, total entries, smooth entries checked numerically, maximum difference and inverse composition error. The MLIR routine coupling_back takes original and mixed features, fixed weights and an in place cotangent. Pass zero for analysis or one for inverse synthesis. Internal knots use the right derivative and the endpoints have zero spline slope. Tests exclude knot crossings only from the numerical estimate.

### Backpropagate normalized PCM errors into synthesis features

Run `make test-pcm-vjp JOINT_RECORDS=path` with the four rates from capture-joint. It extracts the actual continuous decoder computation and probes 48 feature configurations per model. Output columns are clip, target, derivative count and peak absolute error. The backward pass takes four prepacking sample cotangents and returns six feature cotangents. This diagnostic does not modify the accepted model.

### Differentiate visual modulation of audio analysis

Use `make test-modulation-vjp JOINT_RECORDS=path` for the Jacobian of the video conditioned audio encoder. The first six inputs are visual summaries followed by four audio preactivations. Both modulation projections use the production FiLM implementation and the original analysis spline. The reverse calculation treats the weight bank as constant.

### Exercise the identity schedule against native decoding

Use `make test-identity-schedule JOINT_RECORDS=path` with accepted native packets. IDENTITY_RATES defaults to 100. The test forces a request at 30000/1000 through latent decoding, field fitting, scheduling and exact anchor rendering. Any length or byte difference fails. The default client retains its native shortcut.

### Return centering errors to pooled RGB and PCM features

The MLIR center_backward routine accepts a pooled summary, ten summary cotangents and the gradient on centered features. The visual span starts at zero, the audio span at six. Run `make test-center-backward` for the continuous centering adjoint and its aliasing tests.

### Index repeated source frames before joint prediction

Run `make index-latents FRAME_INDEX=path` in a fresh directory. Each TSV row contains the zero based frame, a local fingerprint of the three continuous feature tensors and six pooled values. The pairs file lists equal fingerprints. The matches file requires byte equality of the source RGB as well. Treat the key as a candidate lookup only. Audio stays out of the source frame equality decision.

### Screen source partitions for shifted visual overlap

After index-latents, run `make split-neighbors` with FRAME_INDEX and the three source-splits role lists. Rows give both clips, their zero based offsets, length and maximum RMS between visual summaries. The eight frame threshold screens for overlap at a common cadence. Confirm flagged runs using the originals. It complements exact RGB and PCM hash checks.

### Differentiate the widened joint zero interval

Use `make test-zone-slopes` for relax_s2. Given a finite residual, positive quantization step and a transition radius in step units, it returns a continuous reconstruction and derivatives with respect to residual and step. Radius is limited to 1/2048 through 1/4. The zero boundary corresponds to the standard recurrent quantizer. The native coder still uses exact integer decisions.

### Check convergence against the actual recurrent quantizer

Run `make test-quant-convergence` for the dense signed lattice sweep. Columns give radius, tie count, other mismatches, total absolute error outside ties, and integrated derivative. The compact transition remains halfway at a tie while the transmitted code uses hard rounding.

### Check all RGB output bias derivatives

Use `make test-rgb-bias JOINT_RECORDS=path` to compare all six biases against twelve sample responses. The forward and reverse slices come from the current RGB decoder. The unit response check removes loss weighting while preserving the mean subtraction and all spatial dependencies.

### Give concurrent playback tests private listeners and outputs

For concurrent tests, build once with `make build build/test_listener` and then launch independent `make test-net` invocations. The test server listens only on loopback at a kernel assigned port. Clients use the unchanged native program. Test logs are printed to the invocation's output and per run storage is temporary.

### Verify native mono and stereo gradient routing

Use `make test-channel-gradients JOINT_RECORDS=path` to verify supervision and partial tail masks independently of the fitter. It prints clip, nominal rate, derivative count and maximum error. Unlike the spline coefficient check, it compares the dense and linear projections using a separate waveform loss for each channel layout.

### Measure precision loss in the joint coupling bank

Run `make joint-precision JOINT_RECORDS=path` to measure storage sensitivity with the current joint encoder and decoder. changes counts different integer coordinates. RMS compares newly selected inverse features to the original continuous target. peak_fixed holds the accepted symbols constant. The experiment uses independent snapshots and does not accumulate state drift.

### Locate persistent discontinuities in the ten joint coordinates

Run `make joint-cuts JOINT_RECORDS=path` to report candidate frame, immediate distance, within side maximum and span distance. Both distances must exceed 1.5 times the local maximum, and the jump must exceed 1/64. The four observations on each side require lookahead. test-cut-joins uses complete sources joined in feature space and resets only record indexing. Treat these candidates as diagnostics.

### Choose diverse full frame supervision examples

Run `make select-supervision TRAIN_CLIPS="video sample-10s" JOINT_RECORDS=path SUPERVISION_DIR=newdir` with training sources only. Each file contains selection rank, zero based frame and worst remaining Euclidean distance. Use the matching complete RGB frame and native PCM interval together. Full encoding and quality measurement still use every frame.

### Keep only failed RGB replay metric logs

On a failed replay-rgb-edges measurement, inspect the row's .metrics file in EDGE_DIR. It is removed when that row passes all validation and publishes the normal combined log. Run `make test-replay-retention GALLERY=path` with a complete AA12 video_100 capture to exercise failure and retry.

### Forecast uncertainty in each joint coordinate

Use `make forecast-risk JOINT_RECORDS=path GALLERY=control RISK_DIR=newdir` with the capture records, output hashes and packet trace. The full traces list frame, coordinate, prediction, observed absolute innovation and previous magnitude. Each post reset estimate starts at 1/64. The summary compares RMS errors with the fixed and delayed controls for each coordinate.

### Predict inverse error from position within a quantization bin

Run `make bin-risk JOINT_RECORDS=path BIN_RISK_DIR=newdir`. Signed bin positions span negative one half to positive one half in step units. Per frame rows give frame, lane, offset, then observed, predicted and position blind absolute inverse error for plain rounding and for the refined choice. The summary reports RMS prediction errors by quarter.

### Expose requested and resolved display geometry

Build `make build/aaa_query` for native client diagnostics. Pass the usual decode arguments. AAA_REQUEST on stderr reports source width, height, fps, requested width, height, rate numerator, denominator, resolved width, height, rate numerator, allocated sampling bytes and scheduler flag. Zero request fields indicate inherited values. The reported allocation excludes the ordinary decoder context.

### Measure joint entropy sensitivity to knot learning rate

Run make entropy-sensitivity with JOINT_RECORDS set to the full AA12 capture directory. sensitivity.tsv compares three actual compressed lengths, fast minus slow and the second difference in bytes at fixed history. Each private replay must recover the original joint records byte for byte.

### Time latent grid and synthesis dispatches separately

Run make query-cost with JOINT_RECORDS and GALLERY pointing to matching AA12 streams and control hashes. The instrumented decoder records the closing source index, output index, exact fraction numerator and denominator, grid seconds and synthesis seconds in each AAA_QUERY row. Results are for requested sampling only.

### Enforce a client budget before opening sampled outputs

AAA_QUERY_BYTES on build/aaa_query bounds the extra display arena including temporal history. An unset value allows the existing dimension limits. A custom request requires a nonempty decimal limit within signed i64 if the variable is set. The cap excludes the native decoder context, model and packet buffers. Native output bypasses the display limit.

### Estimate expected range bits before each decision

Run make test-expectation expected-range with JOINT_RECORDS pointing to AA12 streams. expected.tsv gives path conditioned expected bits, summed conditional variances, observed surprisal and range bytes expressed in bits. The decision path itself is observed. This does not predict the number of future decisions.

### Calibrate the range estimate with causal spline edges

Run make calibrate-range after expected-range. calibrated.tsv contains raw, causally fitted and observed range lengths in bytes. Raw estimates use the current decision path. The trainable correction sees earlier packet sizes only. These estimates exclude framing and motion metadata.

### Separate the initial coupling update from continued learning

make isolate-coupling creates a private matched AA12 pair under ABLATION_DIR. Once any coupling coefficient is nonzero, the bank stops learning until cleared. Keep this experimental decoder with its own streams. Use native-evaluate and isolation-report against the adaptive control.

### Freeze predictor knots while advancing temporal history

make isolate-predictor builds an experimental matched pair. The history keeps advancing while knot updates stop on a nonempty bank. Use separate streams and a fresh ABLATION_DIR.

### Isolate visual conditioning inside PCM analysis

make isolate-conditioning removes the direct visual modulation of the waveform analysis KAN in a separate build. Both passes still supply the original RGB coordinates to the joint transform. This isolates the marginal effect of that conditioning path with shared coding present.

### Fit a common distortion estimate from the joint inverse

make test-distortion train-distortion reads JOINT_RECORDS, the matching control GALLERY including decoded PCM and the native MEDIA. It fits one common predictor per rate. The target equals ten times log10 of two divided by summed normalized MSE with a 1e−12 floor. The future fold trains on indices below 200 from each recording. Named folds exclude an entire source. Prediction rows contain ordinal, training mean, estimate and observation. This is a distortion diagnostic and does not estimate VMAF.

### Balance motion exposure in joint distortion training

After rgb-profile and train-distortion, run make train-motion with the corresponding RGB_REPORT. The motion tables retain the band, training weight, row ordinal, weighted training mean, fitted score and measured joint score. The first frame of each clip has no preceding motion observation.

### Equalize mono and stereo exposure without changing PCM

make train-channels uses the complete paired observations from train-distortion. Positive class numbers denote the original channel count, and class zero withholds a frame from fitting. Only objective weights change. A shared scalar predictor still receives all twenty features from the single joint vector.

### Restore the best validation epoch before scoring future frames

make validate-distortion after train-distortion stages three disjoint chronological partitions per clip. A validation weight of negative one is accepted only in validation mode and contributes no gradient. The curve records epoch, squared validation error and best epoch. Fixed and early tables contain predictions on the same data.

### Measure the first packet and startup second of live feedback

Run make feedback-start GALLERY=... on a complete native feedback matrix. startup.tsv reports the initial packet, the rest of the first second and the remainder separately. The initial byte count includes the full model. Phase kbps is the byte count divided by phase duration. PCM PSNR uses every native signed sample and RGB PSNR uses the stored per frame MSE values.

### Measure joint sample error beyond fitted spline support

Run make support-errors after train-distortion. Output columns give rate, an outside flag, held observation count, mean normalized paired sample error, prediction RMSE in dB and the RMSE of a probe limited to observed feature magnitudes. The support refers to the joint distortion predictor. These strata are observational.

### Hold converged spline edges during joint distortion fitting

Run make freeze-distortion after train-distortion. The update trace lists epoch, edge index, maximum proposed knot change and the hold decision. The report gives target kbps, held edge count, suppressed group updates, ordinary and selective RMSE on the same 303 future frames.

### Weight difficult references using independent source predictions

Run make train-references after train-distortion and packet-audit with the same control GALLERY. Each output row lists rate, reference flag, count, original RMSE and weighted RMSE. The weight tables are indexed by excluded title. Only reference labels from the training partition can raise their weights.

### Keep packed joint streams in Git LFS

Run make test-packed-lfs to verify both packed extensions in a disposable local Git repository. Set PACKED_SAMPLE to a stream path without the suffix to check a real pair of .kan and .kse files. The test needs Git LFS and uses local objects only.

### Publish native release manifests together

For a bound AA12 benchmark use make stage-native-release GALLERY=path BENCHMARK_COMMIT=revision RELEASE_DIR=fresh/path with the original BENCHMARK_PATCH if present. The output contains nine tables, baseline.sha256 for the underlying data and SHA256SUMS for the published files. Use shasum -a 256 -c SHA256SUMS inside the new directory. Keep the gallery for replay. The destination must be new and a failed check publishes nothing.

### Measure the coarse joint reconstruction contribution

Use make replay-rgb-edges RGB_DECODER=build/mute_coarse GALLERY=path EDGE_DIR=build/layer-coarse with complete native AA12 evidence and decoded PCM. Follow with make rgb-edge-report GALLERY=path EDGE_DIR=build/layer-coarse. Keep one directory per decoder. Positive gains in rgb.tsv measure the contribution of the coarse path with all other synthesis inputs intact. Nonlinear interactions prevent adding these gains across scales.

### Isolate the middle residual in native synthesis

Use make replay-rgb-edges RGB_DECODER=build/mute_middle GALLERY=path EDGE_DIR=build/layer-middle with complete native AA12 evidence and decoded PCM. Follow with make rgb-edge-report GALLERY=path EDGE_DIR=build/layer-middle. Keep one directory per decoder. Positive gains in rgb.tsv measure the contribution of the middle path with all other synthesis inputs intact. Nonlinear interactions prevent adding these gains across scales.

### Isolate the finest joint response at reconstruction

Use make replay-rgb-edges RGB_DECODER=build/mute_fine GALLERY=path EDGE_DIR=build/layer-fine with complete native AA12 evidence and decoded PCM. Follow with make rgb-edge-report GALLERY=path EDGE_DIR=build/layer-fine. Keep one directory per decoder. Positive gains in rgb.tsv measure the contribution of the fine path with all other synthesis inputs intact. Nonlinear interactions prevent adding these gains across scales.

### Bound contrast targets in an adaptive joint KAN experiment

Run make test-bounded-targets followed by make adaptive-feedback with a verified checkpoint and prepared build/test_media. The second target creates a fresh tree in build/adaptive-feedback. For a second experiment use a fresh ABLATION_DIR. Run make -C build/adaptive-feedback native-evaluate EVAL_PROGRAM=build/aaa_live GALLERY=build/matrix RATES="100 250 3000 10000" and compare with the existing private feedback encoder at the same checkpoint. The new MLIR applies the smooth bound to adjusted RGB supervision only. PCM, original RGB and shared latent timing stay native. At 100 and 250 the four clip means improved on both VMAF measures, but startup quality, some RGB and audio measurements, and two 3000 kbps cases regressed. Keep this option experimental.

### Record loss after each joint distortion update

After train-distortion, make track-fit-loss writes loss_RATE.tsv with step, weighted mean squared error and training mass. Step zero records the intercept. The --loss option on build/distortion sends this trace to standard error while preserving the prediction format.

### Measure sensitivity of each joint error spline coefficient

Use make fit-curvature after train-distortion. Each curvature_RATE.log contains the flattened slot index and diagonal curvature. Divide the index by ten for the edge and take its remainder for the knot. The final slot is padding. Off diagonal interactions are outside this diagnostic.

### Normalize joint spline gradients by observed support

Run make fit-visits after train-distortion. The --visits mode writes knot frequencies on standard error and predictions on standard output. visits_RATE.log records fractional training mass by slot. A frequency of 0.25 gives the original step.

### Fit a causal KAN proxy for subsequent reference bytes

Use make test-reset-fit GALLERY=path after packet-audit on the four native rates. In build/reference-fit/reset.tsv each row gives title ordinal, target, frame, actual bytes, prior mean bytes, intercept estimate and KAN estimate. Ordinals follow the order 4K, video, sample and Bunny. The console reports event count and log2 RMSE for the anchor, intercept and spline prediction. These conditional prices assume a reset will occur.

### Estimate first reference complexity from native analysis

Use make fit-first after index-latents and packet-audit with matching GALLERY and FRAME_INDEX. In build/reference-fit/first.tsv columns are title ordinal, rate, frame zero, actual bytes, nominal frame budget, pooled prediction and spline estimate. Include the separate header when budgeting a file.

### Bound the norm of a joint spline layer update

Use make clip-fit test-clip-fit after train-distortion. build/distortion --clip records epoch, gradient norm and multiplier in clip_RATE.log through the Make target. The maximum step length is 0.125 in coefficient space.

### Recover rounding losses in sparse spline gradients

Run make accurate-fit after train-distortion. The --accurate mode keeps one extra double per training slot. Use accurate_RATE.tsv to compare with the original future_RATE.tsv. Labels and prediction subtraction retain their original precision.

### Constrain the change in predicted joint distortion

Run make trust-fit after train-distortion. The --trust option evaluates a search direction by temporarily using it as the spline table. The workspace is private to the batch fit. Each trust_RATE.log reports epoch, RMS prediction movement in dB and accepted step coefficient.

### Constrain individual response slopes with spline envelopes

Run make limit-fit-slopes after train-distortion. The --slope experiment reports epoch, segment ordinal and both endpoint values to slope_RATE.log. Divide the ordinal by eight to identify the edge. The bound is in transformed spline coordinates and applies at every update.

### Correct startup bias in the joint distortion Adam optimizer

Run `make test-adam adam-fit` after validate-distortion. The optional `--adam` predictor fits 20 spline edges using the mean residual gradient, decays 0.9 and 0.999, step 0.025 and epsilon 1e-8 after the square root. Both moment masses start at zero. The four chronological reports compare future prediction RMSE against ordinary fitting. No optimizer state enters the wire.

### Regularize spline byte prediction against prior joint debt

Run `make test-rate-debt fit-rate-debt GALLERY=...` after packet-audit and expected-range on the same 16 streams. The debt-fit.tsv report includes opening debt and the multiplier for positive residuals. The joint packet budget includes prorated header cost. This experiment trades some absolute accuracy at low rates for fewer unanticipated bytes when in debt.

### Bound packet curvature while preserving the fitted response

Run `make test-bend fit-bend` on expected.tsv. The optional `--bend` mode limits the absolute change of every interior second difference per packet to 0.125 in dimensionless ratio units. It preserves the proposed response at the observed density by shifting the entire active edge uniformly. The headerless bend-fit.tsv appends the new prediction and proposed and realized peak curvature changes to the calibrated rows.

### Constrain cumulative calibration drift between resets

Use `make test-fit-drift fit-drift` to compare the optional `--drift` range predictor on expected.tsv. The final three columns in drift-fit.tsv give the forecast and the two active knots’ largest absolute displacement before and after projection against the current reset snapshot. An internal reset refreshes the reference while a new stream clears the learner.

### Learn online packet update damping from prediction feedback

Run `make test-damping fit-damp` after expected-range. The optional `--damp` range learner updates its own step from the derivative of the preceding update in that packet class. The last three fields in damp-fit.tsv are predicted bytes, incoming gain and outgoing gain. Frame zero clears derivative history. Header and wire bytes do not change.

### Estimate uncertainty in scale contributions to VMAF and NEG

Use `make test-scale-risk scale-risk GALLERY=...` after train-distortion and single scale replays under SCALE_ROOT. The 7272 held out rows in distortion-fit/scale-risk.tsv give scale, target, metric, source, frame, observed and predicted contribution, constant and predicted uncertainty, and absolute error. Uncertainty uses a separate spline model of absolute deviations. The silent source lacks joint capture records and is excluded from fitting. The diagnostic evaluates the full native streams and cannot be used as evidence that changing synthesis would improve a score.

### Recover invalid Adam state without resetting neighboring knots

The Adam fit validates coefficient state independently. A bad first or second moment or bias mass restarts that coefficient. An unsafe gradient skips the update and clears its history. Run `make test-adam` for corruption, isolation and startup tests. This affects the optional distortion model only.

### Weight joint predictor steps by gradient agreement

Use `make test-confidence-fit confidence-fit` after validate-distortion. The `--confidence` solver weights each spline step by agreement of actual signed sample gradients. Log fields are epoch times 200 plus coefficient index, sum of squared deposits and applied gain. This differs from visit normalization, which only observes the basis and training weight.

### Reopen perceptual forecast confidence learning after resets

Run `make test-reset-confidence reset-confidence GALLERY=...` after scale-risk. A hit means the absolute contribution forecast error was at most one VMAF or NEG point. The reset-confidence.tsv rows identify the scale, rate, metric, clip, frame, reset flag, original probability, adapted probability and observed hit. This offline encoder study uses delayed measured feedback from scale replays. Lower Brier loss is better.

### Measure interactions among all three synthesis scales

For each mask x in `all cm cf coarse mf middle fine`, build `make build/mute_$x`, create `build/layer-$x`, save `shasum -a 256 build/mute_$x >build/layer-$x/program.sha256`, then run `make replay-rgb-edges rgb-edge-report GALLERY=... RGB_DECODER=build/mute_$x EDGE_DIR=build/layer-$x EDGE_RATES="100 250 3000 10000"` sequentially. The letters identify muted scales. Run `make test-fusion fusion-report GALLERY=...`. The fusion.tsv rows in FUSION_ROOT give standalone effects, pair and triple interactions, their sum and three Shapley shares. A positive share means a positive average marginal contribution on these exact streams.

### Select and refit a joint KAN error model on reconstruction evidence

Run `make test-choose-fit choose-fit` after validate-distortion. The validation files contain the joint reconstruction target followed by plain, visit normalized, trust region, slope bounded, Adam and gradient agreement predictions. choices.tsv lists target rate, selected rule, both validation RMSEs and both future RMSEs. The last two compare the ordinary and selected models after refitting. The six rules see the same training observations and the selection program never receives future scores.

### Replay early joint states with final coupling weights

Run `make early-state-check JOINT_RECORDS=...` on complete captures from the three audio bearing titles. The early-state.tsv fields give source, rate, frame, code change, original error, final weight reencoding error and mismatched decoder error. Each score sums squared deviations over the ten joint coordinates after undoing the bounded input activation. Final means the last model actually applied to a packet. The diagnostic never sends old codes to a live decoder.

### Predict the joint code from two synchronized histories

Run `make test-two-past two-past JOINT_RECORDS=... GALLERY=...` on the matching full capture and trace directories. two-past.tsv contains clip, rate, frame, reset, original and trial isolated bytes, then original and trial residual magnitudes. This is a lossless replay study of the common vector. The original neural coder uses the same checkpoint in both arms and flushes each vector independently. No residual detail tensors enter these byte counts.

### Learn signed velocity responses across joint coordinates

Use `make velocity` with the same capture and gallery inputs as two-past. velocity.tsv retains the baseline columns for direct comparison. The shared signed velocity edge is trained in coordinate order using the observed innovation, with a fixed zero response for a stationary coordinate. This experimental endpoint must be paired with the same inverse.

### Factor joint integer residuals in causal coordinate order

Run `make prefix-vector` on the same control captures. In prefix-vector.tsv the trial codes the ten coordinates in order, translating the native probability model by the learned location conditional on earlier residuals. The residual at the preceding coordinate is available without any additional side bits. The first coordinate uses only temporal context.

### Adapt temporal learning gain to the current innovation

Run `make innovation-gain` to repeat the prefix prediction with an error dependent gain on learned temporal, velocity and prefix edges. Larger errors receive lower gain. Both endpoints calculate it after recovering the current coordinate. The trial column in innovation-gain.tsv measures independent vector bytes.

### Train recovery for each missing joint coordinate

Run `make masked-recovery` with the joint capture and control gallery. masked.tsv lists clip, target, frame, reset, removed lane, truth, preceding symbol, predicted symbol and the squared change in decoded joint features from zero, previous and learned filling. The diagnostic masks one lane at a time and exposes complete truth only for subsequent training. It measures intermediate reconstruction resilience and does not override packet checksums.

### Concentrate temporal recovery knots near common innovations

Run `make concentrated-recovery` for the signed nonuniform grid on temporal differences. Compare concentrated.tsv with masked.tsv. The additional precision around zero does not require additional coefficients or access to the hidden coordinate.

### Rehearse complete joint transitions in bounded memory

Run `make buffered-recovery` on the full captures. buffered.tsv has the same per erasure fields as masked.tsv. buffered.replay lists clip, target, last and first frame of the completed cycle and age since reference. Sixteen pairs occupy 640 bytes regardless of sequence duration. Replay never reads samples newer than the reported frame.

### Prioritize fitting by complete vector surprise

Run `make surprise-recovery` with the same GALLERY and JOINT_RECORDS. A deterministic rank test checks every selection. The learner revisits half of the last sixteen transitions using prediction error on complete delayed examples. This offline test changes no codec output.

### Balance early and late joint supervision

Use `make balanced-recovery` for an equal quota of delayed fitting examples from both halves of every complete replay cycle. It addresses temporal coverage at fixed cost in gradient updates. Global ranking remains available for comparison.

### Roll back unstable shadow updates in joint replay

Run `make guarded-recovery` to check each tentative replay against four examples excluded from that step. The guards file records clip, rate, event, frame, old error, proposed error and acceptance. The validation guarantee is local. It did not predict improved future recovery.

### Grow training history after joint resets

The `growing-recovery` target revisits the first four and first eight transitions after every reference as soon as each is available. It then uses full cycles. The replay file records the last and first frame and the count since reset.

### Schedule extra fitting from joint residual energy

Use `make energy-recovery` for energy triggered extra fitting. The energy file records the frame, history length, residual sum of squares and decision per cycle. Only historical decoded symbols are used.

### Adapt prediction offsets to decoded joint levels

Use `make level-offset` with the native replay inputs to study per coordinate centering of the causal KAN. A reference replaces the entire level estimate. Independent encoder and decoder copies update after the received integer is restored.

### Gate joint history by recent predictive advantage

The `confidence-history` study continuously weighs long history according to predictive advantage on already restored coordinates. Prediction and restoration occur in transmitted order. The reported byte totals use one range coder flush per vector.

### Learn entropy scales from synchronized joint state

The `shared-scale` target evaluates a spline scale network at each endpoint using only preceding complete residuals. It changes the test copy of the range coder at both scale reads. Each reference keeps checkpoint scales. Compare the same captures using `confidence-history`. Neither target modifies the installed executable.

### Infer range partition precision from neural tail mass

Use `make adaptive-precision` to measure synchronized precision inside the replay coder. The widths file lists the clip, target, frame, count of binary partitions and sum of probability widths. Those widths are arithmetic operands and are never added to the payload.

### Synchronize range floors and audit every partition

The `shared-floor` replay tests symmetric minimum probability mass, includes saturation and narrow interval cases, and compares all range partitions in order. A mismatch fails even if both endpoints happen to decode the same integer.

### Transmit exact sparse changes to a shared checkpoint

Use `make delta-pack DELTA_BASE=checkpoint DELTA_INPUT=model DELTA_OUTPUT=update` for 16384 byte models and `make delta-unpack` with the same base and reversed paths to restore. Both output paths must be new. The update starts with 64 lowercase ASCII hex digits each for the base and target SHA256, followed by KDP1, a 512 byte bit map with low bits first and the changed raw XOR words. Native byte order must match. The hashes check integrity, not sender identity. Dense updates can exceed the model size. Run `make test-delta delta-corpus` with a complete local GALLERY to verify full stream reconstruction.

### Learn parameter delta distributions with spline edges

Use `make learned-pack` and `make learned-unpack` with DELTA_BASE, DELTA_INPUT and DELTA_OUTPUT. KDP2 stores two ASCII SHA256 hashes, its four byte tag, a native 16 bit uncompressed body length and neural range coded mask and delta bits. The public make targets check canonical encoding and both identities before publishing. `make learned-corpus GALLERY=...` checks reconstruction of each original stream. The payload is unchanged. Only use updates with a trusted checkpoint.

### Refine a prior model when switching joint renditions

Run `make refinement-pack DELTA_BASE=checkpoint DELTA_INPUT=current.aaa DELTA_OUTPUT=current.kds REFINE_FROM=previous.aaa` and use `refinement-unpack` with the stored file as input and a new native destination. REFINE_FROM is the previous restored stream. Omit it for independently accessible files. KDS1 holds a native 32 bit update length after its tag. Unpack before native playback. `make refinement-corpus` uses each restored stream as the next candidate base in ascending rate order.

### Derive the first packet offset from the model layout

Run `make payload-offset DELTA_INPUT=file` to print the zero based location of the first native packet in an AA12 file or KSE1 or KDS1 transport. The inspector validates the layout and the existence of payload. Use the corresponding unpacker to check the model.

### Normalize native quality utility for response comparisons

Use `make quality-utility GALLERY=... UTILITY_OUTPUT=...` for a sorted report of clip, rate, normalized visual score, normalized PCM score or −1 when absent, and combined utility. The weights are 8, 8, 1, 1 and 2 for VMAF, NEG, RGB PSNR, SSIM and available PCM PSNR respectively. Scores saturate at 100, 100, 60 dB, 1 and 60 dB. This diagnostic does not gate deployment.

### Compare response gaps under exact native byte limits

Create one measured file per matrix with `make gap-offers GALLERY=... GAP_OFFERS=...`. Use `make feasible-gap GAP_LEFT=... GAP_RIGHT=... GAP_OUTPUT=...` to compare aligned actions. Rows contain clip, target, dense or refined transport, byte limit, mask, signed utility difference and positive opportunity. Mask values are 0 for neither, 1 for left, 2 for right and 3 for both. Refined assumes a preinstalled checkpoint and ascending rates within each clip. The 30 fps calculation is specific to this native corpus.

### Estimate signed regret for measured joint actions

Use `make action-regret GAP_LEFT=... GAP_RIGHT=... REGRET_OUTPUT=...`. Each feasibility row gains a step number, a probability of choosing the right action, two signed cumulative regrets and the positive external regret per step. The order is rate then clip under the C locale. Both counterfactual outcomes are available offline. Utility is zero on missed budgets.

### Price measured CPU load in joint action offers

Run `make load-offers GALLERY=... GAP_OFFERS=... LOAD_OUTPUT=...` after gap-offers on the same trusted matrix. The experimental price discounts utility linearly by up to 10 percent at 30 percent CPU. Above that limit the payoff is zero. Wire feasibility remains a separate constraint. Pass the adjusted offers to feasible-gap or action-regret. CPU measurements depend on host and contention.

### Estimate uncertainty of joint action feedback

`build/response_stats` reads signed utility differences and weights in [0,1] and prints running mean, effective count and estimated standard error. Build with `make test-response-stats`. Use one stream per population. Correlation between observations can understate uncertainty.

### Bound directional responses by uncertainty

Pipe response_stats into `build/safe_response` after `make test-safe-response`. Its output is a conservative signed gain for the next action, zero for an inconclusive comparison. This rule is a tuning heuristic without a confidence guarantee.

### Discount delayed utility reports before estimation

`make test-discount` builds `build/discount`. Supply difference, weight, elapsed age and half life in matching units. Pipe the resulting difference and mass to response_stats. Age zero preserves mass and expired reports retain their timeline position.

### Weight reports by observed duration

Build with `make test-duration-mass`. Feed difference, mass, covered duration and window length to `build/duration_mass`. Use disjoint coverage per client in consistent units. It emits two columns compatible with response_stats.

### Measure weighted utility tails

`make test-panel` builds a native reference calculator. Send one window of signed values within unit magnitude and masses in [0,1] to `build/panel`. It returns lower weighted p10, p50, p90, weighted mean and total mass. No mass fails explicitly. Use one report per peer for a client distribution.

### Normalize decoder load at a common cadence

`make test-device-pressure` builds `build/device_pressure`. Feed measured whole machine CPU percent, achieved fps and requested fps. It emits projected CPU divided by budget, required speedup and a failure flag if either exceeds one. Compare heterogeneous clients only at a common requested cadence. Saturation and scaling are hardware dependent.

### Limit load outliers with weighted median deviations

Run `build/panel load` with CPU fractions and masses in [0,1] after `make test-robust-load`. It reports median, median absolute deviation, mean and robust mean. Retain individual overload checks even if the aggregate is low.

### Bound single peer influence on action gains

`make test-panel-cap` checks `build/panel cap`. Supply one signed value and weight per distinct peer. Output is original mean, capped mean, largest normalized share and clipping threshold. Collapse repeated reports by identity first. With one or two positive reporters the share limit becomes the reciprocal of population.

### Measure service fairness under contention

`make test-panel-fair` checks `build/panel fair`. Supply delivered utility including zeros for starved clients, plus entitlement weights. Output gives mean, minimum, mean less minimum and weighted Jain index. All zero utility returns zero to flag a service outage. Zero weight excludes a client.

### Signal population turnover even at fixed client count

Build with `make test-population`. Pass each snapshot to `build/population` as a count and that many sorted unique nonnegative client IDs. It emits generation, current size, joins, departures, retained and fraction of the union that changed. Use a new session ID after reconnect. This is a native replay tool.

### Predict missing feedback from retained history

`make test-causal-prior` checks `build/causal_prior`. Feed gain, reliability in [0,1] and Jaccard churn. The first output is the causal estimate available at decision time. The second includes the current report and must wait until the next decision. Missing feedback uses zero reliability.

### Suppress alternating response steps

Run `make test-damp-step` and pass causal signed predictions plus an explicit zero or one reset flag to `build/damp_step`. It prints probability of the second action and the applied increment. Reset discards previous probability and direction. A zero command breaks confirmation.

### Replay the feasible action gap under peer turnover

`make churn-replay GAP_LEFT=... GAP_RIGHT=... CHURN_OUTPUT=...` treats four sorted clips as virtual consumers at each rate. Nine snapshots include cold start, replacement and teardown. Columns give format, rate, round, generation, population, joins, leaves, retained, churn, mean gain, evidence flag, usable peers, second action probability, movement, two signed improvements and nonnegative gap. Each action precedes the current report. This diagnostic does not establish convergence in a live deployment.

### Learn a delayed spline transition on restored joint vectors

Run `make shared-floor recurrent-edge GALLERY=... JOINT_RECORDS=...` to compare the isolated joint coder. A common spline adds to the halfway level after each restored lane. Sender and receiver update independently using earlier decoded state. Compare column six totals by rate, not output image quality. Adaptive precision traces are in the corresponding widths files. These validation records contain no silent source vectors.

### Constrain local recurrent gain at every spline segment

`make bounded-edge GALLERY=... JOINT_RECORDS=...` bounds the local level derivative with fixed knots and restored inputs between 0.25 and 0.75. This is a property of the level update only. The adaptive system includes additional trainable state and has no global contraction guarantee. Compare with recurrent-edge to see the byte tradeoff.

### Match spline training to decoder storage precision

`make storage-edge GALLERY=... JOINT_RECORDS=...` simulates binary32 storage during both learning and decoding. Arithmetic between stores remains binary64. The slope check remains active after rounding, so input sequences exceeding the guard margin fail explicitly. Compare traces with bounded-edge.

### Learn joint retry spacing from measured packed sizes

Use `make retry-reserve RETRY_CLIP=... RETRY_RATE=100 RETRY_LO=... LO_RESERVE=... RETRY_HI=... HI_RESERVE=...` on matching trusted native matrices with an over budget lower reservation and under budget higher reservation. Use the same encoder configuration apart from this reservation. It verifies identity rows and native lengths and measures checkpoint relative KDS1 bytes with no earlier rate dependency. It prints the next absolute reservation and increment. Keep the feasible endpoint because response need not be monotonic. This target never edits the encoder.

### Measure joint reconstruction benefit per transmitted model bit

`make header-yield GALLERY=... JOINT_RECORDS=...` writes header-yield.tsv with clip, rate, model bytes in standalone KDS1, frame count, checkpoint and embedded model SSE, then SSE saved per dense and packed model bit. It charges every model byte above the common 32 byte preamble, including dependency metadata. Only the 12 full clips with PCM have joint records. This is joint latent distortion and does not predict VMAF.

### Deduplicate identical coupling curves before model coding

Use `make curves-pack DELTA_BASE=... DELTA_INPUT=... DELTA_OUTPUT=...` with exact 16384 byte models. Reverse with curves-unpack on a new destination. KDC1 wraps a learned delta with the original SHA256. Compare `make test-curves curve-cost GALLERY=...` against ordinary learned deltas. The prior and target must use the same layout. Use plain deltas when the repeated pattern is absent.

### Quantize active KAN header knots with exact reconstruction checks

Run `make test-knot-grid knot-cost GALLERY=... KNOT_GRID='12 12 12'` on a complete native matrix. Each knot-cost.tsv row gives clip, target, original and quantized KDC1 bytes, layer offset, fractional bits, energy, squared error and maximum absolute error. Count bytes only once per clip and rate. The original payload must never be paired with quantized weights. No reconstructed media quality is inferred from these parameter errors.

### Fit layer precision with an encoder error guard

Use `make fitted-knot-cost GALLERY=...` on complete header data. Each fold excludes all rates of the scored clip. The encoder also measures current parameter error and may raise precision. knot-selection.tsv reports clip, rate, offset, fitted bits, measured minimum and final bits. fitted-knot-cost.tsv gives clip, rate, KDC1 bytes, offset, bits, energy, error and peak deviation. Zero energy requires exact agreement. The transport contains the rounded model, so the receiver does not need calibration data.

### Track sustained convergence on stationary measured actions

Use `make stationary-trace GAP_LEFT=... GAP_RIGHT=...`. stationary.tsv contains clip, rate, format, feasibility mask, sustained settling round, final mixture and final gap. Zero means unsettled at 128 rounds. NA excludes pairs without two feasible alternatives. Inputs are held constant within each replay. The result estimates behavior on these observations only.

### Track feedback age relative to its useful lifetime

Build with `make test-age-profile`. Give `build/age_profile` a common monotone clock, report creation timestamp and half life in matching units. Output gives current age, cumulative mean and counts up to one, above one through two, above two through eight and beyond eight half lives. Start a new process when changing clock origin.

### Adapt report cadence to aggregate response latency

`make cadence-replay GALLERY=...` groups four decoder frame time estimates per rate. Rows show rate, p90 seconds, mass and old and new periods. For measured telemetry send p90 seconds and aggregate mass to `build/feedback_cadence`. Zero mass holds the prior period. These are controller simulations without network measurements.

### Reprice stale perceptual feedback from raw measurements

`make test-reprice` builds `build/reprice`. Send VMAF, NEG, reported VMAF weight, decision clock, policy expiry and requested VMAF weight. The outputs are normalized current and previous perceptual scores plus a change flag. Keep raw metrics for this purpose. This only changes how the two perceptual metrics are combined and leaves the joint rate budget untouched.

### Detect shared stalls on aligned feedback windows

`make test-co-stall` builds `build/co_stall`. Send two binary stall indicators per aligned window with minus one for unavailable. Columns are usable pairs, joint stalls, phi, defined flag and warning. The heuristic warns at eight or more pairs and correlation of at least 0.5. Start a new window history after peer replacement.

### Build a validated index from native AA12 packets

`make joint-index SEEK_STREAM=movie.aaa SEEK_INDEX=movie.aai` scans a native 30 fps revision 12 stream without a reference. Each row is frame ordinal, byte position, packet length, reset flag, valid PCM frames, PCM start, preceding reset ordinal, reset byte position and reset PCM start. Ordinals and positions start at zero. The scanner validates framing and checksums, leaving entropy validation to synthesis. Use a fresh destination.

### Verify joint index positions before seeking

Use `make verify-joint-index SEEK_INDEX=... SEEK_STREAM=...` on stable files before consuming any indexed location. This is a full framing pass. It does not authenticate file provenance.

### Replay the joint decoder from the preceding reset

`make joint-seek SEEK_STREAM=movie.aaa SEEK_INDEX=movie.aai SEEK_FRAME=251 SEEK_OUTPUT=build/view` publishes frame.gbr, frame.pcm and info together in a new directory. Info starts with zero based frame, reset frame, reset byte, RGB bytes and PCM bytes. This native 30 fps AA12 reader verifies a private input copy before synthesis.

### Recover absolute native PCM intervals on seek

The last four fields of info are the first PCM sample frame, exclusive end, sample rate and channels. Count sample frames per channel. The byte offset is twice the first sample frame times channels.

### Check reset and successor against uninterrupted synthesis

`make linear-digests GALLERY=...` creates a fresh LINEAR_HASHES directory for the 16 native controls. Run `make test-seek-linear` with the same paths. Each seek starts a fresh process. The test uses the four fixed control geometries and compares native RGB without writing a second raw corpus.

### Map rational playback requests to native display frames

`make joint-seek-time SEEK_TIME=5/3` with the joint seek stream, index and output returns the complete frame displayed at that rational second and its original PCM interval. Video is clocked at 30 fps. This preserves packet boundaries and does not interpolate or crop audio.

### Verify the last joint packet in incomplete reset groups

`make test-seek-tail` uses the same control and linear digest directories to exercise the 303 frame source through its final PCM sample frame. It checks the first excluded ordinal too.

### Recover missing seek indexes in private storage

A missing index in an accessible directory triggers a temporary index and diagnostic. Existing sidecars must still match. An absent stream or corrupt index fails without publishing a result.

### Restore committed joint predictor state in a fresh decoder

Set `SEEK_RESTORE=1` on joint-seek to exercise an in memory predictor transfer after the midpoint of a multi packet replay. Stream cursor and PCM clock stay with the reader. It creates a new decoder and retires the old one. This is a process local state transfer test, with no persisted snapshot ABI or automatic caching.

### Measure native snapshot storage and transfer cost

`make price-snapshots SNAPSHOT_CAP=67108864` uses the same paths as test-seek-linear. Slots only budget saved payload. Live contexts, allocator overhead and concurrent capture buffers need additional memory. CPU microseconds are observations, not latency guarantees.

### Carry original rational ticks into client playback

Run `make source-presentation` then `make -s client-clock GALLERY=...` with the matching source ledger. Columns begin with clip, target, ordinal, source PTS, tick numerator and denominator, native PCM start, Hz and reset. These clocks supplement the unmodified AA12 header. The frame seek worker uses its declared 30 fps clock.

### Retain variable frame duration in display ticks

Client clock column 10 holds the individual video duration in the same time base as the PTS. This represents variable presentation lengths in the sidecar without changing the encoder cadence.

### Reject playback timestamp regressions

Client input requires strictly increasing video PTS and nondecreasing PCM positions, including across neural reset boundaries. On rejection the matrix target publishes no data.

### Map display boundaries to cumulative PCM positions

Columns 11 and 12 give the ideal PCM start and exclusive end on the display clock, measured in native sample frames relative to time zero. They are scheduling coordinates and leave actual audio untouched.

### Guard native sample and tick endpoints against overflow

Column 13 is the actual exclusive native sample frame at the end of each packet. Both tick and sample endpoints must be representable as signed 64 bit values.

### Align distinct source origins without trimming media

Columns 14 and 15 give absolute PCM bounds in sample ticks including the stream start. Raw buffer offsets remain in columns 7 and 13. The ledger uses the declared presentation start, excluding codec preroll.

### Measure signed PCM displacement against source display ticks

Columns 16 and 17 report signed PCM displacement in sample frames at both display edges. A positive end means the delivered PCM extends later than that video boundary. Unequal source durations can produce this result without sample loss.

### Verify client end times independently by track

`make client-ends` requires the native source ledger and linear-digests results. Rows report clip, kbps target, decoded frames, source video end tick, audio end sample frame and decoded PCM bytes. The report is withheld on mismatch.

### Measure monotonic native packet service time

`make packet-service GALLERY=... SERVICE_DIR=...` measures the local native file decoder writing RGB to the null device. Each time row gives service, ordinal, bytes, input ns, inference ns, nested audio ns, output and commit ns, total ns and process CPU microseconds. CPU time includes all decoder threads.

### Carry both clocks through neural reset boundaries

At each noninitial key packet the client checks continuity against both preceding endpoints. A reference restart leaves the two media timelines intact.

### Stress fractional clocks across complete repeating periods

`make test-fractional-clocks` exercises both common native PCM rates over whole fractional cadence cycles with resets every 97 frames and a large ordinal pair that requires widened arithmetic. No media is resampled.

### Report native latency distributions by decode stage

`make -s stage-latencies` reads the validated packet-service directory and matching control gallery. Each row contains clip, target, stage, count, p50, p95, p99 and maximum in ns. Audio is nested within joint inference.

### Separate startup and sustained decoder throughput

`make -s startup-throughput COLD_FRAMES=30` reports the two counts, startup service fps, sustained service fps and combined service fps. Cold here starts with the first packet in a fresh decoder. Setup time and filesystem cache state are excluded.

### Budget client CPU over a rolling packet window

`make -s runtime-window CPU_WINDOW_US=300000` emits clip, target, ordinal, available CPU microseconds before service, trailing 30 packet cost and debt. A 30 packet budget of 300000 microseconds represents 30 percent of one core at nominal 30 fps. Mandatory decode stays enabled.

### Forecast joint inference slack before each packet

Columns 7 and 8 of runtime-window give predicted joint inference and slack in ns relative to a nominal 33333333 ns interval. Only completed earlier inferences contribute to the current estimate.

### Protect PCM synthesis time in joint compute admission

Runtime columns 9 and 10 report protected PCM time and optional wall allowance in ns. The replay uses only audio presence from the current packet for admission and updates the guard from its measured cost afterwards. The initial 250 microseconds and decay of 1/32 per packet are experimental.

### Charge cached reference work in CPU replay

Save price-snapshots output as SNAPSHOT_PRICES. `make cache-work` reports stream, assumed hit, prefix CPU microseconds, charged CPU microseconds and modeled savings. Costs include file service for the prefix and both capture and restore for the snapshot.

### Expose core assumptions alongside decoder CPU load

`make service-cores ASSUMED_CORES=8` emits the assumed count, occupied core equivalents and percentage for each recorded stream. This is a user supplied normalization, not hardware discovery or an isolated performance claim.

### Replay frame readiness against actual display deadlines

`make -s presentation-replay PREROLL_NS=100000000` requires matching packet service, gallery and presentation ledger. Columns give clip, target, frame, cumulative service ns, due ns, signed lateness ns and late flag. Assumes all input bytes are immediately available, no output throttling and a display origin at the first video PTS.

### Measure separate display and PCM lateness at joint release

Presentation replay appends PCM due ns, signed PCM lateness ns and late flag. Video only and empty sample intervals use NA. Both tracks release together. These local trace measurements do not allocate separate media budgets.

### Penalize whole frame brightness in joint KAN training

Run `make native-moments moment-pcm` with MEDIA and GALLERY set to matched AA12 controls and then `make test-brightness test-moment-objective MOMENT_LOSS=0`. The experiment fits a single joint KAN per stream on the first two thirds for 64 batch steps and holds out the final third. It uses full native plane sums and synchronous sample energies. Each result lists source, target, two partition sizes, visual training loss before and after and held loss before and after. PCM RMS has its own supervised output in the same vector. The objective reports a floating point training response before clipping. There is no decoder adjustment, saved model transfer or VMAF claim.

### Train KAN gains against full plane variance

Use `make test-moment-objective MOMENT_LOSS=1` with the native moment directory. This trains three gains from joint observations. The per plane residual is four times the difference between the predicted and original normalized variance.

### Match all three unordered RGB covariances

Use `make test-moment-objective MOMENT_LOSS=2` with the native moment directory. Each unordered channel pair contributes once, using a residual scaled by four. Both gains receive gradients from both incident pairs.

### Differentiate normalized whole RGB correlation

Use `make test-moment-objective MOMENT_LOSS=3` with the native moment directory. This minimizes one minus joint RGB correlation divided by 64. Each summed variance has a 0.01 stabilizer to keep the derivative finite near a flat signal.

### Supervise brightness weighted skew of each channel

Use `make test-moment-objective MOMENT_LOSS=4` with the native moment directory. The highlight statistic is the mean of intensity times cubed deviation from the channel mean. Intensity weights the positive bright tail smoothly. This is a weighted central moment, without normalization by variance.

### Penalize temporal brightness residuals through both frames

Use `make test-moment-objective MOMENT_LOSS=5` with the native moment directory. The temporal residual is computed on each whole plane. No gradient flows from the first held frame into the preceding training frame.

### Match complete frame difference energy

Use `make test-moment-objective MOMENT_LOSS=6` with the native moment directory. This matches the per channel mean squared difference of successive floating responses against source temporal energy, including the centered temporal covariance.

### Weight both temporal derivatives by source novelty

Use `make test-moment-objective MOMENT_LOSS=7` with the native moment directory. The loss has the same adjacent brightness target as mode 5 but its scale depends on source motion. Compare scores only within the same objective.

### Penalize artificial temporal contrast pumping

Use `make test-moment-objective MOMENT_LOSS=8` with the native moment directory. Matches the change of full channel contrast measured by variance. The temporal target excludes transitions between the training and held partitions.

### Balance smooth and textured frame gradients

Use `make test-moment-objective MOMENT_LOSS=9` with the native moment directory. This uses source plane variance as a smooth full frame activity measure, without spatial partitioning. The reported quantity is contrast weighted half mean squared error.

### Adapt the robust shoulder to reconstruction outliers

Use `make test-moment-objective MOMENT_LOSS=10` with the native moment directory. The squared shoulder is 1/16 divided by one plus sixteen times the raw normalized plane MSE. Its derivative with respect to the learned coefficients is zero since it is estimated from the fixed input pair.

### Balance sample and variance derivatives at identity

Use `make test-moment-objective MOMENT_LOSS=11` with the native moment directory. Balances the two gradients using the unmodified input response per frame. The computed weight stays fixed while fitting the joint KAN.

### Learn plane objective precision from training residuals

Mode 12 of train-moments estimates channel precision at identity on the first two thirds. Variance has a floor of 1/64 and the common normalization bounds the weight at one. Use test-channel-precision to verify partition isolation.

### Retain active KAN supports through the reverse sweep

The moment trainer stores one active mask and four support coordinates per packet. `make test-moment-mask` verifies that the KAN reverse pass needs no access to the original packet row.

### Implement a continuous quadratic KAN basis and reverse pass

`MOMENT_VARIANT=1 make test-moment-objective MOMENT_LOSS=12` trains the quadratic basis at the same coefficient count. `make test-quadratic` checks polynomial reproduction. This is a training capability and has no effect on the deployed decoder.

### Train color consistency against the preceding joint reference

Regenerate `make moment-pcm` to include the reset flag before `make test-moment-objective MOMENT_LOSS=13`. At a split the first local frame becomes the provisional anchor. A new reset is compared to the preceding anchor before replacing it.

### Fit the early response after real reference resets

Mode 14 scores half squared sample error for the six packet settling window, normalized by total partition length. Use `make test-response-settling` to verify inclusion and split handling.

### Regularize slope jumps without coupling adjacent edges

Use MOMENT_VARIANT=2 for slope regularization and test-moment-smooth for its paired effect. Fit reports exclude the penalty from data losses. The smoothing test computes the penalty from the trained coefficients separately.

### Scale spline steps by observed joint feature variance

Use MOMENT_VARIANT=3 to adapt the step to variance of the pooled RGB and PCM features in the training KAN. The schedule uses only the observed training prefix. It does not alter production learning.

### Adapt first moment retention to spline observations

MOMENT_VARIANT=4 adds count dependent optimizer memory to the variance scaled schedule. Counts are refreshed every batch. Each spline parameter has its own velocity.

### Restart individual moment buffers on gradient reversal

MOMENT_VARIANT=5 enables per coefficient restarts on a strictly negative gradient and velocity product. Zero or aligned updates continue the count based recurrence.

### Decouple parameter shrinkage from gradient history

MOMENT_VARIANT=6 applies batch decay independently of the gradient and variance scaled step. The momentum recurrence never receives the decay term.

### Protect unvisited coefficients from silent decay

Variant 6 retains both value and velocity when a spline coefficient has no support in the batch. A zero residual on a visited support is still a valid observation.

### Restore the last finite KAN batch on rejected updates

The training transaction rejects nonfinite values and absolute coefficients of 16 or greater. The complete preceding state remains available after rejection. Run test-fit-rollback for a late slot failure.

### Isolate retry statistics during step reduction

Retry halves the optimizer step without recounting a sample or reusing a rejected velocity. Failure after the fourth proposal stops training. test-fit-rollback exercises both recovery and exhaustion.

### Train a shared nonlinear bottleneck from both response errors

After make native-moments moment-pcm run make test-joint-fit JOINT_FIT=0. The offline response trainer uses all native observations, one common hidden vector and seven readouts. A video only source uses six readouts and omits PCM input. The first two thirds of each stream train the model. The rest test it. Columns are title, target, train and test frame counts, initial and final train loss, initial and final test loss, initial and final held RGB terms, initial and final held PCM envelope terms and diagnostic. The learning loss is before clipping. No VMAF or waveform improvement follows from this diagnostic alone. All modes use the same split and finite differences on a separate verification pass.

### Learn shared hidden activation curves

Use JOINT_FIT=1 with make test-joint-fit. Three trainable residual curves act before the shared synthesis layer. The diagnostic sums absolute hidden corrections on the held partition.

### Learn one common origin across all input curves

Use JOINT_FIT=2 with make test-joint-fit. The last column gives the common learned shift in knot units. Absent audio contributes no gradient.

### Reduce covariance between bottleneck coordinates

Use JOINT_FIT=3 with make test-joint-fit. Modes 0 and 3 report the sum of squared population covariances divided by eight in the final column. Only mode 3 uses the term for fitting. Lower covariance can also reflect lower signal amplitude.

### Protect weak shared coordinates from variance collapse

Use JOINT_FIT=4 with make test-joint-fit. The diagnostic sums squared variance shortfalls across the three coordinates. The floor acts only in training. Use the default for unregularized training.

### Reweight complete joint observations by rare activation support

Use JOINT_FIT=5 with make test-joint-fit. The last column is peak training frame weight. The training prefix owns the occupancy ledger. Blend a quarter of normalized rarity with uniform sampling and evaluate every held observation at unit weight.

### Adapt momentum decay to lagged gradient agreement

Use JOINT_FIT=6 with make test-joint-fit. The last field is average retention over nonzero gradient pairs. The upper bound is 0.75. Verify deterministic updates with make test-joint-steps.

### Fit input supports before training

Use JOINT_FIT=7 with make test-joint-fit. Reserve at least one knot interval per side of the fitted range. Minimum width eight prevents amplification in nearly constant channels. The final field is unused.

### Learn ordered interior analysis knots

Use JOINT_FIT=8 with make test-joint-fit. The last column sums absolute displacements in normalized input coordinates. Endpoints remain exact. Position parameters use 128 times the coefficient step because their derivatives also contain the edge slopes.

### Apply a proximal update to knot displacement

Use JOINT_FIT=9 with make test-joint-fit. Mode 9 has the same geometry and diagnostic as mode 8 with a proximal penalty on raw displacement. Suppressed positions return exactly to the original grid.

### Redistribute preflight supports using smoothed channel occupancy

Use JOINT_FIT=10 with make test-joint-fit. Blend one part empirical rank with 31 parts preflight position. Reuse one monotone grid per input across all analysis edges. Zero and eight remain fixed. This choice needs external validation.

### Learn RGB pair interactions inside joint analysis

Use JOINT_FIT=11 with make test-joint-fit. The three products use decoded whole plane means. They produce nine new analysis edges. No channel receives a private output vector.

### Condition the joint envelope prediction on decoded visual novelty

Use JOINT_FIT=12 with make test-joint-fit. At the start of each partition novelty is zero. Otherwise the added input is eight times normalized summed innovation energy. No reference video is used as an inference input. The PCM target is the full buffer envelope.

### Train bidirectional gates inside the joint KAN

Use JOINT_FIT=13 with make test-joint-fit. A missing track bypasses all gates. Gain lies between 0.5 and 1.5 before support limiting. The final field sums absolute displacements on the held partition.

### Condition envelope energy on temporal visual uncertainty

Use JOINT_FIT=14 with make test-joint-fit. The final column sums PCM input displacement. This tests dependence on decoded visual uncertainty using native whole buffer RMS. It supplies no direct evidence of increased audio PSNR.

### Represent signed intermodal lag in joint analysis

Use JOINT_FIT=15 with make test-joint-fit. The diagnostic sums absolute differences between the directed products. Cached inputs keep reverse traversal causal. The measurement is descriptive and does not infer physical stream offset.

### Learn recurrent exposure compensation

Use JOINT_FIT=16 with make test-joint-fit. The scalar spline acts identically on the three bias outputs. The reverse traversal includes future adjoints. The final column sums absolute corrections over the held period.

### Bound persistent neutral bias separation

Use JOINT_FIT=17 with make test-joint-fit. The last field reports the largest limited bias deviation. The bound applies to learned offsets, not all reconstructed pixels or contrast changes.

### Emphasize whole observations near abrupt scene changes

Use JOINT_FIT=18 with make test-joint-fit. The diagnostic measures the extra weighted region of training, zero if none was detected. Each complete joint observation gets one weight. Transition candidates may include motion. They are not annotated cuts.

### Weight full joint training updates by native duration

Use JOINT_FIT=19 with make test-joint-fit. One duration weight applies to both terms and their derivatives. A change between absent and present sound within a training partition is rejected. The final field gives the maximum normalized training weight.

### Learn reset priors from reference observations

Use JOINT_FIT=20 with make test-joint-fit. The diagnostic counts actual held references. An artificial partition boundary never fires the learned prior unless it coincides with a native reset.

### Expand shared support during decoded transients

Use JOINT_FIT=21 with make test-joint-fit. The support expansion is bounded between one and 1.5. The last field sums the expansion factors. The threshold was selected using these titles.

### Bound spline extrapolation with a continuous tangent

Use JOINT_FIT=22 with make test-joint-fit. Enable bounded external responses and exact input and knot derivatives. Internal segments remain linear splines. The final diagnostic is unused.

### Bound gradients as analysis breakpoints approach

Use JOINT_FIT=23 with make test-joint-fit. Close spans below 1/8 use a deliberately clipped position derivative. The diagnostic sums absolute normalized displacements.

### Learn invertible monotone companding curves

Use JOINT_FIT=24 with make test-joint-fit. Each coordinate receives an independently fitted monotone curve between the two spline layers. The inverse negates the learned log gain within support. The diagnostic sums absolute hidden changes.

### Replay the joint training series

Run `make test-joint-series` with the prepared MOMENT_DIR. Each row below specifies a separate JOINT_FIT setting. The settings are alternatives, each compared with the same mode 0 trainer. Column 13 of test-joint-fit is mode specific. Mode 0 reports the covariance diagnostic used by mode 3. Select the reporting mode explicitly when comparing losses. The full series also perturbs only the held PCM target envelope to detect label leakage. It requires all training scores and held visual losses to stay unchanged, all twelve affected PCM terms to change, and missing sound to bypass the cross modal features.

| Mode | Roadmap | Coefficients | Experiment |
| --- | --- | --- | --- |
| 0 | A0075 | 297 | Joint bottleneck |
| 1 | A0104 | 324 | Hidden activation |
| 2 | A0073 | 298 | Shared origin |
| 3 | A0074 | 297 | Covariance |
| 4 | A0078 | 297 | Variance floor |
| 5 | A0028 | 297 | Rare observations |
| 6 | A0243 | 297 | Lagged gradient decay |
| 7 | A0203 | 297 | Preflight supports |
| 8 | A0051 | 325 | Mobile knots |
| 9 | A0242 | 325 | Proximal relocation |
| 10 | A0052 | 297 | Channel occupancy |
| 11 | A0106 | 378 | RGB interactions |
| 12 | A0118 | 324 | Visual novelty |
| 13 | A0077 | 333 | Cross modal gates |
| 14 | A0076 | 306 | Visual uncertainty |
| 15 | A0138 | 351 | Intermodal lag |
| 16 | A0046 | 306 | Exposure recurrence |
| 17 | A0047 | 297 | Neutral bias bound |
| 18 | A0223 | 297 | Scene transitions |
| 19 | A0224 | 297 | Duration weighting |
| 20 | A0140 | 324 | Reset prior |
| 21 | A0139 | 297 | Transient support |
| 22 | A0054 | 297 | Bounded extrapolation |
| 23 | A0058 | 325 | Spacing guard |
| 24 | A0059 | 300 | Monotone compander |

The joint experiments operate on full native sufficient statistics from the control matrix. Their trainable response is separate from the production encoder and decoder. A lower training or validation loss does not establish improved VMAF, NEG or audio PSNR. The isolated midtone policy described in PROGRESS.md failed at 100 kbps and was excluded from production.

### Stop quantization gradients beyond the shared support

Use JOINT_FIT=26 with make test-joint-fit. The discrete response experiment acts on the previous native full frame and whole buffer training statistics. The coefficients are trained separately for each stream. Mode 25 uses a unit surrogate and mode 26 masks saturation. The final field counts blocked coordinates. The smooth derivative check precedes quantization and the discrete rule has separate tests. This is an offline KAN experiment with no serialized codec change.

### Pair stochastic joint rounding during early training

Use JOINT_FIT=27 with make test-joint-fit. The draw depends only on frame, coordinate and epoch pair. Hard reports never consume random state.

### Anneal relaxed activations to packed joint words

Use JOINT_FIT=28 with make test-joint-fit. All initial and final reports use reconstructed integer words. The continuous path is available only during training.

### Select one scale from the activity of the entire joint vector

Use JOINT_FIT=29 with make test-joint-fit. The seven bit observation experiment stores one word in an i8. Scale metadata counts against all coordinates together. It is not part of production wire rates.

### Predict the quantization step from reconstructed words

Use JOINT_FIT=30 with make test-joint-fit. The decoder derives scale from previous words only. The final column counts masked coordinates. No scale field accompanies the ternary word.

### Search coordinate pairs against actual synthesized response loss

Use JOINT_FIT=32 with make test-joint-fit. Mode 31 repeats nearest encoding. Mode 32 uses reference statistics during encoder search only. Both use mode 26 fitting. Reports are before clipping and the last column sums loss avoided by discrete decisions. The model, base control reconstruction and code delivery would all need accounting in a production comparison.

### Refine the packed word in reverse coordinate order

Use JOINT_FIT=33 with make test-joint-fit. The five bit candidate set and decoder stay fixed. Search after the first pair pass examines each replacement with the most recent accepted values.

### Price joint integer words with a causal KAN distribution

Use JOINT_FIT=35 with make test-joint-fit. Mode 34 controls for exhaustive search. Mode 35 penalizes surprise under an online 3 input, 27 output spline KAN. Update only after accepting the word. Column 13 is summed ideal bits on the held partition. Model, framing and coder costs are excluded.

### Adapt two KAN context weights after observing surprise

Use JOINT_FIT=37 with make test-joint-fit. Modes 36 and 37 compare fixed and adaptive mixing of two causal probability models on the same unpriced full search. Column 13 gives ideal bits. Both contexts and mixing odds restart on partition and key boundaries.

### Seed causal contexts from an immutable prefix KAN

Use JOINT_FIT=38 with make test-joint-fit. Mode 38 fits the initialization once from prefix words with frozen responses. It assumes shared prior weights for held decoding. The warm model never reads future decisions and its state cost is outside column 13.

### Fit a common zero bin on the frozen prefix

Use JOINT_FIT=39 with make test-joint-fit. Mode 39 sets a single encoder threshold for all trits using prefix joint distortion. Column 13 reports the chosen radius in units of the step. No decoder parameter changes.

### Train conditional grids on reconstructed joint vectors

Use JOINT_FIT=40 with make test-joint-fit. Mode 40 trains the conditional spline grid using detached reconstructed inputs. Both paths use previously decoded vectors only. Train the extra knots at 32 times the base rate. The five bit words exclude predictor weights. Finite differences cover the continuous base and a separate test covers the clipped surrogate.

### Propagate joint gradients through one accepted predecessor

Use JOINT_FIT=41 with make test-joint-fit. Mode 41 uses one frame of truncated backpropagation. Incoming gradients are cleared every evaluation and stop after one predecessor. The decoder path is unchanged.

### Read slow and transient reconstructed history separately

Use JOINT_FIT=42 with make test-joint-fit. Mode 42 uses detached history as in mode 40 and a separate learned readout of the state updated by one eighth of the innovation. Both paths use only reconstructed vectors. Clear state at keys and partition starts.

### Decay recurrent state using the native interval extent

Use JOINT_FIT=43 with make test-joint-fit. Mode 43 uses relative native PCM duration for the slow memory update. It requires constant sample rate and channel count within a partition. A video only stream keeps nominal cadence.

### Gate recurrent feedback with causal reconstruction confidence

Use JOINT_FIT=44 with make test-joint-fit. Mode 44 scales the conditional center by 0.875 plus 0.375 times the causal probability of the previous word. This is predictability, not an oracle estimate of reconstruction error. Column 13 is held ideal bits for the accepted words.

### Learn soft reset functions for conditional history

Use JOINT_FIT=45 with make test-joint-fit. Mode 45 multiplies candidate history by twice a sigmoid of learned spline logits. This permits soft resets toward zero and limited amplification, with identity initialization. History is detached and mandatory resets always override.

### Fit an odd monotone spline shared across all trits

Use JOINT_FIT=46 with make test-joint-fit. Mode 46 learns a common encoder spline at half step with reflected negative branch. The three levels are invariant under its inverse, so decoding stays unchanged. Unlike mode 39, its slopes affect learning throughout the fit. Column 13 is the learned displacement.

### Supervise active coarse trits with a sparse penalty

Use JOINT_FIT=47 with make test-joint-fit. Modes 47 and 48 count nonzero trits in column 13. Only 47 adds a penalty during backpropagation. Reconstruction columns exclude that penalty. Compare counts over equal frame sets.

### Train positive gains before discrete analysis

Use JOINT_FIT=49 with make test-joint-fit. Mode 49 multiplies normalized features by independent positive learned gains before clipping. All three feed both modalities. Gains operate only at analysis. Column 13 is the first log gain.

### Learn distinct reconstruction origins for joint axes

Use JOINT_FIT=50 with make test-joint-fit. Mode 50 translates the full grid on each joint axis with three coefficients shared by analysis and synthesis. Column 13 is the first offset. Like the conditional models these coefficients would require shared weights.

### Remove ineffective fitted KAN edges by joint ablation

Use JOINT_FIT=51 with make test-joint-fit. Mode 51 prunes learned edges after fitting. Negative references skip evaluation. Column 13 counts removed live edges. The mask and retained coefficients would require signaling to a receiver.

### Share fitted spline dictionaries within each layer

Use JOINT_FIT=52 with make test-joint-fit. Mode 52 uses a dictionary of earlier curves per layer. Column 13 counts substitutions. Each reference still has a cost. An offline comparison of response and number of unique curves cannot establish a bitstream saving.

### Distill output splines on the reachable ternary grid

Use JOINT_FIT=53 with make test-joint-fit. Mode 53 distills only the synthesis KAN for the quarter step alphabet. Off grid input is invalid. Column 13 counts synthesis coefficients including the PCM rows. The trainer retains its original weights in memory.

### Allocate synthesis knots by discrete curvature

Use JOINT_FIT=55 with make test-joint-fit. Modes 54 and 55 use 56 synthesis coefficients plus seven byte selectors. Mode 54 always omits the first center per response. Mode 55 omits the least curved center. Both use the same representation and column 13 counts doubles only. No change to deployed weights.

### Native joint quantization controls

Run `make test-code-series MOMENT_DIR=...` on the same native capture directory as `test-joint-series`. It runs modes 25 through 55 twice, replacing only held PCM targets on the second pass. The encoder sees original observations in modes 32 through 38, so the isolation check there compares only prefix fields. For the other modes the held visual result must also remain unchanged. Fixed controls check the equal response of 26, 31, 48 and 53, identical decisions as measured by the first twelve fields for the unpriced entropy variants, and nonincreasing prefix loss for modes 39, 51 and 52.

These experiments operate on sufficient statistics from complete decoded frames and matched native PCM windows. Three joint ternary coordinates represent a response at each frame. Reported costs exclude the underlying stream, extra model weights and packet overhead. Gain on this loss cannot establish a VMAF or NEG gain. Use native evaluation of a separate export for codec decisions.

### Train native channel splines from one joint RGB and PCM bottleneck

Use JOINT_FIT=57 with the waveform experiment. Use make test-joint-fit with MOMENT_DIR containing matched control moments, WAVE_DIR containing the decoded S16LE files, MEDIA containing the native PCM references and MOMENT_EPOCHS=12. Compare against 56. The encoder evaluates original targets at reporting time. The decoder uses only decoded inputs and the joint word. The last field is mean held per frame waveform MSE, fields 11 and 12 include half MSE plus envelope loss. The experiment assumes shared weights and omits their rate cost. No changes to production.

### Learn signed stereo interaction edges

Use JOINT_FIT=58 with the waveform experiment. Mode 58 adds directed odd splines between simultaneous stereo samples, with no extra word. Mono and absent tracks bypass both edges. The interaction adds 18 coefficients.

### Check permutation of native stereo predictions

Use JOINT_FIT=59 with the waveform experiment. Mode 59 exchanges interleaved stereo channels before fitting and uses the same model as 58. Run make test-wave-swap with the waveform directories to compare the reports and channel hashes including intermediate fits. Hash equality is a regression check.

### Emphasize quiet native samples smoothly

Use JOINT_FIT=60 with the waveform experiment. The quiet sample weight varies continuously between one and two in training. All frozen comparisons still use plain waveform error.

### Train with bounded waveform likelihood gradients

Use JOINT_FIT=61 with the waveform experiment. The waveform influence tends to plus or minus 1/16. Only prefix training uses this likelihood. Compare to 57 at the same fixed evaluation cost.

### Normalize waveform training by native buffer energy

Use JOINT_FIT=62 with the waveform experiment. Mode 62 uses complete frame source energy from the aligned RMS capture during training only. Normalize before averaging frames. The maximum boost is two.

### Add a smooth peak error penalty to waveform fitting

Use JOINT_FIT=63 with the waveform experiment. Mode 63 adds a smooth quartic tail during fitting only. A high error contributes a larger share of the training gradient.

### Differentiate native waveform slope errors

Use JOINT_FIT=64 with the waveform experiment. Mode 64 supervises within frame first differences in native sample order. There is no derivative across channels or frame boundaries. The second pass applies gradients through both gain and signal splines.

### Penalize accumulated signed waveform error

Use JOINT_FIT=65 with the waveform experiment. Set WAVE_AUDIT=65 for both baseline and candidate to report mean squared DC error in column 13. WAVE_AUDIT=64 instead reports quarter weighted first difference MSE. Leave unset for waveform MSE.

### Supervise full buffer autocorrelation

Use JOINT_FIT=66 with the waveform experiment. Mode 66 measures uncentered lag one correlation. WAVE_AUDIT=66 reads the weighted squared mismatch times the fraction of samples with a predecessor. Each channel uses its own predecessor.

### Learn interchannel power balance

Use JOINT_FIT=67 with the waveform experiment. Mode 67 learns relative stereo power. WAVE_AUDIT=67 reports eight times the squared channel power difference error. Zero for mono is an absent term.

### Supervise normalized stereo correlation

Use JOINT_FIT=68 with the waveform experiment. Mode 68 uses the dot product of native stereo channels normalized by regularized powers. WAVE_AUDIT=68 reports squared mismatch divided by 4096, with no mono term.

### Learn a joint midtone response on native RGB

Use JOINT_FIT=69 with the waveform experiment. Mode 69 predicts a common quadratic RGB response with zero displacement at the two endpoints. It uses full resolution moments through fourth order, including the cross moment of decoded squared times source. The response model operates before any output clamp and is not shipped.

### Separate RGB curvature on the shared KAN vector

Use JOINT_FIT=70 with the waveform experiment. Mode 70 gives each plane its own three spline edges and keeps the same shared word. The rate multiplier applies only to the curvature layer. Evaluate against 69 to isolate the effect.

### Predict global illumination from the joint word

Use JOINT_FIT=71 with the waveform experiment. Mode 71 uses one illumination latent in place of the quadratic basis. It predicts a shared relative exposure, with per plane affine and native waveform responses still conditioned on the same three trits. These are fitted corrections to archived decodes.

### Train competition across whole frame joint features

Use JOINT_FIT=72 with the waveform experiment. Mode 72 uses normalized gain before ternary quantization and the shared illumination readout. All features still represent a whole frame with matched native PCM. Frozen search remains exhaustive so the intervention changes training.

### Bound the norm of joint activation tails

Use JOINT_FIT=73 with the waveform experiment. Mode 73 smoothly bounds the joint displacement norm before discretization. Compare to mode 71 with no competition and mode 72 with normalized competition.

### Set initial analysis gain from observed latent energy

Use JOINT_FIT=74 with the waveform experiment. Mode 74 uses prefix measurements to initialize analysis amplitude once before fitting, leaving the trained model free to change its scale. No separate decoder metadata.

### Center the initial joint response at the neutral symbol

Use JOINT_FIT=75 with the waveform experiment. Mode 75 neutralizes the initial activation mean by translating the encoder knots. The adjustment accounts for the fourfold scale before the joint activation. Uses no held observations.

### Fold fixed analysis scale into the initial KAN weights

Use JOINT_FIT=76 with the waveform experiment. Mode 76 is an equivalent parameterization of 71. The gradient scales by one quarter and an increment in the new coordinates must be four times as large. Only the first 108 weights use the adjusted step.

### Replaying the shared waveform experiments

With the checkpoint 545 evidence extracted beside this checkout, run

```
make -s test-wave-series MOMENT_DIR=../delivery/logs475/moments WAVE_DIR=../delivery/evidence/control MEDIA=../delivery/native
```

This runs modes 56 through 76 with 12 epochs each. To print the individual measurements substitute `test-joint-fit JOINT_FIT=75 MOMENT_EPOCHS=12` for `test-wave-series`. Use `test-wave-input` for file length, channel and frame RMS checks and `test-wave-swap` for stereo prediction traces. RMS alignment catches mismatched captures but cannot verify sample identity. Check the archive digests first.

The first two thirds of each sequence fit the weights. The final third evaluates frozen weights with access to the source for selecting one of 27 joint words. Columns 8, 10 and 13 report the held joint loss, visual loss before clipping and PCM error respectively. Average column 13 only over titles with audio. These source assisted results on repeatedly explored captures measure fitting capacity. They exclude signaling costs and cannot predict a VMAF gain.

Use JOINT_FIT=77 with the waveform experiment. A fixed ternary grid cannot adapt one axis to another. Train two nine knot splines from axis 1 to axis 2 and apply their exact inverse to every candidate and received word. Softsign bounds gain between 0.5 and 1.5. Sparse joint loss fell slightly but high rate loss rose. Both directions pass numerical differentiation and all 27 words round trip within 1e-12.

Use JOINT_FIT=78 with the waveform experiment. One way fitting leaves the conditioning coordinate untouched. Swap axes on odd epochs and reuse both learned edges. Freeze the canonical direction at reporting so decoding has no schedule dependency. Visual loss decreased slightly in both groups but joint loss rose.

Use JOINT_FIT=79 with the waveform experiment. Axis 0 cannot affect the first update. Let it transform the corrected axis 2 with 18 new coefficients. Reverse the order at synthesis and when differentiating. All six high rate waveform errors decreased but mean joint losses rose slightly.

Use JOINT_FIT=80 with the waveform experiment. Independent directional maps need 36 added weights. Apply one gain and translation dictionary to the two incoming directions of axis 2 and both inverses. The transpose sums both stages into 18 coefficients. Gradient checks include the 18 unused slots. Mean visual loss and high rate joint loss rose slightly.

Use JOINT_FIT=81 with the waveform experiment. A gain bound leaves conditioning derivatives unrestricted. Project both tables to magnitude 1/256 from zero initialization. Adjacent differences are at most 1/128. With support scale 8, shift and gain slopes are at most 1/64 and 1/32, gain exceeds 0.998 and both inverse displacements stay below 0.254 from a radius of 0.25. Each inverse row sum is below 1.024, so the composition is below 1.049 in infinity norm. Tests cover both signs and an unguarded neighbor. Sparse joint loss rose and high rate loss fell.

Use JOINT_FIT=82 with the waveform experiment. A first frame can be atypical. Project each prefix mean residual onto the segment from zero to its first frame value and initialize the decoder splines together. Test positive and negative offsets on two synthetic frames. Versus 75 initial prefix loss fell on all 16 and initial held loss on 14. Sparse held mean before training fell from 0.0295580 to 0.0283784. After fitting the sparse advantage reversed. Use only to study startup.

Use JOINT_FIT=83 with the waveform experiment. Uniform steps miss differences in gradient magnitude. Estimate the mean squared gradient of four disjoint prefix batches and update it with decay 7/8. Rescale only the seven joint readouts and illumination splines. Test a flat coordinate and known squared gradient. Of six head scales 3/64 gave a sparse improvement with lower mean joint loss in both bands. The high rate waveform regressed. Applying this to all parameters at 1/64 also regressed.

Use JOINT_FIT=84 with the waveform experiment. The warm table occupies 3744 bytes, including unused parameters. Save the 270 active head entries in 540 bytes using rounded bfloat16, clear the table and restore before fitting. Tests cover both endpoints and an excluded gap. This reduces snapshot size only. Mean high rate loss rose slightly and the largest RGB loss increase was below 0.000002.

The joint fitting layers reuse each input spline basis across outputs. Run test-joint-steps, test-codes, test-wave and test-lift for numerical checks.

Run make test-marginal with the waveform paths to print title, kbps, zero based knot index and change after removal in held joint, visual and audio losses. Mode 85 recomputes word selection each time. Positive deltas favor retaining that knot. These marginal effects need not add across removals.

Use JOINT_FIT=86 with the waveform experiment. Independent clipping distorts the ratios of the four scaled observations. Use the same peak divisor for all active lanes and exclude the absent audio lane. Synthetic checks verify that a missing track has no influence and a present track scales all four together. Caps 4, 5, 6 and 8 were explored. At 5 the sparse mean joint error decreased on the strength of two wins, but high rate joint error rose. Cap 8 was inactive.

Use JOINT_FIT=87 with the waveform experiment. Additive decoder corrections are unbounded. Use a separate radius for each RGB offset and PCM envelope from prefix residual RMS with a 1/32 floor. Apply the same response during search and reconstruction. Verify half radius and derivative 1/4 at the knee. Of five radii from 2 to 32 times RMS, 32 had lowest mean joint loss in both groups. Versus 83 high rate joint and visual means improved, but sparse joint loss rose in seven of eight cases. Keep as an optional bounded alternative. Four radii would need signaling.

Use JOINT_FIT=88 with the waveform experiment. Final weights forgot more than 1% of the best early quarter score on three prefixes. Track one feasible snapshot across epochs including startup, replacing it when it loses feasibility or a lower prefix loss satisfies the bound. Check both rejection and mandatory replacement. Restoring earlier weights in six cases left all 16 within 1% on exact reevaluation. Held mean joint loss improved slightly in both groups, with a 4K visual regression at 3000. TRACE_WAVE records selected epoch, best early loss, last early loss and restored early loss.

### Joint KAN fitting and retention

With the compact 558 checkpoint extracted beside a clean checkout, run

```
export MOMENT_DIR="$PWD/../delivery/logs475/moments"
export WAVE_DIR="$PWD/../delivery/evidence/control"
make -s test-lift test-marginal test-retention MEDIA=../delivery/native
make -s test-joint-fit MEDIA=../delivery/native MOMENT_EPOCHS=12 JOINT_FIT=88
```

Pass MEDIA on the make command line because the build assigns a default internally. Compare with 75 for the original centered model and 83 for warm moments alone. The optional variants are separate experiments. Mode 88 builds on 83 without the coupling variants or bounded decoder. The first two thirds of each title train the weights. Held measurements use source guided exhaustive selection over the same 27 possible joint words. The measured loss excludes clipping and any model or packet overhead.

The four rates label the requested rate of each capture. Check evidence/control/results.tsv for the physical stream rate before comparing titles. In particular the 4K inputs at targets 100 and 250 used 614.676 and 553.7424 kbps. These fitting reports cannot establish changes in delivered bitrate, VMAF or NEG.

Set JOINT_DIR to an existing empty directory for test-joint-fit with JOINT_FIT=83 and MOMENT_EPOCHS=12. Each KN41 file stores a little endian header, spline parameters, sample counts and one shared three trit word per native frame. Pipe base planar GBR through build/joint_render file.kan base.pcm output.pcm to reconstruct both modalities. Count the entire .kan file with the AA12 bytes. Use make test-render for dense head parity.

Run make test-render-parity with RENDER_REFERENCE pointing to the cd4679d renderer, JOINT_DIR set to the exported models and WAVE_DIR to native control PCM. Synthetic byte ramps test parity separately from full native quality measurements.

KN41 reconstruction now uses at most 792 bytes of frozen coefficient storage independent of the writable training arrays. The format is unchanged.

The compact decoder pairs positive and negative amplitude knots by radius at load time. Serialized weights are unchanged. Its two runtime tables now occupy 808 bytes before alignment.

The amplitude path evaluates both signed spline responses as a portable two lane vector. make test-render compares every signed input to scalar interpolation.

The renderer requests 64 byte alignment for readout and coefficient arrays. The signed pairs are 16 byte aligned on both channels. The serialized format has no padding change.

KN41 uses little endian binary64 knots in the open interval from negative 16 to positive 16. Nonfinite values are invalid. Run make test-render-bounds to exercise both boundaries and the two coefficient regions.

For frozen KN41 inference the renderer evaluates learned head edges at the three supported trit positions during loading. The original continuous splines remain active during fitting.

The experimental KN41 loader transposes the three learned responses of each edge into nine output lanes. It pads missing audio lanes once and retains the scalar addition order. Use make test-render-parity with a previous binary as RENDER_REFERENCE.

Use make render-footprint with ICACHE_LINE set to 32, 64 or 128. Override ICACHE_IMAGES with a space separated list of linked native executables. make test-render-footprint checks line coverage by enumeration.

make test-parallel-kan checks the experimental analysis lowering in tests/parallel_kan.mlir. Call analysis_basis with a finite array of up to 1212 scaled inputs, one per frame and modality lane. Policy 22 enables the soft support tail.

analysis_edges consumes the four lane basis with active count 3 for silent inputs or 4 for audible ones. The final three entries of each twelve value row are undefined for silent inputs and must be skipped.

analysis_reduce produces three shared prequantization coordinates per observation using the same active count as analysis_edges. Submit these kernels in order with a dependency between launches.

plane_sum and plane_mean consume planar GBR in native order with an area from one through 8294400 pixels per plane. The two kernels must execute in order. The three outputs are raw channel means in byte units.

analysis_project accepts the precomputed basis and the same dense theta and lane count as analysis_edges. It replaces both the edges and reduction launches. test-parallel-kan checks native scalar agreement and the number of emitted device kernels.

Use analysis_center before analysis_basis for the shared origin and range policies. The scaled input uses four positions per frame, even with only three active. Other optional input remapping modes are outside this kernel.

See [KN41.md](KN41.md) for full native comparisons, the optional contrast experiment and independent memory checks. Use make compare-render with WAVE_DIR, RENDERED and JOINT_DIR for complete paired results and make test-compare-render for corruption checks. The model file is counted in all experimental rates.

Use make test-kan-synthesis to build and check the experimental synthesis kernels. Supply kn_prepare with the validated compact knots and a cleared 81 double destination. Only the active columns are written.

kn_amplitude produces the continuous signed response before the shared gain and final scaling. The sample count covers interleaved values. Use one or two channels and skip silent inputs.

kn_plane consumes one full plane after the channel statistics are available. Supply the gain and shift from the joint output head. The destination is the original byte array.

Call kn_decode with validated words below 27 and the table from kn_prepare. Use a nine element output stride even for mono and silent tracks. One word supplies all heads.

kn_pcm writes a complete validated frame in place with original mono or interleaved stereo channel order. Pass the active nine slot readout row, original channel knots and total sample value count. Skip absent audio.

make test-kn-native compares both complete RGB modes and PCM through the host lowering against the reference renderer. Set KN_BASE to the control decoder, WAVE_DIR to the control directory and JOINT_DIR to exported models. Use absolute input paths and a separate build directory when running concurrent tests.

Build build/kn_archive and redirect its standard output to a fresh file. Use full or ac followed by AA12 and KN41 paths to pack, and base, model or mode followed by the archive path to extract. The little endian KAV1 comparison profile is limited to 16 MiB. Offsets 0, 4, 8 and 12 contain magic, header bytes, base bytes and mode (0 full, 1 preserve contrast). GBR8 at byte 16 means unsigned green, blue and red planes in native order. Payload validation remains the responsibility of each decoder.

The KAV1 field at offset 20 contains S16L for signed 16 bit little endian PCM. Zero is reserved for absence of audio. The sampling rate comes from the unchanged AA12 header.

Byte 24 starts the four character layout. MONO is a single channel, LRI2 is interleaved left then right and all zero bytes mean absent. The original channel counts must agree.

Offset 28 stores an unsigned little endian sample count per channel. Audio duration equals this count divided by the AA12 sample rate when present. Video duration equals the integer frame count divided by the AA12 frame rate. Do not round one timeline onto the other.

The KAV1 header may occupy 32 through 4096 bytes. After byte 32 each extension contains a little endian 16 bit tag and 16 bit payload length followed by that many bytes without padding. Tags 1 through 32767 are skippable. Unknown tags with bit 15 set and tag zero are rejected.

[KAV1.md](KAV1.md) documents make select-kn and test-kn-choice, including the archived full duration comparisons and instructions for extracting the selected joint streams.

make test-parallel-grid derives an experimental parallel query directly from the existing field_grid source and compares every output byte with serial evaluation on the host. This tests an existing field function separately from KN41 and makes no device timing claim.

test-parallel-kan includes single ULP boundary probes. The terminal knot uses interval seven with right weight one. Zero and its predecessor use interval zero.

For A0691 run `make test-kan-learning`. Supply legal words, up to 303 observations and a nine column gradient stride with 7 to 9 active outputs. The parallel reduction returns compact wire order derivatives. GPU checks cover compilation only.

A0692 adds `kn_moments` to `make test-kan-learning`. Pass disjoint gradient and moment buffers with a half open range inside 4096 entries. This standalone path leaves the gradient available for inspection.

A0693 builds `kn_fused` inside `make test-kan-learning` from the native optimizer source. Use it in place of standalone moments to update and clear active lanes in a single launch.

A0694 provides `kn_check` for parallel optimizer preflight. Use a positive finite inverse loss scale and inspect every tile before accepting the candidate. Test with `make test-kan-learning`.

Use `kn_transfer` for A0695 with disjoint live and candidate buffers in a single ordered stream. Snapshot all four before an attempt. Check gradients before consumption and keep the verdict unchanged through all four publish launches. Exclude readers until completion.

A0696 adds `tests/kn_arena.ll`. Initialize one two counter ledger per device, serialize ownership operations, use a fresh null slot per optimizer and release after stream completion. The test substitutes host callbacks with the same ABI.

For A0700 call `kn_replace` only with an idle arena, separate staging slot and synchronous callbacks. A return of negative two preserves staging ownership for explicit release. The driver contract requires failed frees to retain ownership.

A0453 makes `JOINT_FILE` fail with status 24 for input aliases or unreadable identity metadata. Use `make test-model-files` for collision coverage. This checks stable local paths and assumes exclusive access during export.

A0456 publishes `JOINT_FILE` with private temporary file permissions. Replacement creates a new inode. Use ordinary files in an exclusively managed writable directory. Status 25 means staging or publication failed.

A0459 reports write, flush, sticky error, close, rename and cleanup failures on standard error. Run `make test-model-files` for injected interruptions and preservation checks.

See [KN42.md](KN42.md) for A0080, the native joint model format, full corpus results, regressions and replay instructions. `make route-kn` uses reference scores during encoding. The renderer receives no reference or route side channel.

### Native 100 kbps tone experiment

The [W100 tone experiment](W100.md#native-tone-response-at-100-kbps) learns a time dependent spline of each channel activation. On the full synthetic 4K chart it raised VMAF from 73.32 to 74.76 at 75.19 kbps including audio. The three 1080p streams remain unchanged. See the linked measurements for frame regressions and reproduction instructions. This is an offline native experiment outside the production gallery.

### Additional 100 kbps video tests

[Six additional sequences](UNSEEN100.md) compare the J100 base with spatial and temporal corrections on identical latent states. Tone improved RGB PSNR on six clips but improved VMAF on only one.

### More temporal capacity at 100 kbps

[The native M100 experiment](M100.md) raises mean VMAF on six development sequences from 24.20 to 37.03 with the same bytes per clip. Selection keeps the original Shapes packet. The four earlier gallery sources also retain their previous experimental streams because the new tracked profile regressed on each. The public gallery is unchanged.

The [additional native profiles](M100.md#additional-profiles-at-identical-file-length) raised the same six clip mean to 38.61 VMAF. Shapes gained 8.34 points and Mobile gained 1.14 at unchanged file length.
