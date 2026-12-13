# AAA engineering backlog

These 1,000 proposals are ranked by dependency, likely benefit to sparse joint compression, risk and measurement cost. The first two groups establish reliable comparisons. Then prioritize the shared neural representation, perceptual fidelity and native PCM before pursuing speed. The list is a work plan. Only checked entries have implementation, verification and documentation evidence in PROGRESS.md.

For each proposal, identify the current failure or limitation, design the smallest meaningful change, implement in the relevant MLIR kernel, LLVM module or build target, then compare against the accepted revision. Keep independently useful controls even when the experiment they evaluate fails. A negative trial alone does not close the proposed improvement. Record results by ID, update usage or design documentation, commit and verify the branch on origin. If a candidate overlaps an earlier implementation, define a distinct measurable extension before counting it.

Quality experiments use the same checkpoint and the complete native corpus at 100 and 250 kbps first, followed by 3000 and 10000. Check standard VMAF, NEG, RGB PSNR, audio PSNR, actual joint rate and runtime. Changes outside the learning path need a regression test for their failure mode and unchanged reconstruction where applicable. Keep one joint representation, native RGB and native sample timing. Browser work remains deferred during the user requested WASM pause.

## 1. Comparable quality measurements

* [x] A0001 Score standard VMAF and NEG in one decode
* [x] A0002 Retain per frame metric JSON
* [x] A0003 Compute signed PCM peak SNR from exact sample errors
* [x] A0004 Measure native RGB SSIM
* [x] A0005 Summarize component PSNR separately
* [x] A0006 Measure total bitrate from serialized bytes
* [x] A0007 Expose encoder and decoder cost separately in the summary
* [x] A0008 Emit machine readable quality rows
* [x] A0009 Distinguish missing audio from zero scores
* [x] A0010 Fingerprint the evaluated checkpoint

## 2. Reliable evaluation

* [x] A0011 Propagate linker failures
* [x] A0012 Propagate MLIR pipeline failures on older Make
* [x] A0013 Reject incomplete checkpoints
* [x] A0014 Validate reference RGB lengths
* [x] A0015 Validate native PCM lengths
* [x] A0016 Reject unknown source names
* [x] A0017 Detect duplicate matrix entries
* [x] A0018 Lock each evaluation directory
* [x] A0019 Clean up failed score pipelines
* [x] A0020 Publish the summary only after the complete matrix passes

## 3. Sparse KAN training

* [x] A0021 Improve detail supervision in the slower sparse knot band
* [x] A0022 Balance fidelity in the fast knot band
* [x] A0023 Restore contrast near the second reference threshold
* [ ] A0024 Bound overshoot of training targets smoothly
* [ ] A0025 Learn channel specific objective scales
* [ ] A0026 Protect neutral colors during fitting
* [ ] A0027 Regularize saturation of outer coefficients
* [ ] A0028 Balance training across rare knot hits
* [ ] A0029 Adapt first moments by observation count
* [ ] A0030 Scale optimizer steps by latent variance

## 4. Full frame structure

* [ ] A0031 Penalize mean brightness error
* [ ] A0032 Match variance of each plane
* [ ] A0033 Match covariance between RGB channels
* [ ] A0034 Supervise global normalized correlation
* [ ] A0035 Balance flat and textured frame gradients
* [ ] A0036 Penalize highlight skew drift
* [ ] A0037 Align soft black level quantiles
* [ ] A0038 Learn midtone response curves
* [ ] A0039 Adapt robust loss width to outliers
* [ ] A0040 Balance structural and sample gradient norms

## 5. Temporal quality

* [ ] A0041 Penalize decoded brightness flicker
* [ ] A0042 Match frame difference energy
* [ ] A0043 Suppress color drift across references
* [ ] A0044 Weight temporal gradients by visual novelty
* [ ] A0045 Stabilize output after resets
* [ ] A0046 Learn recurrent exposure compensation
* [ ] A0047 Bound slow neutral color shifts
* [ ] A0048 Identify repeated source frames in latent space
* [ ] A0049 Train against motion reversal error
* [ ] A0050 Penalize temporal contrast pumping

## 6. Spline geometry

* [ ] A0051 Learn ordered interior positions
* [ ] A0052 Adapt supports to channel occupancy
* [ ] A0053 Anchor residual edges at exact silence
* [ ] A0054 Constrain extrapolation beyond support
* [ ] A0055 Learn asymmetric negative tails
* [ ] A0056 Regularize slope discontinuities
* [ ] A0057 Implement continuous quadratic edges
* [ ] A0058 Bound gradients for near coincident knots
* [ ] A0059 Learn monotone companding curves
* [ ] A0060 Distill wide curves to a compact grid

## 7. Analysis gradients

* [ ] A0061 Differentiate joint coupling
* [ ] A0062 Propagate error through feature centering
* [ ] A0063 Backpropagate audio synthesis slopes
* [ ] A0064 Differentiate modulation gains
* [ ] A0065 Train prediction through reconstructed inputs
* [ ] A0066 Correct clipped gradient surrogates
* [ ] A0067 Account for dead zones in derivatives
* [ ] A0068 Add training only stochastic rounding
* [ ] A0069 Unroll one preceding accepted frame
* [ ] A0070 Learn scale gradients from actual length

## 8. Joint representation

* [ ] A0071 Encode learned second moments
* [ ] A0072 Condition common scale on activity
* [ ] A0073 Learn shared centering
* [ ] A0074 Penalize redundant coordinates
* [ ] A0075 Add a nonlinear joint bottleneck
* [ ] A0076 Condition channel energy on visual uncertainty
* [ ] A0077 Learn cross modal gates
* [ ] A0078 Prevent coordinate collapse
* [ ] A0079 Train resilience to one missing coordinate
* [ ] A0080 Increase effective dimension at constant rate

## 9. Joint quantization

* [ ] A0081 Train a shared compander
* [ ] A0082 Predict steps from synchronized state
* [ ] A0083 Search coordinate pairs together
* [ ] A0084 Add reverse coordinate refinement
* [ ] A0085 Prune candidates by distortion bounds
* [ ] A0086 Validate candidates through actual synthesis
* [ ] A0087 Include entropy cost in integer decisions
* [ ] A0088 Model uncertainty inside each bin
* [ ] A0089 Optimize common zero bin width
* [ ] A0090 Anneal soft decisions toward integer codes

## 10. Rate and distortion search

* [ ] A0091 Cache nondominated candidates
* [ ] A0092 Evaluate perceptual cost of complete packets
* [ ] A0093 Include native waveform cost in selection
* [ ] A0094 Tune common rate multiplier online
* [ ] A0095 Penalize sustained poor reconstruction
* [ ] A0096 Bound the search cost
* [ ] A0097 Handle nonmonotone size curves
* [ ] A0098 Reuse prior optimal brackets
* [ ] A0099 Refine near entropy discontinuities
* [ ] A0100 Select under total byte constraints

## 11. Visual KAN capacity

* [ ] A0101 Train middle scale edges
* [ ] A0102 Train fine scale edges
* [ ] A0103 Condition output logits on common embedding
* [ ] A0104 Learn hidden activation curves
* [ ] A0105 Replace linear skip with nonlinear edges
* [ ] A0106 Learn RGB response interactions
* [ ] A0107 Share curve dictionaries across related edges
* [ ] A0108 Learn branch confidence
* [ ] A0109 Allocate coefficients to high curvature edges
* [ ] A0110 Prune ineffective edges after fitting

## 12. Audio KAN capacity

* [ ] A0111 Learn waveform response per channel
* [ ] A0112 Add stereo interaction edges
* [ ] A0113 Learn coarse energy curves
* [ ] A0114 Supervise fine audio splines
* [ ] A0115 Weight quiet sample errors continuously
* [ ] A0116 Stabilize exact zero output
* [ ] A0117 Train bounded peak recovery
* [ ] A0118 Condition on visual novelty
* [ ] A0119 Model channel imbalance
* [ ] A0120 Learn DC error correction

## 13. Bidirectional coupling

* [ ] A0121 Synchronize input normalization
* [ ] A0122 Learn bounded coupling gains
* [ ] A0123 Train alternating coupling order
* [ ] A0124 Add a second reversible stage
* [ ] A0125 Tie shape dictionaries across directions
* [ ] A0126 Condition coupling on uncertainty
* [ ] A0127 Optimize post inversion entropy
* [ ] A0128 Limit inverse sensitivity
* [ ] A0129 Stabilize coupling near silence
* [ ] A0130 Learn forgetting at modality changes

## 14. Joint temporal prediction

* [ ] A0131 Use two past joint vectors
* [ ] A0132 Learn velocity response edges
* [ ] A0133 Gate long history by confidence
* [ ] A0134 Adapt prediction offsets
* [ ] A0135 Learn error dependent updates
* [ ] A0136 Concentrate knots at frequent residuals
* [ ] A0137 Estimate uncertainty per coordinate
* [ ] A0138 Represent intermodal lag recurrently
* [ ] A0139 Expand support during transients
* [ ] A0140 Learn reset priors

## 15. Learned entropy

* [ ] A0141 Predict scales from shared state
* [ ] A0142 Train zero probability edges
* [ ] A0143 Predict signs using joint history
* [ ] A0144 Learn nonlinear tail probabilities
* [ ] A0145 Estimate escape likelihood
* [ ] A0146 Adapt mixture weights to surprise
* [ ] A0147 Calibrate rare logits
* [ ] A0148 Factor joint vector autoregressively
* [ ] A0149 Predict precision from entropy state
* [ ] A0150 Synchronize probability floors

## 16. Low rate control

* [ ] A0151 Estimate first reference complexity
* [ ] A0152 Learn reference share from history
* [ ] A0153 Forecast remaining total cost
* [x] A0154 Track irregular final group debt
* [ ] A0155 Account for variable model overhead
* [ ] A0156 Bound packet peaks at cuts
* [ ] A0157 Learn retry spacing
* [ ] A0158 Reduce quantizer underfill
* [x] A0159 Report infeasible rates
* [ ] A0160 Stabilize feedback during silence

## 17. Reference placement

* [ ] A0161 Select interval by novelty
* [ ] A0162 Detect scene cuts from joint embeddings
* [ ] A0163 Handle gradual fades
* [ ] A0164 Price predictor resets
* [ ] A0165 Align references to uncertainty peaks
* [ ] A0166 Extend static scene intervals
* [ ] A0167 Constrain join delay
* [ ] A0168 Plan seekable references with lookahead
* [ ] A0169 Reserve future reset cost
* [ ] A0170 Learn recovery after forced resets

## 18. Temporal visual model

* [ ] A0171 Train spline state transitions
* [ ] A0172 Learn recurrent reset functions
* [ ] A0173 Learn recurrent update functions
* [ ] A0174 Bound recurrent gain
* [ ] A0175 Separate slow and transient memory
* [ ] A0176 Adapt decay to frame duration
* [ ] A0177 Train multiple prediction horizons
* [ ] A0178 Gate feedback by reconstruction confidence
* [ ] A0179 Match recurrent training precision to decode
* [ ] A0180 Correct drift with sparse state refresh

## 19. Visual analysis

* [ ] A0181 Adapt prequantization feature gains
* [ ] A0182 Learn channel origin shifts
* [ ] A0183 Train nonlinear scale fusion
* [ ] A0184 Supervise coarse sparsity
* [ ] A0185 Model full frame feature competition
* [ ] A0186 Learn phase sensitive residuals
* [ ] A0187 Normalize activation tails
* [ ] A0188 Protect weak texture activations
* [ ] A0189 Reduce fine and middle redundancy
* [ ] A0190 Train a global illumination latent

## 20. Visual synthesis

* [ ] A0191 Learn latent interpolation curves
* [ ] A0192 Supervise coordinate derivatives
* [ ] A0193 Preserve constant fields
* [ ] A0194 Estimate fine restoration confidence
* [ ] A0195 Condition detail on coarse uncertainty
* [ ] A0196 Replace fixed phase tying with learned sharing
* [ ] A0197 Suppress phase inconsistent color
* [ ] A0198 Separate red and blue output curves
* [ ] A0199 Train continuous coordinate conditioning
* [ ] A0200 Calibrate softsign output range

## 21. Model initialization

* [ ] A0201 Find a neutral joint origin
* [ ] A0202 Estimate initial analysis gain
* [ ] A0203 Fit supports during preflight
* [ ] A0204 Train a transferable starting basis
* [ ] A0205 Seed the predictor from observed dynamics
* [ ] A0206 Calibrate first frame offsets jointly
* [ ] A0207 Remove redundant initial scale factors
* [ ] A0208 Initialize entropy contexts from model priors
* [ ] A0209 Optimize startup packet representativeness
* [ ] A0210 Warm up moments with source statistics

## 22. Model representation

* [ ] A0211 Quantize header knots
* [ ] A0212 Learn header precision by layer
* [ ] A0213 Encode sparse parameter changes
* [ ] A0214 Pack only active edges
* [ ] A0215 Compress optimizer priors
* [ ] A0216 Learn delta distributions
* [ ] A0217 Describe parameter layout by version
* [ ] A0218 Deduplicate shared curves
* [ ] A0219 Support incremental model refinement
* [ ] A0220 Measure header benefit per bit

## 23. Training schedule

* [ ] A0221 Select fitting frames by surprise
* [ ] A0222 Balance early and late supervision
* [ ] A0223 Increase updates near cuts
* [ ] A0224 Weight updates by duration
* [ ] A0225 Replay complete embeddings within memory bounds
* [ ] A0226 Reject unstable shadow steps
* [ ] A0227 Adapt training horizon to sample count
* [ ] A0228 Schedule fine fitting by residual energy
* [ ] A0229 Prevent catastrophic forgetting
* [ ] A0230 Validate final weights on early states

## 24. Gradient verification

* [ ] A0231 Numerically check spline derivatives
* [ ] A0232 Verify quantization surrogate convergence
* [ ] A0233 Verify nonlinear skip gradients
* [ ] A0234 Detect nonfinite gradients
* [ ] A0235 Clip by layer norm
* [ ] A0236 Accumulate sparse gradients with compensation
* [ ] A0237 Preserve activation masks on backward pass
* [ ] A0238 Measure cross modal gradient conflict
* [ ] A0239 Normalize gradients by knot visits
* [ ] A0240 Check full output bias map derivatives

## 25. Optimization

* [ ] A0241 Correct Adam startup bias
* [ ] A0242 Apply proximal knot relocation
* [ ] A0243 Adapt decay to autocorrelation
* [ ] A0244 Estimate curvature of sensitive edges
* [ ] A0245 Restart moments after reorientation
* [ ] A0246 Scale steps by parameter confidence
* [ ] A0247 Separate decay from gradient updates
* [ ] A0248 Enforce bounded trust regions
* [ ] A0249 Select models using reconstructed validation loss
* [ ] A0250 Learn update damping from feedback

## 26. Learning stability

* [ ] A0251 Freeze inactive coefficients
* [ ] A0252 Reset invalid moments
* [ ] A0253 Constrain maximum slope
* [ ] A0254 Limit curvature change per packet
* [ ] A0255 Track loss after accepted steps
* [ ] A0256 Restore last finite parameters
* [ ] A0257 Isolate retry statistics
* [ ] A0258 Prevent adaptation on failed writes
* [ ] A0259 Detect rounding stalled parameters
* [ ] A0260 Limit accumulated drift between resets

## 27. Differentiable rate

* [ ] A0261 Estimate expected range length
* [ ] A0262 Differentiate logits into shared coordinates
* [ ] A0263 Train a common distortion predictor
* [ ] A0264 Fit a proxy for reset cost
* [ ] A0265 Smooth zero bin probabilities
* [ ] A0266 Calibrate rate surrogate to bytes
* [ ] A0267 Price packet padding during training
* [ ] A0268 Separate startup and steady entropy
* [ ] A0269 Adapt regularization to rate debt
* [ ] A0270 Weight symbols by decoder sensitivity

## 28. Adaptive reconstruction

* [ ] A0271 Train noise estimation edges
* [ ] A0272 Estimate uncertainty by scale
* [ ] A0273 Combine temporal and spatial uncertainty
* [ ] A0274 Restore sparse tails with nonlinear edges
* [ ] A0275 Condition output on quantizer step
* [ ] A0276 Learn phase noise compensation
* [ ] A0277 Adapt confidence after resets
* [ ] A0278 Train neutral reconstruction for zero codes
* [ ] A0279 Use prediction variance in synthesis
* [ ] A0280 Distill consistency between adjacent rates

## 29. Native stereo learning

* [ ] A0281 Learn reversible stereo latent coupling
* [ ] A0282 Supervise channel peaks independently
* [ ] A0283 Preserve interchannel correlation
* [ ] A0284 Penalize unintended polarity reversal
* [ ] A0285 Learn stereo loudness priors
* [ ] A0286 Detect mono collapse
* [ ] A0287 Recover quiet channels
* [ ] A0288 Bound asymmetric quantization bias
* [ ] A0289 Condition stereo cues on motion
* [ ] A0290 Test channel swap equivariance

## 30. Native mono learning

* [ ] A0291 Suppress silence leakage
* [ ] A0292 Penalize DC accumulation
* [ ] A0293 Track evolving peak error
* [ ] A0294 Preserve transient onset amplitude
* [ ] A0295 Stabilize sustained notes
* [ ] A0296 Predict amplitude dependent uncertainty
* [ ] A0297 Train quiet envelope recovery
* [ ] A0298 Protect waveform polarity
* [ ] A0299 Preserve trailing silence
* [ ] A0300 Stabilize transitions out of silence

## 31. Waveform loss

* [ ] A0301 Penalize derivative mismatch
* [ ] A0302 Train a robust waveform likelihood
* [ ] A0303 Normalize by complete buffer energy
* [ ] A0304 Match crest factor
* [ ] A0305 Supervise whole buffer autocorrelation
* [ ] A0306 Preserve continuity across native frame boundaries
* [ ] A0307 Weight transients by likelihood
* [ ] A0308 Add a smooth peak penalty
* [ ] A0309 Balance signed and absolute errors
* [ ] A0310 Learn masking from recurrent features

## 32. Audio analysis

* [ ] A0311 Adapt support to native sample count
* [ ] A0312 Learn asymmetric waveform companding
* [ ] A0313 Normalize coarse gains online
* [ ] A0314 Predict waveform residual bias
* [ ] A0315 Regularize audio state norms
* [ ] A0316 Train odd length edge handling
* [ ] A0317 Improve conditioning under sparse visuals
* [ ] A0318 Learn quiet signal priors
* [ ] A0319 Decorrelate audio latent units
* [ ] A0320 Calibrate nonlinear fine residuals

## 33. Audio synthesis

* [ ] A0321 Learn continuous sample coordinate response
* [ ] A0322 Train audio state decay
* [ ] A0323 Track phase confidence across frames
* [ ] A0324 Restore channel dependent dynamics
* [ ] A0325 Bound full scale prediction
* [ ] A0326 Reduce transient overshoot
* [ ] A0327 Train high precision silence recovery
* [ ] A0328 Predict detail gain from total stream pressure
* [ ] A0329 Handle final state explicitly
* [ ] A0330 Verify channel specific decoder derivatives

## 34. Media timing

* [ ] A0331 Carry rational time bases
* [ ] A0332 Use exact sample boundary accumulation
* [ ] A0333 Record source presentation times
* [ ] A0334 Handle unequal stream starts
* [ ] A0335 Preserve partial final PCM
* [ ] A0336 Detect timestamp discontinuities
* [ ] A0337 Represent variable frame durations
* [ ] A0338 Prevent long sample count overflow
* [ ] A0339 Distinguish silent tracks from missing tracks in headers
* [ ] A0340 Verify client end times

## 35. Corpus diversity

* [x] A0341 Define held out source manifests
* [x] A0342 Enforce training split isolation
* [x] A0343 Stratify by motion
* [x] A0344 Stratify by texture
* [x] A0345 Track exposure distributions
* [ ] A0346 Find near duplicates across splits
* [ ] A0347 Cover native speech with motion
* [ ] A0348 Cover music with low visual activity
* [ ] A0349 Cover rapid exposure changes
* [ ] A0350 Assess generalization across capture devices

## 36. Perceptual evaluation

* [x] A0351 Report worst decile VMAF
* [x] A0352 Report zero score fraction
* [x] A0353 Measure quality after references
* [x] A0354 Track longest low score run
* [x] A0355 Quantify standard versus NEG gap
* [x] A0356 Measure temporal SSIM variation
* [x] A0357 Report mean RGB channel errors
* [x] A0358 Track saturated pixel change
* [x] A0359 Measure brightness drift
* [x] A0360 Measure slow hue drift

## 37. Audio evaluation

* [x] A0361 Report per channel PCM PSNR
* [x] A0362 Measure worst absolute waveform error
* [x] A0363 Measure mean sample bias
* [x] A0364 Score silence noise floor
* [x] A0365 Compare interchannel correlation
* [x] A0366 Report energy ratio
* [x] A0367 Count full scale samples
* [x] A0368 Measure waveform boundary jumps
* [x] A0369 Report peak timing drift
* [x] A0370 Measure signal correlated error

## 38. Rate evaluation

* [x] A0371 Report model overhead
* [x] A0372 Report reference cost fraction
* [x] A0373 Summarize packet size percentiles
* [x] A0374 Measure rolling peak bitrate
* [x] A0375 Measure maximum accumulated debt
* [x] A0376 Report target deviation in basis points
* [x] A0377 Track debt after resets
* [x] A0378 Measure unused final capacity
* [x] A0379 Detect persistent saturation
* [x] A0380 Measure cost during silence

## 39. Quality gates

* [x] A0381 Compare with a pinned baseline automatically
* [x] A0382 Separate model and source revisions
* [x] A0383 Gate worst clip regression
* [x] A0384 Estimate nondominated quality frontier
* [x] A0385 Compute BD rate on overlapping curves
* [x] A0386 Bootstrap paired change intervals by clip
* [x] A0387 Interpolate equal actual rate scores
* [x] A0388 Enforce audio regression limits
* [x] A0389 Compare at equal model overhead
* [x] A0390 Detect rate quality inversions

## 40. Ablation controls

* [ ] A0391 Isolate visual analysis splines
* [ ] A0392 Isolate PCM analysis splines
* [ ] A0393 Measure RGB synthesis edge contribution
* [ ] A0394 Measure waveform edge contribution
* [ ] A0395 Compare trained and frozen coupling
* [ ] A0396 Compare adaptive and frozen predictors
* [ ] A0397 Separate conditioning from shared coding gain
* [ ] A0398 Isolate centering gain
* [ ] A0399 Measure scale fusion contribution
* [ ] A0400 Separate online and final fitting benefits

## 41. Packet framing

* [ ] A0401 Centralize little endian access
* [ ] A0402 Validate length before allocation
* [ ] A0403 Detect incomplete model payloads
* [ ] A0404 Reject unknown critical flags
* [ ] A0405 Version timing extensions
* [ ] A0406 Mark independent reset boundaries
* [ ] A0407 Check flag combinations
* [ ] A0408 Bound metadata size
* [ ] A0409 Validate integrity before adaptation
* [ ] A0410 Define deterministic stream termination

## 42. Payload validation

* [ ] A0411 Enforce vector cardinality
* [ ] A0412 Check absolute coordinate bounds
* [ ] A0413 Validate predictor deltas before addition
* [ ] A0414 Distinguish invalid symbol from zero
* [ ] A0415 Require canonical shared steps
* [ ] A0416 Check temporal prerequisites
* [ ] A0417 Detect surplus entropy bytes
* [ ] A0418 Check PCM presence against stream header
* [ ] A0419 Validate packet sample counts
* [ ] A0420 Verify latent extents against scales

## 43. Range coding

* [ ] A0421 Check interval endpoints
* [ ] A0422 Prevent interval collapse
* [ ] A0423 Bound carry propagation
* [ ] A0424 Guarantee progress on zero runs
* [ ] A0425 Expose exhausted input
* [ ] A0426 Verify terminal flush size
* [ ] A0427 Add carry stress vectors
* [ ] A0428 Optimize normalization shifts
* [ ] A0429 Check range state after retries
* [ ] A0430 Measure probability rounding redundancy

## 44. Entropy contexts

* [ ] A0431 Separate model indices by role
* [ ] A0432 Cap context memory
* [ ] A0433 Reset contexts on references
* [ ] A0434 Freeze updates during discarded probes
* [ ] A0435 Prevent saturated sign bias
* [ ] A0436 Update rare contexts without underflow
* [ ] A0437 Normalize counts before overflow
* [ ] A0438 Digest context state for diagnostics
* [ ] A0439 Measure shared context transfer
* [ ] A0440 Compare predicted and emitted residual length

## 45. Container portability

* [ ] A0441 Declare RGB plane order
* [ ] A0442 Derive header size by version
* [ ] A0443 Describe signed PCM representation
* [ ] A0444 Record channel layout
* [ ] A0445 Specify coefficient bounds
* [ ] A0446 Specify numeric rounding semantics
* [ ] A0447 Add cross revision fixtures
* [ ] A0448 Preserve exact duration metadata
* [ ] A0449 Define optional extension skipping
* [ ] A0450 Reject obsolete models before decode

## 46. File integrity

* [ ] A0451 Handle short model writes
* [ ] A0452 Check final header seek
* [ ] A0453 Reject aliased input and output
* [ ] A0454 Close handles on allocation failure
* [ ] A0455 Check buffered flush failures
* [ ] A0456 Stage output before replacing files
* [ ] A0457 Detect early reference EOF
* [ ] A0458 Reject inconsistent media durations
* [ ] A0459 Diagnose interrupted finalization
* [ ] A0460 Verify closed packet counts

## 47. Decoder validation

* [x] A0461 Bound dimensions before multiplication
* [ ] A0462 Validate tensor element counts
* [ ] A0463 Reject zero frame duration
* [ ] A0464 Check signed channels before widening
* [ ] A0465 Limit temporary allocation from geometry
* [ ] A0466 Reject nonfinite coefficients
* [ ] A0467 Detect missing entropy initialization
* [ ] A0468 Validate recycled state
* [ ] A0469 Reject invalid sampling requests
* [ ] A0470 Report failing packet ordinal

## 48. Stream protocol

* [ ] A0471 Negotiate stream revision
* [ ] A0472 Transmit presentation clock
* [ ] A0473 Signal client readiness
* [ ] A0474 Negotiate reset capability
* [ ] A0475 Frame feedback independently
* [ ] A0476 Acknowledge packet sequence
* [ ] A0477 Carry decoder queue depth
* [ ] A0478 Signal planned shutdown
* [ ] A0479 Version utility reports
* [ ] A0480 Define reconnect semantics

## 49. Late joins

* [ ] A0481 Cache latest complete reference
* [ ] A0482 Deliver coherent join state
* [ ] A0483 Queue packets during catchup
* [ ] A0484 Bound replay by duration
* [ ] A0485 Predict replay cost
* [ ] A0486 Align join audio clock
* [ ] A0487 Reject deltas before reset
* [ ] A0488 Ignore stale generation feedback
* [ ] A0489 Report time to first display
* [ ] A0490 Retire obsolete replay buffers

## 50. Flow control

* [ ] A0491 Bound per client queues
* [ ] A0492 Isolate slow readers
* [ ] A0493 Coordinate retransmission with decoder state
* [ ] A0494 Enforce write deadlines
* [ ] A0495 Assemble partial feedback
* [ ] A0496 Preserve boundaries across partial sends
* [ ] A0497 Retry interrupted socket operations
* [ ] A0498 Bound outstanding send memory
* [ ] A0499 Expose disconnect causes
* [ ] A0500 Avoid busy waiting in accept loops

## 51. Client lifecycle

* [ ] A0501 Release neural state on disconnect
* [ ] A0502 Support repeated joins and leaves
* [ ] A0503 Handle departure during references
* [ ] A0504 Reclaim idle sessions
* [ ] A0505 Reject stale descriptors
* [ ] A0506 Defer destruction during feedback
* [ ] A0507 Start with no clients
* [ ] A0508 Track pending clients separately
* [ ] A0509 Remove fixed peer limits in adaptation
* [ ] A0510 Verify simultaneous teardown

## 52. Encoder strategy

* [ ] A0511 Normalize utility units
* [ ] A0512 Bound best response by uncertainty
* [ ] A0513 Discount delayed reports
* [ ] A0514 Estimate action regret
* [ ] A0515 Compare gap to feasible alternatives
* [ ] A0516 Feed measured load into utility
* [ ] A0517 Use causal priors for absent feedback
* [ ] A0518 Suppress oscillatory step changes
* [ ] A0519 Adapt cadence to aggregate latency
* [ ] A0520 Measure equilibrium under client churn

## 53. Decoder strategy

* [ ] A0521 Adapt synthesis effort to utility
* [ ] A0522 Separate local and shared learning state
* [ ] A0523 Measure presentation deadline misses
* [ ] A0524 Report adaptation uncertainty
* [ ] A0525 Cap local learning time
* [ ] A0526 Model deadline quality loss
* [ ] A0527 Handle stale utility weights
* [ ] A0528 Apply proximal recovery
* [ ] A0529 Restore settings after overload
* [ ] A0530 Track convergence on stationary content

## 54. Feedback aggregation

* [ ] A0531 Estimate weighted utility quantiles
* [ ] A0532 Robustly combine load outliers
* [ ] A0533 Weight by observation duration
* [ ] A0534 Normalize heterogeneous devices
* [ ] A0535 Detect correlated stalls
* [ ] A0536 Debias quiet clients
* [ ] A0537 Signal population changes
* [ ] A0538 Limit one peer’s influence
* [ ] A0539 Track report age distribution
* [ ] A0540 Measure fairness under contention

## 55. Runtime controller

* [ ] A0541 Implement a rolling compute budget
* [ ] A0542 Forecast inference deadlines
* [ ] A0543 Reserve PCM synthesis time
* [ ] A0544 Measure packet service time
* [ ] A0545 Learn runtime cost of search
* [ ] A0546 Defer optional fitting under pressure
* [ ] A0547 Choose parallelism by efficiency
* [ ] A0548 Account for cached reference work
* [ ] A0549 Prioritize safe reset completion
* [ ] A0550 Recover quality gradually after stalls

## 56. Network verification

* [ ] A0551 Compare loopback and local packets
* [ ] A0552 Exercise interrupted handshakes
* [ ] A0553 Inject deterministic feedback delays
* [ ] A0554 Test a stalled reader
* [ ] A0555 Verify reconnect PCM alignment
* [ ] A0556 Measure repeated join convergence
* [ ] A0557 Exercise variable report frequencies
* [ ] A0558 Test slow client isolation
* [x] A0559 Enforce bounded shutdown
* [ ] A0560 Verify reference replay state

## 57. Clock synchronization

* [ ] A0561 Estimate peer clock offset
* [ ] A0562 Estimate drift from acknowledgments
* [ ] A0563 Filter clock discontinuities
* [ ] A0564 Measure lateness by modality
* [ ] A0565 Align initial presentation
* [ ] A0566 Preserve timeline across resets
* [ ] A0567 Reject timestamp regression
* [ ] A0568 Measure drift in samples
* [ ] A0569 Test fractional rate clocks
* [ ] A0570 Use monotonic feedback time

## 58. Playback buffering

* [ ] A0571 Adapt startup depth to jitter
* [ ] A0572 Queue joint packets atomically
* [ ] A0573 Bound duration separately from bytes
* [ ] A0574 Preserve reference state during stalls
* [ ] A0575 Report pending PCM duration
* [ ] A0576 Log underflow ordinals
* [ ] A0577 Separate late arrivals from missing input
* [ ] A0578 Resume at next complete reset
* [ ] A0579 Prevent duplicate PCM delivery
* [ ] A0580 Test jitter recovery without input loss

## 59. Independent decoding

* [ ] A0581 Build a validated reference index
* [ ] A0582 Seek to preceding reset state
* [ ] A0583 Decode to exact requested time
* [ ] A0584 Validate index offsets
* [ ] A0585 Compare seek with linear playback
* [ ] A0586 Restore predictor snapshots
* [ ] A0587 Price snapshot overhead
* [ ] A0588 Verify seeking in final partial groups
* [ ] A0589 Preserve audio offsets during seek
* [ ] A0590 Handle missing index gracefully

## 60. Recovery

* [ ] A0591 Freeze learning on rejected packets
* [ ] A0592 Recover range context after loss
* [ ] A0593 Track last trusted presentation
* [ ] A0594 Request fresh reset on corruption
* [ ] A0595 Distinguish loss from format errors
* [ ] A0596 Report discontinuity duration
* [ ] A0597 Prevent stale PCM after recovery
* [ ] A0598 Test repeated reference corruption
* [ ] A0599 Bound retries for failed input
* [ ] A0600 Compare recovered and clean suffixes

## 61. Reproducible builds

* [ ] A0601 Record LLVM tool versions
* [ ] A0602 Check consistent LLVM installation
* [ ] A0603 Probe MLIR pass availability
* [ ] A0604 Separate target output directories
* [ ] A0605 Detect linker configuration changes
* [ ] A0606 Invalidate stale optimizer flags
* [ ] A0607 Preserve dependency files under parallel builds
* [ ] A0608 Verify paths containing spaces
* [ ] A0609 Provide a native toolchain diagnostic
* [x] A0610 Preserve working Git metadata during cleanup

## 62. Native test efficiency

* [x] A0611 Stream network verification without RGB scratch copies
* [ ] A0612 Pipe throughput verification to byte counters
* [ ] A0613 Bound sampling test storage
* [ ] A0614 Estimate required free space before runs
* [ ] A0615 Deduplicate immutable corpus references
* [ ] A0616 Retain only failed temporary metrics
* [ ] A0617 Add a verified trial artifact inventory
* [ ] A0618 Isolate concurrent network tests
* [ ] A0619 Record process exit statuses independently
* [ ] A0620 Detect orphaned test outputs

## 63. CPU execution

* [ ] A0621 Vectorize complete RGB mean accumulation
* [ ] A0622 Vectorize spline basis evaluation
* [ ] A0623 Fuse activation and derivative computation
* [ ] A0624 Reduce latent transpose traffic
* [ ] A0625 Hoist invariant support calculations
* [ ] A0626 Optimize joint prediction reductions
* [ ] A0627 Reuse PCM gradient scratch
* [ ] A0628 Fuse softsign and scale operations
* [ ] A0629 Avoid inactive edge loads
* [ ] A0630 Eliminate redundant feature broadcasts

## 64. SIMD correctness

* [ ] A0631 Test masked RGB tails
* [ ] A0632 Test uneven PCM tails
* [ ] A0633 Validate variable vector length lowering
* [ ] A0634 Check unaligned header reads
* [ ] A0635 Verify lane order in phase outputs
* [ ] A0636 Compare scalar and vector basis sums
* [ ] A0637 Test negative zero behavior
* [ ] A0638 Bound numerical drift across lane widths
* [ ] A0639 Validate horizontal reductions
* [ ] A0640 Check reciprocal approximations

## 65. Memory layout

* [ ] A0641 Document model region ownership
* [ ] A0642 Align hot coefficient arrays
* [ ] A0643 Separate writable and frozen parameters
* [ ] A0644 Interleave frequently paired knot values
* [ ] A0645 Reduce false sharing in feedback state
* [ ] A0646 Reuse mutually exclusive latent arenas
* [ ] A0647 Bound peak decoder memory
* [ ] A0648 Reduce scratch fragmentation
* [ ] A0649 Eliminate per packet heap churn
* [ ] A0650 Track live allocations after shutdown

## 66. Thread pool

* [ ] A0651 Bound idle spinning
* [x] A0652 Avoid lost wakeups
* [x] A0653 Detect incomplete thread startup
* [ ] A0654 Handle one worker deterministically
* [ ] A0655 Align worker state to cache lines
* [ ] A0656 Prevent job counter overflow
* [ ] A0657 Preserve reduction order across schedules
* [ ] A0658 Isolate slow worker telemetry
* [ ] A0659 Drain queued work before release
* [ ] A0660 Measure dispatch overhead per layer

## 67. Compute accounting

* [ ] A0661 Use process CPU and monotonic wall clocks
* [ ] A0662 Report per stage latency distributions
* [ ] A0663 Separate input wait from compute
* [ ] A0664 Report warm and cold throughput
* [ ] A0665 Measure fitting overhead per update
* [ ] A0666 Attribute entropy coding cost
* [ ] A0667 Track CPU during decoder stalls
* [ ] A0668 Detect clock resolution artifacts
* [ ] A0669 Report core count assumptions
* [x] A0670 Gate the 4K throughput and load envelope jointly

## 68. GPU analysis

* [ ] A0671 Lower visual spline basis to parallel MLIR
* [ ] A0672 Lower waveform edge evaluation
* [ ] A0673 Lower joint coupling reductions
* [ ] A0674 Lower full frame channel mean
* [ ] A0675 Fuse visual activation projections
* [ ] A0676 Parallelize coordinate centering
* [ ] A0677 Stage recurrent state safely
* [ ] A0678 Track device precision of activation tails
* [ ] A0679 Compare device and CPU latent distributions
* [ ] A0680 Measure analysis transfer overhead

## 69. GPU synthesis

* [ ] A0681 Lower RGB residual splines
* [ ] A0682 Lower audio synthesis splines
* [ ] A0683 Generate native output planes directly
* [ ] A0684 Fuse decoder nonlinear outputs
* [ ] A0685 Parallelize continuous coordinate queries
* [ ] A0686 Preserve waveform channel order on device
* [ ] A0687 Verify edge interpolation at support boundaries
* [ ] A0688 Test device reset synchronization
* [ ] A0689 Measure device synthesis dispatch cost
* [ ] A0690 Compare native GPU VMAF against CPU

## 70. GPU learning

* [ ] A0691 Reduce knot gradients deterministically
* [ ] A0692 Parallelize moment updates
* [ ] A0693 Fuse clip and weight decay
* [ ] A0694 Detect device gradient overflow
* [ ] A0695 Preserve retry isolation on device
* [ ] A0696 Track device optimizer memory
* [ ] A0697 Bound synchronization during model refresh
* [ ] A0698 Validate gradients across GPU backends
* [ ] A0699 Measure training kernel occupancy
* [ ] A0700 Recover cleanly from device allocation failure

## 71. Numerical invariants

* [ ] A0701 Bound softsign approximation error
* [ ] A0702 Test SiLU derivative extremes
* [ ] A0703 Check tanh monotonicity
* [ ] A0704 Protect sigmoid from nonfinite logits
* [ ] A0705 Verify signed rounding ties
* [ ] A0706 Normalize subnormal policy
* [ ] A0707 Check reversible coupling precision
* [ ] A0708 Validate nearest integer predictor parity
* [ ] A0709 Audit floating contraction flags
* [ ] A0710 Test exact clipping endpoints

## 72. MLIR portability

* [ ] A0711 Remove redundant conversion casts
* [ ] A0712 Verify bare pointer ABI signatures
* [ ] A0713 Check dynamic dimension widening
* [ ] A0714 Detect unlowered dialects
* [ ] A0715 Compare canonicalization pipelines
* [ ] A0716 Test stable reduction lowering
* [ ] A0717 Verify vector shuffle legality
* [ ] A0718 Check device address spaces
* [ ] A0719 Separate training and inference exports
* [ ] A0720 Publish lowering diagnostics for failing modules

## 73. Cross platform parity

* [ ] A0721 Run native ARM output fixtures
* [ ] A0722 Run native x86 output fixtures
* [ ] A0723 Run RISC V decode fixtures
* [ ] A0724 Test both host platform shims
* [ ] A0725 Validate integer widths across ABIs
* [ ] A0726 Compare byte order assumptions
* [ ] A0727 Check alignment on strict targets
* [ ] A0728 Assert identical model marker interpretation
* [ ] A0729 Compare cross host entropy digests
* [ ] A0730 Document acceptable numerical divergence

## 74. Model lifecycle

* [x] A0731 Version checkpoint metadata
* [ ] A0732 Describe training corpus digest
* [ ] A0733 Save optimizer moments for resumption
* [ ] A0734 Capture training frame position
* [ ] A0735 Restore joint predictor state on resume
* [ ] A0736 Check warm start equivalence
* [ ] A0737 Validate checkpoint tensor shapes
* [ ] A0738 Reject incompatible learning configurations
* [ ] A0739 Support checkpoint migration with explicit verification
* [ ] A0740 Track parent checkpoint lineage

## 75. Experiment tracking

* [x] A0741 Capture exact encoder command
* [x] A0742 Record compiler flag digest
* [x] A0743 Record corpus file hashes
* [x] A0744 Identify dirty source revisions
* [x] A0745 Label mixed executable runs
* [x] A0746 Track metric model versions
* [ ] A0747 Store per run resource peaks
* [x] A0748 Export a portable comparison table
* [x] A0749 Detect accidental baseline changes
* [x] A0750 Create an auditable experiment selection record

## 76. Regression suites

* [x] A0751 Test KAN marker disabled behavior
* [x] A0752 Exercise cold and warm optimizer transitions
* [x] A0753 Check model rewrite bounds
* [x] A0754 Test nonfinite model rejection
* [ ] A0755 Verify short input errors for each modality
* [x] A0756 Test duration mismatch reporting
* [ ] A0757 Compare full and partial probe rollback
* [x] A0758 Exercise metadata only stream rejection
* [x] A0759 Validate decoder cleanup after errors
* [x] A0760 Check no reference input mutation

## 77. Codec observability

* [ ] A0761 Expose per scale knot usage
* [x] A0762 Track coefficient norm history
* [ ] A0763 Log average entropy confidence
* [x] A0764 Report per frame retry count
* [ ] A0765 Report predictor hit ratio
* [ ] A0766 Record cross modal influence norms
* [ ] A0767 Track learning rate changes
* [x] A0768 Report number of active coefficients
* [x] A0769 Expose actual group budgets
* [x] A0770 Trace model finalization changes

## 78. Metric diagnostics

* [x] A0771 Validate VMAF model identity
* [x] A0772 Detect missing frame rows
* [x] A0773 Reject duplicate frame scores
* [x] A0774 Check finite pooled values
* [x] A0775 Cross check per frame and pooled means
* [x] A0776 Report per frame RGB PSNR
* [x] A0777 Keep model specific confidence summaries
* [x] A0778 Validate full resolution metric inputs
* [x] A0779 Expose quality loss at scene changes
* [x] A0780 Report timing alignment failures

## 79. Data validation

* [x] A0781 Verify original source dimensions
* [x] A0782 Check native PCM channel layout
* [x] A0783 Check native sample frequency
* [x] A0784 Validate source frame timestamps
* [x] A0785 Detect accidental range conversion
* [x] A0786 Verify planar color order with known samples
* [x] A0787 Check audio sample extrema
* [x] A0788 Detect trailing unmatched channels
* [x] A0789 Record source duration rationally
* [x] A0790 Reject silently truncated reference caches

## 80. Delivery robustness

* [ ] A0791 Use LFS for new stream extensions
* [x] A0792 Validate pointer materialization
* [x] A0793 Verify staged binaries against digests
* [x] A0794 Prevent preflight from replacing working artifacts
* [ ] A0795 Stage release manifests atomically
* [ ] A0796 Associate benchmark evidence with a revision
* [x] A0797 Verify remote branch identity
* [ ] A0798 Document model compatibility by release
* [x] A0799 Test clean checkout reproduction
* [x] A0800 Gate release on mandatory matrix coverage

## 81. Continuous spatial synthesis

* [ ] A0801 Learn a coordinate basis for native positions
* [ ] A0802 Fit bounded subpixel corrections
* [ ] A0803 Preserve endpoint coordinates
* [ ] A0804 Correct aspect ratio in coordinate maps
* [ ] A0805 Condition output on sampling footprint
* [ ] A0806 Verify identity sampling parity
* [ ] A0807 Integrate spatial queries with joint conditioning
* [ ] A0808 Expose requested dimensions in decoder telemetry
* [ ] A0809 Bound client sampling allocations
* [ ] A0810 Measure sample quality against matching captures

## 82. Continuous temporal synthesis

* [ ] A0811 Learn temporal latent velocity
* [ ] A0812 Train a timestamp conditioned output head
* [ ] A0813 Represent fractional query time exactly
* [ ] A0814 Prevent state updates on display only queries
* [ ] A0815 Verify audio invariance across sample rates of display
* [ ] A0816 Handle queries crossing resets
* [ ] A0817 Protect temporal endpoints
* [ ] A0818 Validate sparse presentation schedules
* [ ] A0819 Measure time query cost
* [ ] A0820 Compare temporal samples to synchronized captures

## 83. Adaptive streaming quality

* [ ] A0821 Forecast bandwidth from confirmed delivery
* [ ] A0822 Blend client bandwidth reports robustly
* [ ] A0823 Avoid unstable rate transitions
* [ ] A0824 Track quality loss from abrupt switches
* [ ] A0825 Keep latent prediction synchronized at switches
* [ ] A0826 Adjust reference plans after rate changes
* [ ] A0827 Preserve playback latency during adaptation
* [ ] A0828 Measure utility during rapid bandwidth swings
* [ ] A0829 Verify one shared packet sequence for mixed clients
* [ ] A0830 Test recovery to original quality

## 84. Live training

* [ ] A0831 Implement causal fitting without file rewrites
* [ ] A0832 Constrain update payload overhead
* [ ] A0833 Synchronize learned updates across late joins
* [ ] A0834 Quantize live weight deltas
* [ ] A0835 Predict live updates from decoded evidence
* [ ] A0836 Suppress low benefit update transmissions
* [ ] A0837 Version adaptation epochs
* [ ] A0838 Verify live and file mode differences
* [ ] A0839 Measure live cold start quality
* [ ] A0840 Limit long term model drift

## 85. Localization of quality loss

* [ ] A0841 Attribute error to coarse reconstruction
* [ ] A0842 Attribute error to middle residuals
* [ ] A0843 Attribute error to fine responses
* [ ] A0844 Separate prediction loss from quantization loss
* [ ] A0845 Measure inverse coupling residual error
* [ ] A0846 Report error due to rounding
* [ ] A0847 Measure degradation from weight precision
* [ ] A0848 Track entropy bottleneck sensitivity
* [ ] A0849 Attribute distortion to reference placement
* [ ] A0850 Report sample error from model extrapolation

## 86. Training data efficiency

* [ ] A0851 Select diverse whole frame supervision examples
* [ ] A0852 Balance motion regimes across epochs
* [ ] A0853 Expose undertrained latent ranges
* [ ] A0854 Balance mono and stereo training exposure
* [ ] A0855 Weight difficult references by held out error
* [ ] A0856 Train across a continuous distribution of joint rates
* [ ] A0857 Transfer knowledge from dense to sparse models
* [ ] A0858 Freeze stable spline groups selectively
* [ ] A0859 Stop training on validation deterioration
* [ ] A0860 Verify deterministic training replay

## 87. Model size efficiency

* [ ] A0861 Learn shared rank across output functions
* [ ] A0862 Factor common hidden projections
* [ ] A0863 Reuse basis evaluations for identical supports
* [ ] A0864 Distill redundant recurrent states
* [ ] A0865 Tie symmetric audio parameters selectively
* [ ] A0866 Measure marginal gain per coefficient
* [ ] A0867 Compress adaptive statistics independently of stream state
* [ ] A0868 Remove inactive deployment paths
* [ ] A0869 Track instruction cache footprint
* [ ] A0870 Measure memory savings against VMAF

## 88. External comparisons

* [ ] A0871 Match input color treatment across references
* [ ] A0872 Match audio duration in comparison runs
* [ ] A0873 Include container cost consistently
* [ ] A0874 Align reference frame times
* [x] A0875 Match actual rate tolerances
* [ ] A0876 Document baseline encoder versions
* [x] A0877 Compare VMAF NEG at matched rates
* [x] A0878 Compare native PCM residual statistics
* [ ] A0879 Report encode and decode compute separately across baselines
* [ ] A0880 Separate offline and causal comparisons

## 89. Usability of native tools

* [x] A0881 Validate bitrate syntax
* [x] A0882 Report invalid thread counts
* [x] A0883 Reject unsupported PCM layout early
* [x] A0884 Describe expected native frame format
* [x] A0885 Print model version during inspection
* [x] A0886 Offer packet summary inspection
* [ ] A0887 Report supported decode modes
* [x] A0888 Explain missing corpus dependencies
* [x] A0889 Differentiate model and media errors
* [ ] A0890 Document meaningful process exit codes

## 90. Long run maintenance

* [ ] A0891 Track corpus metric trends across commits
* [ ] A0892 Alert on accumulated small quality regressions
* [x] A0893 Audit task evidence links
* [x] A0894 Check backlog uniqueness automatically
* [ ] A0895 Detect obsolete documentation examples
* [ ] A0896 Archive reproducible benchmark manifests
* [ ] A0897 Audit disk use of completed trials
* [ ] A0898 Prevent overlapping optimization jobs
* [ ] A0899 Resume interrupted matrices from verified rows
* [ ] A0900 Validate the final thousand item evidence index

## 91. Browser compatibility after pause

* [ ] A0901 Load AA12 headers in the browser decoder
* [ ] A0902 Match joint symbol inversion
* [ ] A0903 Port causal spline prediction
* [ ] A0904 Restore coupling updates during playback
* [ ] A0905 Validate raw RGB plane display
* [ ] A0906 Preserve signed PCM interleaving
* [ ] A0907 Verify native and browser reset equivalence
* [ ] A0908 Check file finalization parameter offsets
* [ ] A0909 Reject unsupported revisions visibly
* [ ] A0910 Compare native and browser packet digests

## 92. Freestanding execution after pause

* [ ] A0911 Eliminate accidental libc references
* [ ] A0912 Validate memory growth bounds
* [ ] A0913 Guard browser pointer arithmetic
* [ ] A0914 Use SIMD for spline inference
* [ ] A0915 Validate scalar fallback parity
* [ ] A0916 Avoid stale views after memory growth
* [ ] A0917 Bound browser scratch usage
* [ ] A0918 Expose decoder initialization failures
* [ ] A0919 Test repeated browser decoder reuse
* [ ] A0920 Measure initialization time

## 93. Browser graphics after pause

* [ ] A0921 Verify WebGPU priority
* [ ] A0922 Verify WebGL2 fallback
* [ ] A0923 Verify WebGL fallback
* [ ] A0924 Use native plane textures
* [ ] A0925 Check color precision across backends
* [ ] A0926 Preserve display transfer characteristics
* [ ] A0927 Handle device loss gracefully
* [ ] A0928 Avoid per frame texture allocation
* [ ] A0929 Throttle nonessential redraws
* [ ] A0930 Measure presentation frame pacing

## 94. Browser audio after pause

* [ ] A0931 Schedule exact native PCM buffers
* [ ] A0932 Align display to audio clock
* [ ] A0933 Avoid playback gaps at packet boundaries
* [ ] A0934 Handle audio context suspension
* [ ] A0935 Expose unsupported native sample rates
* [ ] A0936 Dispose old audio nodes on source change
* [ ] A0937 Prevent stale playback after seek
* [ ] A0938 Test mono track playback
* [ ] A0939 Test stereo channel order
* [ ] A0940 Test silent source timeline

## 95. Gallery accuracy after pause

* [ ] A0941 Update stream magic validation
* [ ] A0942 Read RGB metric labels
* [ ] A0943 Show actual joint bitrate
* [ ] A0944 Label checkpoint and revision
* [ ] A0945 Display measured VMAF NEG
* [ ] A0946 Expose native audio quality
* [ ] A0947 Report source frame count
* [ ] A0948 Distinguish silent and muted playback
* [ ] A0949 Link per clip measurement methodology
* [ ] A0950 Remove stale performance claims

## 96. Gallery interaction after pause

* [ ] A0951 Synchronize source and reconstruction controls
* [ ] A0952 Provide exact frame inspection
* [ ] A0953 Add accessible keyboard navigation
* [ ] A0954 Persist chosen bitrate across clips
* [ ] A0955 Prevent stale fetch completion on rapid switches
* [ ] A0956 Display loading failures with retry
* [ ] A0957 Disable unsupported sampling controls
* [ ] A0958 Make telemetry updates bounded
* [ ] A0959 Test narrow viewports
* [ ] A0960 Check screen reader labels

## 97. Distribution after pause

* [ ] A0961 Regenerate all 24 gallery streams
* [ ] A0962 Version browser and stream assets together
* [ ] A0963 Validate deployed stream byte counts
* [ ] A0964 Check deployed decoder digest
* [ ] A0965 Avoid mixed version browser caches
* [ ] A0966 Validate remote MIME types
* [ ] A0967 Verify range request compatibility
* [ ] A0968 Check every published quality row
* [ ] A0969 Test clean cache playback
* [ ] A0970 Test upgrade from an old cache

## 98. Endurance

* [ ] A0971 Exercise repeated full corpus cycles
* [ ] A0972 Measure memory plateau over successive sessions
* [ ] A0973 Track descriptor growth
* [ ] A0974 Detect optimizer drift over repeated content
* [ ] A0975 Test long sequence counter rollover
* [ ] A0976 Simulate repeated model replacement
* [ ] A0977 Test feedback generation rollover
* [ ] A0978 Detect timestamp accumulation drift
* [ ] A0979 Measure sustained CPU load after warmup
* [ ] A0980 Verify orderly termination under sustained traffic

## 99. Independent acceptance

* [ ] A0981 Run a frozen blind corpus comparison
* [ ] A0982 Inspect temporal artifacts at native resolution
* [ ] A0983 Evaluate difficult speech intelligibility
* [ ] A0984 Review quiet background audio
* [ ] A0985 Inspect rapid scene transitions
* [ ] A0986 Review high motion detail
* [ ] A0987 Compare skin tone fidelity
* [ ] A0988 Inspect high contrast edge ringing
* [ ] A0989 Document unresolved subjective failures
* [ ] A0990 Recheck acceptance after final tuning

## 100. Final integration

* [ ] A0991 Prove shared byte accounting end to end
* [ ] A0992 Verify bidirectional influence on all supported tracks
* [ ] A0993 Quantify remaining conventional network paths
* [ ] A0994 Demonstrate learned KAN replacements for remaining activations
* [ ] A0995 Validate native fidelity at every supported rate
* [ ] A0996 Verify adaptive client population behavior
* [ ] A0997 Measure sustained 4K throughput at target load
* [ ] A0998 Reproduce final results on a second host
* [ ] A0999 Publish the complete limitations register
* [ ] A1000 Rebuild and verify the accepted release independently
