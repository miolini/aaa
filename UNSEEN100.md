# Additional 100 kbps tests

The benchmark uses six silent sequences outside the original four clips. Every run decodes all 300 frames. Shapes and Gradients are deterministic FFmpeg sources at 1920 × 1080 and 30 fps for ten seconds. Akiyo, Coastguard, Foreman and Mobile are the original CIF files from [Xiph test media](https://media.xiph.org/video/derf/), each 352 × 288 at 30000/1001 fps for 10.01 seconds. Input preparation preserves the native raster, frame order and timing. No audio is synthesized. The reported VMAF models operate on the native raster. Compare modes within each row because the same model at CIF and HD does not establish equivalent perceived quality across display sizes.

All three measurements use the same J100 joint spline model with a fixed identity camera trajectory. Training uses every frame and the default J100 controls. We do not search trajectories or choose new settings per clip. The first file uses the fixed J100 representation at 124326 bytes. The other two entropy code that state together with learned corrections. Spatial uses the prior Park settings with 129 by 73 knots and regularization 112. Tone uses the prior 4K chart settings with 33 activation knots, nine time knots and regularization 16. Both use three channels, unit step and zero contrast gain. This compares complete files under a 100 kbps average cap, with no padding. It does not isolate entropy coding gains or measure instantaneous rate.

## Reproduction

Use the weight file with SHA256 db6a021a1043be67cc130d3cea13ce7a4081047e338eb9fe2a4daad64fe0a749. Set MODEL to its absolute path. Use a fresh destination for each run. The file checks in the third command group also work on an extracted AAA100Extra folder without a source download.

```sh
mkdir -p build/extra-media
for c in akiyo coastguard foreman mobile; do
  curl -fL "https://media.xiph.org/video/derf/y4m/${c}_cif.y4m" -o "build/extra-media/${c}_cif.y4m"
done

gmake unseen100-media MEDIA=build/extra-media
gmake unseen100 MEDIA=build/extra-media GALLERY_WEIGHTS="$MODEL" UNSEEN_DIR=build/extra-run

gmake test-unseen100 UNSEEN_DIR=build/extra-run
```

The tables base.tsv, fit.tsv and tone.tsv give the sequence, target kbps, measured kbps, frames, mean VMAF, mean VMAF NEG, RGB PSNR in dB, RGB SSIM, audio PSNR and total bytes. The two VMAF models are version 0.6.1 and its NEG variant. Frame traces are in each clip directory and the fit.scores and tone.scores subdirectories. The source hashes are separate from the archive manifest.

## Results

| Source | Base kbps | Base VMAF | Base RGB dB | Spatial kbps | Spatial VMAF | Spatial RGB dB | Tone kbps | Tone VMAF | Tone RGB dB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shapes | 99.46 | 12.27 | 19.10 | 31.20 | 12.11 | 19.14 | 29.42 | 10.17 | 19.44 |
| Gradients | 99.46 | 58.83 | 23.28 | 17.85 | 58.83 | 23.30 | 17.19 | 60.25 | 24.42 |
| Akiyo | 99.36 | 66.40 | 21.84 | 52.74 | 64.54 | 22.55 | 46.73 | 49.68 | 25.51 |
| Coastguard | 99.36 | 3.79 | 17.45 | 33.65 | 3.35 | 17.56 | 30.84 | 1.14 | 18.48 |
| Foreman | 99.36 | 2.81 | 15.70 | 46.49 | 2.78 | 15.74 | 42.42 | 1.32 | 16.84 |
| Mobile | 99.36 | 1.12 | 12.29 | 39.41 | 1.08 | 12.32 | 33.82 | 0.18 | 12.93 |

Tone raised RGB PSNR on all six clips and reduced VMAF on five relative to both alternatives. Even on Gradients, SSIM fell from 0.8723 with spatial correction to 0.7268 with tone. Akiyo shows a large disagreement between standard and NEG scores. Tone lifted NEG from 33.01 to 37.55 while standard VMAF fell from 64.54 to 49.68. These tests give no reason to enable tone universally. The weak scores on moving footage warrant an experiment with learned temporal coordinates and more residual capacity. This run cannot separate motion, content complexity and resolution effects.
