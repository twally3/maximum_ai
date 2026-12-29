# MiniMax H3 investigation plan

## Current limits

H3 generates video at 24 frames per second (fps).
The command line has no option for a different frame rate.
The base model, LightX2V Turbo 4, LightX2V Turbo 8 and PDD have the same frame limit.

- The maximum image area is 1,032,192 pixels (1344 × 768).
- The width and the height must each be a multiple of 32 pixels.
- The [parser](src/lib.rs) accepts 22 to 345 frames.
- The parser rounds the frame count up to the next permitted value of `17n + 5`.
  For example, a request for 120 frames gives 124 frames (5.17 s).
- The [automatic limit](src/budget.rs) depends on the hardware and the memory necessary for the request.
- Use `--dry-run` to check the total for video, audio, the prompt and all reference media.
- Use `--max-tokens N` to set the limit for one request. The maximum value is 131,072.
- An increase in the limit does not increase the available memory.
- The total includes a maximum of 16,384 conditioning tokens.

The table gives the calculated limits for a short prompt without reference media with `--max-tokens 65536`.
The last column gives the total token limit minus the tokens for the output video and audio.
A longer prompt or reference media can decrease the maximum frame count.

| Resolution (pixels) | Maximum frames | Duration at 24 fps (s) | Remaining tokens |
| --- | ---: | ---: | ---: |
| 1344 × 768 | 209 | 8.71 | 2,344 |
| 1280 × 704 | 243 | 10.13 | 1,366 |
| 1152 × 640 | 294 | 12.25 | 1,916 |
| 1024 × 576 | 345 | 14.38 | 5,634 |
| 960 × 544 | 345 | 14.38 | 12,366 |
| 768 × 448 | 345 | 14.38 | 30,114 |
| 512 × 288 | 345 | 14.38 | 49,698 |

At 1344 × 768, 345 frames need 103,966 tokens before the addition of the prompt.
At this resolution, a request for 210 frames gives 226 frames and exceeds the limit of 65,536 tokens.

## Test preparation

- [ ] Use `--local-files-only` for tests with model files.
- [ ] If less than 50 GiB of disk space is available, stop the test.
- [ ] Use the [existing measurements](../BASELINE.md#minimax-h3) to estimate the test time.
- [ ] Do the calculations and the component tests before a full video test.
- [ ] If a test can take hours, get approval before you start it.

## 1. Check the limits for each resolution

- [ ] Check the maximum frame count in each row with a short prompt.
- [ ] Check that the parser rejects a request for one more frame than the maximum in each row.
- [ ] Repeat the calculation with first and last frames, images, video and audio as reference media.
- [ ] Check that the [pipeline](src/pipeline.rs) rejects requests above either token limit before it gets the model shards.
- [ ] Compare the image quality, maximum memory use and generation time at 1024 × 576 and 512 × 288.

## 2. Investigate clips with more than 345 frames

The calculations below exclude the limit of 345 frames.
They include the limit of 65,536 tokens and the permitted frame intervals.
These values are estimates. Tests are necessary to show which durations the model can generate.

| Resolution (pixels) | Calculated frames | Duration at 24 fps (s) |
| --- | ---: | ---: |
| 1024 × 576 | 362 | 15.08 |
| 960 × 544 | 413 | 17.21 |
| 512 × 288 | 1,416 | 59.00 |

- [ ] Find the maximum duration that the model and each adapter support.
- [ ] Check the [transformer](src/dit.rs) and the [video decoder](src/video.rs) for other limits on the frame count.
- [ ] Estimate the memory necessary for 362 frames at 512 × 288.
- [ ] Test the frame limit and the token limit separately.
- [x] Estimate the [memory necessary for 103,966 output tokens and 42 prompt tokens](../BASELINE.md#h3-input-projection-memory).
- [x] Decrease the memory necessary for the [test with all 50 blocks](../BASELINE.md#h3-full-transformer-residency).
- [x] Run [one denoising step](../BASELINE.md#h3-completed-pass-with-sustained-swap-monitoring) if sufficient memory is available.
- [ ] Check the automatic limit on other Mac models and with other adapters.
- [ ] Record the maximum memory use and the generation time for each test.
- [ ] Check for changes in motion, image detail and audio synchronization near the end of each clip.

## 3. Investigate output at 30 fps and 60 fps

- [ ] Use the same 24 fps clip for each conversion test.
- [ ] Compare frame duplication with frame interpolation at each output rate.
- [ ] Check that each conversion keeps the original duration and audio synchronization.
- [ ] Record the conversion time and visible defects during fast motion.
- [ ] In a separate test, change the playback speed without adding frames.
- [ ] Measure the change in duration and the necessary adjustment to the audio.
- [ ] Find out if H3 can generate frames directly at 30 fps or 60 fps.
- [ ] Check the timing of [reference media](src/media.rs), [audio](src/audio.rs) and [MP4 output](src/apple.m) before a change to the frame rate.

## 4. Investigate a sequence of short clips

- [ ] Use the last frame of the first clip as the first frame of the next clip with `fl2va --first`.
- [ ] Join the two clips with only one copy of the common frame.
- [ ] Check each transition for changes in motion, object position, light and sound.
- [ ] Measure the difference between the audio and video end times after each transition.
- [ ] Compare the result with a single clip of the same duration and resolution.
- [ ] Record the maximum memory use, generation time and disk space for each method.
