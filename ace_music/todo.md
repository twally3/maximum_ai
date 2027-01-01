# ACE Music V1 Flash — Remaining work

## Scope

This list applies to the [Rust library and command-line interface](README.md) for local music generation on Apple silicon.
The reference is ACE Music V1 Flash, revision `bfce8631e4bb70566bf9a6b9f28dfa998af9cfde`.
The web application, desktop application, and network service are outside the scope of this work.

Task 12 is complete.
The remaining tasks use existing models, software changes, or adapter files that the user supplies.

1. Follow the [workspace instructions](../CONTRIBUTING.md).
2. Do the work in each applicable task.
3. Mark the task as complete only after the specified checks pass.

## Generation

### 1. Run composition and audio generation at the same time

**Purpose**

Decrease the time before the user hears the first audio.
Decrease the total time to generate a group of songs.

**Current operation**

For one song, the [library](src/model.rs) alternates between music tokens and audio.
For a [batch](src/cli/batch.rs), composition finishes before audio generation starts.

**Work**

1. [ ] When a window is complete, send its music tokens to the diffusion transformer (DiT).
2. [ ] Let the language model (LM) continue while the audio model processes the window.
3. [ ] Set a limit on the number of windows that can wait for the audio model.
4. [ ] Keep the audio blocks for each song in the correct sequence.
5. [ ] Keep the `--staged` option for computers with limited memory.

**Check**

Measure the time to the first audio block and the time to the last block.
Check the audio at each joint for missing samples and duplicate samples.

### 2. Continue generation after an interruption

**Purpose**

Keep completed work when the program stops before the end of a song.

**Current operation**

The [checkpoint file](README.md#saving-progress) contains the completed plan, the optional score, and the initial sequence of music tokens.
The `--resume` option starts a new sampling sequence and generates the audio again.

**Work**

1. [ ] Save the current stage and the tokens of an incomplete plan or ABC score.
2. [ ] Save the sampling settings and the state of the random number generator.
3. [ ] Save the identities of the models, adapters, and reference clips.
4. [ ] Save the audio model data for the overlap and the position of the last audio sample in the output.
5. [ ] Check the saved data for compatibility before you continue generation.
6. [ ] Use the checkpoint data or the saved tokens to restore the model state.

**Check**

Interrupt a test during each stage.
Restart the program after each interruption.
Compare the tokens and the audio at the joint with an uninterrupted test under the same conditions.

### 3. Control each song during generation

**Purpose**

Let the user pause, continue, or stop one song while other songs continue.

**Current operation**

A library callback can cancel generation.
The user can continue from a checkpoint in a new request.

**Work**

1. [ ] Give each request a separate control for pause, continuation, and cancellation.
2. [ ] Make these controls available through the library and the command-line interface.
3. [ ] Keep the models in memory during a pause.
4. [ ] Remove a canceled request from the queue without a change to the other requests.

**Check**

Start four songs.
Pause one song.
Cancel a different song.
Check that the other two songs continue.
Continue the paused song from the last completed step.

### 4. Report the plan and the score during generation

**Purpose**

Let the user examine the musical settings and the first bars before composition finishes.

**Current operation**

The [progress log](src/cli/record.rs) includes the completed plan, the optional score, and the music token count.
The library also supplies music tokens and audio blocks through callbacks.

**Work**

1. [ ] Send an event when the LM completes a field in the plan.
2. [ ] Send an event when the LM completes a group of ABC bars.
3. [ ] Identify the song and the stage in each event.
4. [ ] Report corrections if the LM replaces an earlier result.
5. [ ] Record the start time and the end time of each stage.

**Check**

Compare the last value of each field with the saved plan.
Compare the sequence of bars after corrections with the saved score.

### 5. Decrease memory use

**Purpose**

Let a Mac with less memory complete a song without a memory allocation failure.

**Current operation**

The LM supports 4-bit, 8-bit, and BF16 weights.
The `--staged` option releases the LM before audio generation.
The [DiT](src/dit.rs) keeps both text encoders in memory with BF16 weights.

**Work**

1. [ ] Add 4-bit and 8-bit operation for the text encoders.
2. [ ] Load each encoder only when the DiT needs it.
3. [ ] Release the encoder after it supplies the necessary data.
4. [ ] Select default settings from the available memory.
5. [ ] If allocation fails, try a configuration that uses less memory.
6. [ ] Report each change to the user.

**Check**

Measure maximum memory use for each configuration.
Compare the output of each encoder with the reference at the same precision.
Do the tests in task 16.

## Adapters and song inputs

### 6. Read the settings of trained adapters

**Purpose**

Apply each low-rank adaptation (LoRA) adapter at the strength that its training configuration specifies.

**Current operation**

The [adapter loader](src/adapter.rs) accepts separate LM and DiT files.
The user supplies the file, its SHA-256 digest, and the effective scale.
The loader does not read the configuration file.

**Work**

1. [ ] Read `adapter_config.json` and the metadata in the adapter file.
2. [ ] Check the target model and the dimensions of each matrix.
3. [ ] Apply the value of alpha for each layer when the file contains this value.
4. [ ] For standard LoRA, divide alpha by the rank.
5. [ ] For rank-stabilized LoRA, divide alpha by the square root of the rank.
6. [ ] Apply the user strength once to the calculated scale.
7. [ ] Keep the existing option for an explicit effective scale.

**Check**

Compare the calculated scale and the output of each test layer with the reference.
Check that the loader rejects an adapter for the wrong model.
Do the tests in task 13.

### 7. Use the source song data for a cover

**Purpose**

Keep the original words and duration when the user requests a cover without new values.
Prevent a second transcription of the same recording.

**Current operation**

The [cover command](src/main.rs) can read a saved ABC score.
If there is no score, [SheetSage2](../sheetsage2/README.md) can make a score from the recording.

**Work**

1. [ ] Read the lyrics and duration from the source session when these data are available.
2. [ ] Give explicit user values priority over source values.
3. [ ] Keep the instrumental option effective when the source has lyrics.
4. [ ] Save the transcription with the identities of the recording and the transcription model.
5. [ ] Use the saved transcription again only if both identities agree.

**Check**

Make a cover from a recording.
Make a second cover with different lyrics and a different duration.
Check that SheetSage2 runs only once.
Check that the source session stays unchanged.

### 8. Exchange generation settings with the reference application

**Purpose**

Let the user move a generation request between the reference application and the Rust program.

**Current operation**

The [JSON reader](src/prompts.rs) accepts an array of prompts or requests.
The [session files](src/session.rs) keep the results of generation.

**Work**

1. [ ] Add import and export functions for version 1 of the `acemusic-generation-inputs` JSON format.
2. [ ] Keep the seed, prompt, lyrics, plan fields, and sampling settings in `options`.
3. [ ] Record the model settings and adapter identities in `runtime`.
4. [ ] Check each adapter digest and strength before import.
5. [ ] Keep the local model settings during import.
6. [ ] Reject incompatible files before a change to the current request.

**Check**

Export a request from each program.
Import each file into the other program.
Compare the input fields and the seed.
Check that import does not start generation.

### 9. Save prompts with names

**Purpose**

Let the user select a previous description and its lyrics for a new song.

**Current operation**

The program supplies 200 examples.
The user can select an example by its number.

**Work**

1. [ ] Add commands to save, list, select, and delete local prompts.
2. [ ] Give each prompt a permanent identifier.
3. [ ] Keep the name, description, lyrics, language, and style with each prompt.
4. [ ] Return the existing identifier for the same description and lyrics.
5. [ ] Keep user prompts separate from the supplied examples.

**Check**

Save a prompt twice.
Restart the program.
Check that only one copy exists.
Delete the prompt.
Check that all 200 examples remain available.

## Output files

### 10. Add three audio formats

**Purpose**

Let the user export MP3, Ogg Vorbis, and Opus files directly from the program.

**Current operation**

The [audio writer](src/output.rs) supports WAV, FLAC, and AAC in an M4A file.

**Work**

1. [ ] Check which encoders the macOS software development kit supplies.
2. [ ] Implement the missing encoders in the workspace.
3. [ ] Add each format to the library and the command-line options.
4. [ ] Use the existing gain and peak controls for each format.
5. [ ] Keep the option to export audio without these controls.

**Check**

Open each file with an independent decoder.
Check the channel sequence, sample rate, duration, and audio level.
Include the delay and padding of the encoder in the duration check.

### 11. Keep complex ABC notation during score export

**Purpose**

Keep the notes and their timing when the user converts an ABC score to MIDI or MusicXML.

**Current operation**

The [score writer](src/score/export.rs) supports several voices with one note at a time in each voice.
It supports ties, rests, accidentals, and chord names.

**Work**

1. [ ] Add support for simultaneous notes in one voice.
2. [ ] Calculate the duration of each note in a tuplet.
3. [ ] Process repeats and changes of meter.
4. [ ] Convert musical decorations that the output format supports.
5. [ ] Report notation that the program cannot convert.

**Check**

Use a separate test score for each type of notation.
Compare the pitch, start time, and duration of each note with the expected values.
Check the bar boundaries in MusicXML.

## Separate model

### 12. Separate the voice from a recording (complete)

**Purpose**

Let the user select a mixed recording as a voice reference.

**Current operation**

[HTDemucs](../htdemucs/README.md) separates the voice from the other sounds.
Use [`--voice-mix`](README.md#stem-separation) for a mixed recording.
Use `--voice-audio` or `--voice-auto` for an isolated voice.
The [reference code](src/reference.rs) can select a passage from that track.
[Parakeet](../parakeet/README.md) can supply the words if the user does not supply them.

**Work**

1. [x] Implement a separation model in a separate workspace crate.
2. [x] Use HTDemucs as the first candidate.
3. [x] Record the model revision, file digests, and license.
4. [x] Connect the vocal output to the existing procedure for voice references.
5. [x] Use the saved vocal track again if the source and the separation model stay the same.
6. [x] Bypass separation when the user supplies an isolated vocal track.

**Check**

Use a test recording with separate vocal and instrument tracks.
Compare the separated voice with the original vocal track.
Check the timing of the words in the selected passage.
Check that ordinary song generation works without the separation model.

See the [test results](../BASELINE.md#htdemucs).

## Verification

### 13. Test trained LoRA adapters

**Purpose**

Verify that trained adapters change the correct model at the specified strength.
The existing calculation test uses synthetic weights.

**Work**

1. [ ] Select a compatible trained adapter for each model.
2. [ ] Record the file digests and the scale for each test.
3. [ ] Test the LM adapter and the DiT adapter separately.
4. [ ] Repeat the test with both adapters.
5. [ ] Repeat the test without adapters.

**Check**

Use identical model inputs for the Rust and reference tests.
Compare the LM output scores and the DiT output data.
Check that removal of the adapters restores the original results.

### 14. Test voice references in different languages

**Purpose**

Find errors in voice selection, word recognition, and pronunciation.

**Work**

1. [ ] Prepare authorized vocal recordings from different singers in several languages.
2. [ ] Test each clip with words that the user supplies.
3. [ ] Repeat the test with words from Parakeet.
4. [ ] Compare automatic language selection with an explicit language code.

**Check**

Compare the selected passage and its words with the source.
Listen for changes in the voice and for missing or repeated words.
Record the results for each language.

### 15. Test long songs and audio quality

**Purpose**

Verify the ten-minute limit and the continuity of the audio.
The [performance tests](bench/END_TO_END.md) cover requests of up to 120 seconds.

**Work**

1. [ ] Generate a 600-second song with `--no-end` and fixed windows.
2. [ ] Repeat the test with adaptive windows.
3. [ ] Give both decoders the same audio model data for a separate comparison.
4. [ ] Compare complete songs from Rust and the reference with the same generation settings.

**Check**

For 600 seconds, check for 15,000 music tokens and 28,800,000 samples per channel at 48 kHz.
Listen to the start, the window joints, and the end.
Record gaps, clicks, repeated passages, and changes in voice or level.

### 16. Test speed and memory use on other Mac models

**Purpose**

Find the limits of each configuration on computers with less memory.
The existing measurements apply to an M3 Max with 48 GiB of memory.

**Work**

1. [ ] Repeat the [benchmark cases](bench/end-to-end.tsv) on Mac computers with different memory capacities.
2. [ ] Use the same model precision and speculative decoding settings for Rust and MLX.
3. [ ] Run the two programs separately on each computer.
4. [ ] Record maximum memory use, swap activity, and time to the first audio block.
5. [ ] Record the actual audio duration and total generation time for each request.
6. [ ] Record each failure and the settings that let the request finish.

**Check**

Compare the median generation time for each case.
If song lengths differ, compare seconds of audio per second of elapsed time.
Investigate each case in which Rust is slower than MLX.
Add the results to the [performance record](../BASELINE.md#ace-music-v1-flash).
