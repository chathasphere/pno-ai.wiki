# Goal
Convert a set of MIDI piano tracks into numeric, sequential training data that can be read by a Recurrent Neural Network (RNN).
<br>
The RNN builds a probability distribution over sequences. By sampling over the distribution, we aim to generate expressive piano performances with some musical structure. Analogous to the Turing Test--can you make a computer make music that sounds plausibly human?

### The Piano-e-Competition MIDI Dataset
* Recorded on the Yamaha Disklavier (Grand Piano + MIDI recorder)
* ~1400 expert-level piano performances, all in the Classical style
  - A "homogeneous" dataset
* Piano tracks are about as good as MIDIs sound: they capture *most* information in a performance 
  - Pianos have a relatively simple performance interface as compared to, say, stringed instruments or the human voice (yikes!)

### About MIDIs
* It stands for "Musical Instrument Digital Interface." Like a communication protocol for instruments. 
* A relatively simple *set of instructions* as opposed to a bunch of audio waves (e.g. an MP3)
* Contains one or more **instruments**
* A sequence of **notes**: they have a **start** time, **end** time, **pitch** (0-127) and **velocity** (0-127)
  - Velocity here means *dynamics*, that is, loudness or softness.
* A set of **control changes** for special effects, such as vibrato, pitch-bends, or sustain pedal


### Preprocessing Pipeline
* Read MIDIs from an input directory and parse them as Python objects using the `pretty_midi` library
* Extract Piano tracks and apply sustain pedal effects to directly extend note lengths
  -- We should have a set of `Note` object sequences.
* Partition into a training and validation set (90:10 ratio)
* Augment training data:
  - Stretch tempo to varying degrees: speed up by +/- 5%, 2.5%
  - Transpose all notes by all intervals between a major third up and down
* Split sequences into 30 second samples
* *Quantize* dynamics and note timings
  - Note timings (start and end) are continuous variable, but we round them to multiples of 0.008 seconds
  - Compresses information at (virtually) no cost to fidelity
  - Similarly, fix dynamics to 32 bins (no audible difference)
* *Encode* samples to lists of 413 (!) distinct events

### Sequence Encoding
- 128 NOTE_ON events (one per pitch)
- 128 NOTE_OFF events
- 125 TIME_SHIFT events (advance time forward by some multiple of 8ms)
- 32 VELOCITY events (sets dynamics to one of 32 bins until another VELOCITY event)
- Discard sequences shorter than 32 events and trim sequences longer than 512 events.
