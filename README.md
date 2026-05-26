# Music Generation with AI — Step-by-Step Guide

An LSTM neural network that learns patterns from classical piano MIDI and
generates new music. Built to run on Google Colab (free GPU).

## Why classical, not a specific artist

This trains on public-domain classical MIDI (Bach, Beethoven, etc.) rather
than a specific living/recent artist's catalogue. Two reasons: copyrighted
songs can't be freely used to train a style-cloning model, and clean MIDI of
specific pop/Carnatic artists barely exists legally. Classical public-domain
MIDI gives you huge clean datasets and great results, and demonstrates every
skill the task asks for.

## How to run it (Google Colab)

1. Go to colab.research.google.com, sign in, click New notebook.
2. Runtime -> Change runtime type -> T4 GPU -> Save. (Free GPU.)
3. Open music_generation.py. Copy each STAGE (marked with ===== headers)
   into its OWN Colab cell, in order.
4. Run cells top to bottom with Shift+Enter. Run Stage 1, see it work,
   then Stage 2, and so on. Do not paste everything into one cell.

## The pipeline (five stages)

1. Install libraries + download MIDI data.
2. Read MIDI files into a list of notes/chords (using music21).
3. Turn notes into numeric training sequences ("given 100 notes, predict
   the next").
4. Build and train the LSTM (this uses the GPU).
5. Generate new notes and save them as output.mid.

## IMPORTANT: you need more than one MIDI file

Stage 1 downloads a single sample file to prove the pipeline works, but one
file cannot train a good model — it will just memorize that one song. For
real results you want roughly 50 or more files. Two easy ways:

- Clone a known classical MIDI dataset in a Colab cell:
  `!git clone https://github.com/Skuldur/Classical-Piano-Composer.git`
  then point the code at its `midi_songs` folder.
- Or download free public-domain classical MIDI (e.g. from classical MIDI
  archives) and upload them via Colab's Files panel (left sidebar) into a
  `midi_songs` folder.

## Tuning for better music

- `SEQUENCE_LENGTH` (default 100): how much context the model sees.
- `epochs` (default 30): raise to 100+ once you confirm it works. More
  epochs = better learning, but longer training.
- In generate_notes, `argmax` always picks the single most likely note,
  which can get repetitive. A common improvement is "temperature sampling"
  — picking randomly weighted by probability — for more variety.

## Listening to the result

Download `output.mid` from Colab's Files panel. Play it with any MIDI
player, or import it into a free tool like MuseScore to see and hear the
notes. To turn it into an audio file (mp3/wav), open it in MuseScore and
export, or use a soundfont with a tool like FluidSynth.

## How it maps to the task

1. Collect MIDI data       -> Stage 1
2. Preprocess with music21 -> Stages 2 and 3
3. Build deep learning LSTM-> Stage 4
4. Train the model         -> Stage 4 (model.fit)
5. Convert to MIDI + play  -> Stage 5
