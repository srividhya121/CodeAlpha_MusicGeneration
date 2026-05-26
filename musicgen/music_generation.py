"""
music_generation.py — LSTM music generation, classical MIDI.

This is the full reference. In Google Colab, paste each STAGE into its own
cell and run them in order (Shift+Enter). Run Stage 1 first, see it work,
then move to Stage 2, and so on. Do NOT paste everything into one cell.

Pipeline: get MIDI -> read notes -> make sequences -> train LSTM ->
          generate new notes -> save as MIDI.
"""

# =====================================================================
# STAGE 1 — Install libraries and download classical MIDI data.
# Paste this into Colab cell 1.
# =====================================================================
# music21 reads/writes MIDI. tensorflow is the deep-learning library.
# The "!" prefix runs a shell command inside Colab.

# !pip install music21 -q

# Download a small, clean set of classical piano MIDI files (public domain).
# We use a well-known GitHub collection of classical pieces.
import os
import urllib.request

os.makedirs("midi_songs", exist_ok=True)

# A few public-domain classical MIDI files to start with.
# (In Colab you can also upload your own MIDI via the Files panel on the left.)
SAMPLE_MIDI_URLS = [
    "https://raw.githubusercontent.com/Skuldur/Classical-Piano-Composer/master/midi_songs/EyesOnMePiano.mid",
]

for url in SAMPLE_MIDI_URLS:
    name = os.path.join("midi_songs", url.split("/")[-1])
    try:
        urllib.request.urlretrieve(url, name)
        print("Downloaded:", name)
    except Exception as e:
        print("Could not download", url, "-", e)

print("\nFiles in midi_songs:", os.listdir("midi_songs"))
# NOTE: one file is not enough to train well. See the note after this stage
# about getting the full dataset — you want at least ~50 files.


# =====================================================================
# STAGE 2 — Read the MIDI files into a flat list of notes.
# Paste into Colab cell 2.
# =====================================================================
# music21 turns each MIDI file into a stream of musical objects. We walk
# through them and record each Note (single pitch) and Chord (several
# pitches at once) as a text string, e.g. "E4" or "4.7.11".

from music21 import converter, instrument, note, chord
import glob
import pickle


def get_notes():
    notes = []
    for file in glob.glob("midi_songs/*.mid"):
        midi = converter.parse(file)
        print("Parsing", file)

        notes_to_parse = None
        try:
            # If the file has separate instrument parts, take the first.
            parts = instrument.partitionByInstrument(midi)
            notes_to_parse = parts.parts[0].recurse()
        except Exception:
            # Otherwise just take all the notes flat.
            notes_to_parse = midi.flatten().notes

        for element in notes_to_parse:
            if isinstance(element, note.Note):
                # A single note: store its pitch name, e.g. "E4".
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                # A chord: store the pitches joined by dots, e.g. "4.7.11".
                notes.append(".".join(str(n) for n in element.normalOrder))

    # Save so we don't have to re-parse every time.
    with open("notes.pkl", "wb") as f:
        pickle.dump(notes, f)

    return notes


notes = get_notes()
print("\nTotal notes/chords extracted:", len(notes))
print("First 20:", notes[:20])
print("Unique symbols:", len(set(notes)))


# =====================================================================
# STAGE 3 — Turn the notes into training sequences.
# Paste into Colab cell 3.
# =====================================================================
# A neural network needs numbers, not text. And it learns "given the last
# N notes, predict the next one." So we:
#   1. Map every unique note symbol to a number.
#   2. Slide a window of length N over the notes: the window is the input,
#      the note right after it is the target to predict.

import numpy as np
from tensorflow.keras.utils import to_categorical

SEQUENCE_LENGTH = 100  # how many past notes the model sees to predict the next


def prepare_sequences(notes, sequence_length=SEQUENCE_LENGTH):
    pitch_names = sorted(set(notes))
    n_vocab = len(pitch_names)

    # Map each symbol to an integer, e.g. {"C4": 0, "E4": 1, ...}.
    note_to_int = {note: number for number, note in enumerate(pitch_names)}

    network_input = []
    network_output = []

    # Slide the window across all notes.
    for i in range(len(notes) - sequence_length):
        seq_in = notes[i : i + sequence_length]          # 100 notes
        seq_out = notes[i + sequence_length]             # the next note
        network_input.append([note_to_int[c] for c in seq_in])
        network_output.append(note_to_int[seq_out])

    n_patterns = len(network_input)

    # Reshape input into (samples, timesteps, features) — what LSTM expects.
    X = np.reshape(network_input, (n_patterns, sequence_length, 1))
    # Normalize integers to 0..1 so the network trains more smoothly.
    X = X / float(n_vocab)
    # One-hot encode the target (turn each target int into a vector).
    y = to_categorical(network_output, num_classes=n_vocab)

    return X, y, note_to_int, pitch_names, n_vocab, network_input


X, y, note_to_int, pitch_names, n_vocab, raw_input = prepare_sequences(notes)
print("Training examples:", X.shape[0])
print("Input shape:", X.shape, " Output shape:", y.shape)
print("Vocabulary size (unique notes):", n_vocab)


# =====================================================================
# STAGE 4 — Build and train the LSTM model.
# Paste into Colab cell 4. THIS is the part that uses the GPU.
# =====================================================================
# An LSTM is a network that remembers context across a sequence — perfect
# for music, where the next note depends on what came before.

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint


def build_model(X, n_vocab):
    model = Sequential()
    # First LSTM layer: reads the sequence, returns sequences for the next layer.
    model.add(LSTM(256, input_shape=(X.shape[1], X.shape[2]), return_sequences=True))
    model.add(Dropout(0.3))   # randomly ignore 30% of connections to avoid overfitting
    model.add(LSTM(256))      # second LSTM, returns a single summary vector
    model.add(Dense(128))     # a normal layer
    model.add(Dropout(0.3))
    # Output layer: one number per possible note, softmax makes them probabilities.
    model.add(Dense(n_vocab, activation="softmax"))

    # categorical_crossentropy is the standard loss for "pick one of N classes".
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    return model


model = build_model(X, n_vocab)
model.summary()

# Save the best weights as training goes, so we keep the best version.
checkpoint = ModelCheckpoint(
    "best_weights.keras", monitor="loss", save_best_only=True, mode="min"
)

# epochs = how many times to go through all the data. Start small (e.g. 30)
# to confirm it works, then increase to 100+ for better music.
model.fit(X, y, epochs=30, batch_size=64, callbacks=[checkpoint])


# =====================================================================
# STAGE 5 — Generate new notes and save as MIDI.
# Paste into Colab cell 5.
# =====================================================================
# We give the trained model a random starting sequence, let it predict the
# next note, append it, slide the window, and repeat — building new music.

from tensorflow.keras.models import load_model
from music21 import stream
import random


def generate_notes(model, network_input, pitch_names, n_vocab, num_notes=200, temperature=0.8):
    # temperature controls variety:
    #   0.5 = safe and melodic, 0.8 = balanced, 1.2 = wild/experimental.
    # Lower temperature repeats more; higher takes more risks.
    int_to_note = {number: note for number, note in enumerate(pitch_names)}

    # Start from a random existing sequence as the seed.
    start = random.randint(0, len(network_input) - 1)
    pattern = list(network_input[start])
    prediction_output = []

    for _ in range(num_notes):
        prediction_input = np.reshape(pattern, (1, len(pattern), 1))
        prediction_input = prediction_input / float(n_vocab)

        prediction = model.predict(prediction_input, verbose=0)[0]

        # Temperature sampling: instead of always taking the single most
        # likely note (np.argmax, which loops/repeats), reshape the
        # probabilities by temperature and pick randomly weighted by them.
        prediction = np.log(prediction + 1e-9) / temperature
        exp_preds = np.exp(prediction)
        prediction = exp_preds / np.sum(exp_preds)
        index = np.random.choice(len(prediction), p=prediction)

        result = int_to_note[index]
        prediction_output.append(result)

        pattern.append(index)
        pattern = pattern[1:]                # slide the window forward

    return prediction_output


def create_midi(prediction_output, filename="output.mid"):
    offset = 0
    output_notes = []

    for pattern in prediction_output:
        # A chord (contains dots) vs a single note.
        if ("." in pattern) or pattern.isdigit():
            notes_in_chord = pattern.split(".")
            chord_notes = []
            for current_note in notes_in_chord:
                new_note = note.Note(int(current_note))
                new_note.storedInstrument = instrument.Piano()
                chord_notes.append(new_note)
            new_chord = chord.Chord(chord_notes)
            new_chord.offset = offset
            output_notes.append(new_chord)
        else:
            new_note = note.Note(pattern)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)

        offset += 0.5  # space each note half a beat apart

    midi_stream = stream.Stream(output_notes)
    midi_stream.write("midi", fp=filename)
    print("Saved", filename)


best = load_model("best_weights.keras")
generated = generate_notes(best, raw_input, pitch_names, n_vocab)
create_midi(generated, "output.mid")
print("Done. Download output.mid from the Files panel and play it.")
