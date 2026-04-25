import os
import gradio as gr
import numpy as np
import librosa
import crepe
import pickle
import h5py
from collections import Counter
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==========================================
# 📂 PATHS & CONFIGURATION
# ==========================================
WEIGHTS_PATH = "model/final_3_raga_weights.weights.h5"
META_PATH = "model/final_3_raga_meta.pkl"

# ==========================================
# 🧠 METADATA LOADING & COMPATIBILITY FIX
# ==========================================
class CustomUnpickler(pickle.Unpickler):
    """
    Handles NumPy 1.x vs 2.x compatibility issues by mapping 
    numpy._core references back to numpy.core during unpickling.
    """
    def find_class(self, module, name):
        if module == 'numpy._core.multiarray':
            module = 'numpy.core.multiarray'
        elif module == 'numpy._core.numeric':
            module = 'numpy.core.numeric'
        return super().find_class(module, name)

with open(META_PATH, "rb") as f:
    meta = CustomUnpickler(f).load()

LABEL_CLASSES = meta["label_classes"]
SHIFT = meta["shift"]
MAX_LEN = meta["max_len"]
VOCAB_SIZE = meta["vocab_size"]

# ==========================================
# 🤖 MODEL ARCHITECTURE & WEIGHTS RECONSTRUCTION
# ==========================================
def build_model():
    """Builds exact architecture to match the saved weights."""
    model = Sequential([
        Embedding(input_dim=VOCAB_SIZE, output_dim=64, mask_zero=True),
        Bidirectional(LSTM(128, return_sequences=True)),
        Dropout(0.3),
        Bidirectional(LSTM(64)),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(len(LABEL_CLASSES), activation="softmax")
    ])
    model.build(input_shape=(None, MAX_LEN))
    return model

def load_custom_weights(model, weights_path):
    """
    Manually loads weights from a Keras 3 format (.weights.h5) 
    into a TensorFlow 2.x/Keras 2.x model layer by layer.
    """
    with h5py.File(weights_path, 'r') as f:
        layers_group = f['layers']
        
        # Layer 0: Embedding
        w_emb = layers_group['embedding']['vars']['0'][:]
        model.layers[0].set_weights([w_emb])
        
        # Layer 1: Bidirectional(LSTM(128))
        g_bi1 = layers_group['bidirectional']
        fw1 = [g_bi1['forward_layer']['cell']['vars'][str(i)][:] for i in range(3)]
        bw1 = [g_bi1['backward_layer']['cell']['vars'][str(i)][:] for i in range(3)]
        model.layers[1].set_weights(fw1 + bw1)
        
        # Layer 3: Bidirectional(LSTM(64))
        g_bi2 = layers_group['bidirectional_1']
        fw2 = [g_bi2['forward_layer']['cell']['vars'][str(i)][:] for i in range(3)]
        bw2 = [g_bi2['backward_layer']['cell']['vars'][str(i)][:] for i in range(3)]
        model.layers[3].set_weights(fw2 + bw2)
        
        # Layer 5: Dense(64)
        g_d1 = layers_group['dense']
        model.layers[5].set_weights([g_d1['vars']['0'][:], g_d1['vars']['1'][:]])
        
        # Layer 7: Dense(3)
        g_d2 = layers_group['dense_1']
        model.layers[7].set_weights([g_d2['vars']['0'][:], g_d2['vars']['1'][:]])

# Initialize model and load parameters securely
model = build_model()
load_custom_weights(model, WEIGHTS_PATH)

# ==========================================
# ⚙️ CORE PROCESSING LOGIC
# ==========================================
def hz_to_midi(f):
    """Converts frequency in Hz to MIDI pitch."""
    return 69 + 12 * np.log2(f / 440.0)

def collapse(seq):
    """Removes consecutive duplicates from a sequence."""
    if not seq:
        return seq
    out = [seq[0]]
    for x in seq[1:]:
        if x != out[-1]:
            out.append(x)
    return out

def add_features(seq):
    """Adds first-order differences to the sequence."""
    if not seq:
        return seq
    diff = np.diff(seq, prepend=seq[0])
    return list(seq) + list(diff)

def process_and_predict(seq):
    """
    Takes an interval sequence, filters, extracts features, 
    pads, and returns model predictions.
    """
    seq = collapse(seq)
    
    # Validation: reject weak sequences
    if len(seq) < 5 or len(set(seq)) < 3:
        return (
            "N/A", 
            0.0, 
            "Sequence too weak (requires length >= 5 and unique values >= 3)", 
            len(seq), 
            str(sorted(set(seq)))
        )

    num_points = len(seq)
    unique_vals = sorted(set(seq))

    # Feature Engineering
    featured_seq = add_features(seq)
    
    # Metadata normalization
    shifted_seq = [x + SHIFT for x in featured_seq]

    # Preprocessing
    x = pad_sequences(
        [shifted_seq], 
        maxlen=MAX_LEN, 
        padding="post", 
        truncating="post", 
        value=0
    )
    
    # Inference
    probs = model.predict(x, verbose=0)[0]

    # Post-processing outputs
    idx = int(np.argmax(probs))
    predicted_raga = LABEL_CLASSES[idx].capitalize()
    confidence = float(probs[idx])
    
    prob_dist = {LABEL_CLASSES[i].capitalize(): float(probs[i]) for i in range(len(LABEL_CLASSES))}
    
    return predicted_raga, confidence, prob_dist, num_points, str(unique_vals)

# ==========================================
# 🎤 AUDIO PIPELINE
# ==========================================
def analyze_audio(audio_path, base_midi):
    """End-to-end pipeline handling file upload to Raga prediction."""
    if audio_path is None:
        return "Error", 0.0, "Please upload an audio file first.", 0, "[]"

    try:
        # Load audio using standard librosa
        y, sr = librosa.load(audio_path, sr=16000, mono=True)
        
        # Pitch extraction via CREPE
        time, freq, conf, _ = crepe.predict(y, sr, step_size=20, viterbi=True, verbose=0)

        # Filtering & Pitch Tracking
        intervals = []
        for f, c in zip(freq, conf):
            if f > 0 and c > 0.5:
                midi = hz_to_midi(f)
                interval = int(round(midi - base_midi))
                # Validate interval boundaries
                if -12 <= interval <= 23:
                    intervals.append(interval)

        if not intervals:
            return "Error", 0.0, "No valid pitch detected in the allowed range (-12 to 23).", 0, "[]"

        # Forward through ML pipeline
        predicted_raga, confidence, prob_dist, num_points, unique_vals = process_and_predict(intervals)

        # Formatting Dict for UI
        prob_str = "\n".join([f"{k}: {v:.1%}" for k, v in prob_dist.items()]) if isinstance(prob_dist, dict) else prob_dist

        return predicted_raga, confidence, prob_str, num_points, unique_vals
    
    except Exception as e:
        return "Error", 0.0, f"Exception occurred: {str(e)}", 0, "[]"

# ==========================================
# 📝 SWARA COMPOSER / INTERVAL PIPELINE
# ==========================================
LOWER_OCTAVE = {
    "सा↓": -12, "रे़↓": -11, "रे↓": -10, "ग़↓": -9, "ग↓": -8, "म↓": -7,
    "म्↓": -6, "प↓": -5, "ध़↓": -4, "ध↓": -3, "नि़↓": -2, "नि↓": -1
}

MIDDLE_OCTAVE = {
    "सा": 0, "रे़": 1, "रे": 2, "ग़": 3, "ग": 4, "म": 5,
    "म्": 6, "प": 7, "ध़": 8, "ध": 9, "नि़": 10, "नि": 11
}

HIGHER_OCTAVE = {
    "सा↑": 12, "रे़↑": 13, "रे↑": 14, "ग़↑": 15, "ग↑": 16, "म↑": 17,
    "म्↑": 18, "प↑": 19, "ध़↑": 20, "ध↑": 21, "नि़↑": 22, "नि↑": 23
}

SWARA_TO_INT = {**LOWER_OCTAVE, **MIDDLE_OCTAVE, **HIGHER_OCTAVE}
INT_TO_SWARA = {v: k for k, v in SWARA_TO_INT.items()}

def add_swara(swara_name, current_seq):
    if current_seq is None:
        current_seq = []
    current_seq.append(SWARA_TO_INT[swara_name])
    dev_str = " → ".join([INT_TO_SWARA[x] for x in current_seq])
    num_str = str(current_seq)
    return current_seq, dev_str, num_str

def undo_swara(current_seq):
    if current_seq is None or len(current_seq) == 0:
        return [], "", "[]"
    current_seq.pop()
    dev_str = " → ".join([INT_TO_SWARA[x] for x in current_seq]) if current_seq else ""
    num_str = str(current_seq)
    return current_seq, dev_str, num_str

def clear_swara():
    return [], "", "[]"

def generate_hints(seq):
    if not seq:
        return "Start building sequence..."
    hints = []
    if any((x % 12) == 4 for x in seq): hints.append("🎵 Contains ग (Ga) → Likely Deshkar")
    if any((x % 12) == 5 for x in seq): hints.append("🎵 Contains म (Ma) → Likely Durga")
    if any((x % 12) == 6 for x in seq): hints.append("🎵 Contains म् (Tivra Ma) → Likely Yaman")
    
    if not hints:
        return "No strong raga signatures yet."
    return "\n".join(hints)

def predict_swara_sequence(seq):
    if not seq:
        return "Error", 0.0, "Please add swaras first.", "", "No sequence."
        
    predicted_raga, confidence, prob_dist, num_points, unique_vals = process_and_predict(seq)
    
    prob_str = "\n".join([f"{k}: {v:.1%}" for k, v in prob_dist.items()]) if isinstance(prob_dist, dict) else prob_dist
    
    cleaned_seq_ints = collapse(seq)
    cleaned_devanagari = " → ".join([INT_TO_SWARA.get(x, str(x)) for x in cleaned_seq_ints])
    
    hints = generate_hints(seq)
    
    return predicted_raga, confidence, f"{cleaned_devanagari}\n({cleaned_seq_ints})", prob_str, hints

def make_add_swara_fn(swara_name):
    def fn(seq):
        return add_swara(swara_name, seq)
    return fn

# ==========================================
# 🖥️ GRADIO USER INTERFACE
# ==========================================
coffee_brown = gr.themes.Color(
    c50="#fdf8f5",
    c100="#f5ebe6",
    c200="#eadecf",
    c300="#d4baab",
    c400="#b88c75",
    c500="#a36e52",
    c600="#875338",
    c700="#6b3e26",
    c800="#5c3623",
    c900="#4d2c1c",
    c950="#2e170c",
)

coffee_theme = gr.themes.Soft(
    primary_hue=coffee_brown,
    secondary_hue="amber",
    neutral_hue="stone"
).set(
    body_background_fill="*neutral_50",
    block_background_fill="white",
    block_label_background_fill="*primary_100",
    block_label_text_color="*primary_800",
    button_primary_background_fill="*primary_600",
    button_primary_background_fill_hover="*primary_700",
    button_primary_text_color="white",
    button_secondary_background_fill="*neutral_200",
    button_secondary_background_fill_hover="*neutral_300",
    slider_color="*primary_500"
)

with gr.Blocks(theme=coffee_theme) as app:
    gr.Markdown("# 🎵 Raga Analyzer (BiLSTM)")
    gr.Markdown("A production-ready AI tool to analyze Hindustani classical music recordings and detect ragas (**Deshkar, Durga, Yaman**).")
    
    with gr.Tabs():
        # TAB 1: AUDIO
        with gr.TabItem("🎤 Audio Test"):
            with gr.Row():
                with gr.Column():
                    audio_input = gr.Audio(type="filepath", label="Upload Singer's Audio")
                    base_midi_input = gr.Number(value=52, label="Base MIDI (Sa)", info="Tonic reference. Default 52 is roughly E3.")
                    analyze_btn = gr.Button("🔍 Analyze Raga", variant="primary")
                    
                with gr.Column():
                    audio_raga_out = gr.Textbox(label="Predicted Raga", text_align="center")
                    audio_conf_out = gr.Number(label="Confidence (0-1)")
                    audio_pts_out = gr.Number(label="Valid Pitch Points Extracted")
                    audio_uniq_out = gr.Textbox(label="Unique Intervals Detected")
                    audio_probs_out = gr.Textbox(label="Class Probabilities")
                    
            analyze_btn.click(
                fn=analyze_audio, 
                inputs=[audio_input, base_midi_input], 
                outputs=[audio_raga_out, audio_conf_out, audio_probs_out, audio_pts_out, audio_uniq_out]
            )

        # TAB 2: SWARA COMPOSER
        with gr.TabItem("🎛️ Swara Composer"):
            seq_state = gr.State([])
            
            with gr.Row():
                with gr.Column(scale=2):
                    gr.Markdown("### 1. Build Sequence")
                    
                    gr.Markdown("**Lower Octave (मन्द्र सप्तक)**")
                    with gr.Row():
                        btn_lower = {}
                        for swara in LOWER_OCTAVE.keys():
                            btn_lower[swara] = gr.Button(swara, min_width=20)
                            
                    gr.Markdown("**Middle Octave (मध्य सप्तक)**")
                    with gr.Row():
                        btn_middle = {}
                        for swara in MIDDLE_OCTAVE.keys():
                            btn_middle[swara] = gr.Button(swara, min_width=20)
                            
                    gr.Markdown("**Higher Octave (तार सप्तक)**")
                    with gr.Row():
                        btn_higher = {}
                        for swara in HIGHER_OCTAVE.keys():
                            btn_higher[swara] = gr.Button(swara, min_width=20)
                            
                    with gr.Row():
                        undo_btn = gr.Button("⬅️ Undo Last", variant="secondary")
                        clear_btn = gr.Button("🔁 Clear All", variant="stop")
                        
                    gr.Markdown("### 2. Current Sequence")
                    devanagari_display = gr.Textbox(label="Devanagari Sequence", interactive=False)
                    numeric_display = gr.Textbox(label="Numeric Sequence (MIDI Intervals)", interactive=False)
                    hints_display = gr.Textbox(label="💡 Live Raga Hints", interactive=False, value="Start building sequence...")
                    
                    predict_swara_btn = gr.Button("⚡ Predict Raga", variant="primary", size="lg")

                with gr.Column(scale=1):
                    gr.Markdown("### 3. Analysis Result")
                    swara_raga_out = gr.Textbox(label="Predicted Raga", text_align="center")
                    swara_conf_out = gr.Number(label="Confidence (0-1)")
                    swara_clean_out = gr.Textbox(label="Cleaned Sequence (Duplicates Removed)")
                    swara_probs_out = gr.Textbox(label="Class Probabilities")

            # Connect buttons
            all_btns = {**btn_lower, **btn_middle, **btn_higher}
            for swara, btn in all_btns.items():
                btn.click(
                    fn=make_add_swara_fn(swara),
                    inputs=[seq_state],
                    outputs=[seq_state, devanagari_display, numeric_display]
                ).then(
                    fn=generate_hints,
                    inputs=[seq_state],
                    outputs=[hints_display]
                )
                
            undo_btn.click(
                fn=undo_swara,
                inputs=[seq_state],
                outputs=[seq_state, devanagari_display, numeric_display]
            ).then(
                fn=generate_hints,
                inputs=[seq_state],
                outputs=[hints_display]
            )
            
            clear_btn.click(
                fn=clear_swara,
                inputs=[],
                outputs=[seq_state, devanagari_display, numeric_display]
            ).then(
                fn=generate_hints,
                inputs=[seq_state],
                outputs=[hints_display]
            )
            
            predict_swara_btn.click(
                fn=predict_swara_sequence,
                inputs=[seq_state],
                outputs=[swara_raga_out, swara_conf_out, swara_clean_out, swara_probs_out, hints_display]
            )

if __name__ == "__main__":
    # Launching application on default port
    app.launch()