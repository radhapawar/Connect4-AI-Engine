import anvil.server
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
import numpy as np
import sys
from datetime import datetime

print("START: Backend Starting, about to connect to Anvil", file=sys.stderr, flush=True)

# í ½í´‘ Anvil Uplink Key
anvil.server.connect(os.environ.get("ANVIL_UPLINK_KEY", "YOUR_KEY_HERE")

print("Anvil Uplink connection established successfully", file=sys.stderr, flush=True)

# í ½í³‚ Model paths (SavedModel directories)
CNN_PATH = "/c4home/bitnami/c4_backend/cnn_savedmodel"
TR_PATH  = "/c4home/bitnami/c4_backend/transformer_savedmodel"

print("Loading models...", flush=True)

# í ½í´¹ Load SavedModels (TF SavedModel -> generic _UserObject)
cnn_model = tf.saved_model.load(CNN_PATH)
transformer_model = tf.saved_model.load(TR_PATH)

# í ½í´¹ Get inference functions
cnn_infer = cnn_model.signatures["serving_default"]
tr_infer  = transformer_model.signatures["serving_default"]

print(" CNN model loaded.", flush=True)
print(" Transformer model loaded.", flush=True)

# í ½í´¹ Detect signature input keys (SavedModel often expects keyword-only args)
CNN_INPUT_KEY = list(cnn_infer.structured_input_signature[1].keys())[0]
TR_INPUT_KEY  = list(tr_infer.structured_input_signature[1].keys())[0]

def _ensure_1_6_7_2(x: np.ndarray) -> np.ndarray:
    """
    Normalize board to shape (1, 6, 7, 2).
    Accepts:
      - (6,7)       -> converts to (6,7,2) by adding a zero second channel
      - (6,7,2)     -> adds batch dim
      - (1,6,7,2)   -> unchanged
    """
    if x.ndim == 2:  # (6,7)
        x = np.stack([x, np.zeros_like(x)], axis=-1)  # (6,7,2)
    if x.ndim == 3:  # (6,7,2)
        x = np.expand_dims(x, axis=0)  # (1,6,7,2)
    return x.astype(np.float32)

def _run_infer(infer_fn, input_key: str, x_np: np.ndarray) -> np.ndarray:
    """
    Run SavedModel signature with keyword input and return numpy predictions.
    """
    x_tf = tf.convert_to_tensor(x_np, dtype=tf.float32)
    outputs = infer_fn(**{input_key: x_tf})      # dict of tensors
    y = next(iter(outputs.values()))             # first output tensor
    return y.numpy()                             # numpy array (1,7) expected

@anvil.server.callable
def get_move(board, model_type="cnn"):
    print("--------------------------------------------------", flush=True)
    print(f" Move request received at {datetime.now()}", flush=True)

    x = np.array(board)
    x = _ensure_1_6_7_2(x)

    use_transformer = str(model_type).lower().startswith("t")
    infer_fn = tr_infer if use_transformer else cnn_infer
    input_key = TR_INPUT_KEY if use_transformer else CNN_INPUT_KEY

    preds = _run_infer(infer_fn, input_key, x)

    print(
        "MODEL SELECTED", "transformer" if use_transformer else "cnn",
        "INPUT SHAPE:", x.shape,
        "OUTPUT SHAPE:", preds.shape,
        file=sys.stderr,
        flush=True
    )

    print("Prediction probabilities:", preds[0].tolist(), flush=True)
    move = int(np.argmax(preds[0]))
    print("Chosen move:", move, flush=True)
    return move

print("Backend fully operational", file=sys.stderr, flush=True)
anvil.server.wait_forever()
