# app.py
from flask import Flask, render_template, request, session, send_file, abort
import random
import time
import os
import pandas as pd
import sqlite3
from sklearn.linear_model import SGDClassifier
import numpy as np

app = Flask(__name__)
app.secret_key = "change-me-for-prod"

# -------------------------
# Config / Word Pool
# -------------------------

with open("words.txt", "r") as file:
    WORDS = file.read()

WORDS = WORDS.split()

LETTERS = "abcdefghijklmnopqrstuvwxyz"
DB_PATH = "mistakes.db"

# -------------------------
# In-memory "database" + model
# -------------------------
# Columns: length, rare_letters, has_repeat, mistake, typed_word, correct_word
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS mistakes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            length INTEGER,
            rare_letters INTEGER,
            has_repeat INTEGER,
            mistake INTEGER,
            typed_word TEXT,
            correct_word TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

def insert_row(row):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        INSERT INTO mistakes (length, rare_letters, has_repeat, mistake, typed_word, correct_word)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (row["length"], row["rare_letters"], row["has_repeat"], row["mistake"], row["typed_word"], row["correct_word"]))
    conn.commit()
    conn.close()

def load_all_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT length, rare_letters, has_repeat, mistake, typed_word, correct_word FROM mistakes", conn)
    conn.close()
    return df

mistake_data = pd.DataFrame(columns=[
    "length", "rare_letters", "has_repeat", "mistake", "typed_word", "correct_word"
])

model = SGDClassifier(loss="log_loss")
classes_initialized = False

# -------------------------
# Feature extraction
# -------------------------
def extract_features(word: str):
    """Return feature dict used for training/prediction."""
    w = word.lower()
    return {
        "length": len(w),
        "rare_letters": sum(1 for c in w if c in "zqxjk"),
        "has_repeat": int(any(w[i] == w[i + 1] for i in range(len(w) - 1)))
    }

# -------------------------
# ML helpers
# -------------------------
def train_model(row):
    """Incrementally train on a single mistake row."""
    global model, classes_initialized
    X = np.array([[row["length"], row["rare_letters"], row["has_repeat"]]])
    y = np.array([row["mistake"]])
    if not classes_initialized:
        model.partial_fit(X, y, classes=[0, 1])
        classes_initialized = True
    else:
        model.partial_fit(X, y)

def predict_difficult_words():
    """Return a list of 20 words. Uses model probabilities as weights if model available."""
    global model, classes_initialized
    if not classes_initialized:
        return random.sample(WORDS, 20)

    features = pd.DataFrame([extract_features(w) for w in WORDS])
    probs = model.predict_proba(features)[:, 1]  # probability of mistake

    # normalize to [0,1]
    min_p, max_p = probs.min(), probs.max()
    if max_p > min_p:
        probs = (probs - min_p) / (max_p - min_p)
    else:
        probs = [1.0 for _ in probs]

    # baseline so easy words still appear (mix of hard + random)
    weights = [float(p) + 0.3 for p in probs]
    # weighted sampling (duplicates possible)
    chosen = random.choices(WORDS, weights=weights, k=20)
    return chosen

# -------------------------
# Routes
# -------------------------
@app.route("/")
def index():
    words = predict_difficult_words()
    session["test_words"] = words
    # timer will be set by client when typing starts
    session["start_time"] = None
    return render_template("typing.html", words=words)

@app.route("/start_timer", methods=["POST"])
def start_timer():
    session["start_time"] = time.time()
    return ("", 204)

@app.route("/submit", methods=["POST"])
def submit():
    """
    Handle submission:
    - compute per-character accuracy and per-letter stats
    - append per-word feature rows to mistake_data
    - persist mistake_data to sqlite
    - retrain model (incrementally)
    - render results page
    """
    global mistake_data, model

    typed_text = request.form.get("typed_text", "").strip()
    test_words = session.get("test_words", [])
    typed_words = typed_text.split()

    # per-character stats for analysis page (a-z)
    per_char_stats = {ch: {"correct": 0, "total": 0} for ch in LETTERS}

    total_correct_chars = 0
    total_chars = 0
    wrong_words = []

    # Compare expected vs typed (position-wise) for each word
    for expected, typed in zip(test_words, typed_words + [""] * (len(test_words) - len(typed_words))):
        exp = expected.lower()
        typ = typed.lower()

        # char-level accounting (expected length)
        for i, c in enumerate(exp):
            total_chars += 1
            if c in per_char_stats:
                per_char_stats[c]["total"] += 1
            if i < len(typ) and typ[i] == c:
                total_correct_chars += 1
                if c in per_char_stats:
                    per_char_stats[c]["correct"] += 1

        # extra typed characters beyond expected length count as mistakes
        if len(typ) > len(exp):
            extra = len(typ) - len(exp)
            total_chars += extra
            # these extra chars don't map to any expected letter, so not credited

        # record wrong words for display (expected, typed)
        if exp != typ:
            wrong_words.append((expected, typed))

        # append training row to mistake_data (features + typed/correct words + label)
        feats = extract_features(expected)
        row = {
            "length": feats["length"],
            "rare_letters": feats["rare_letters"],
            "has_repeat": feats["has_repeat"],
            "mistake": int(exp != typ),
            "typed_word": typed,
            "correct_word": expected
        }
        mistake_data = pd.concat([mistake_data, pd.DataFrame([row])], ignore_index=True)
        insert_row(row)
        train_model(row)

    # compute accuracy (character-based)
    accuracy = round((total_correct_chars / total_chars) * 100, 2) if total_chars > 0 else 0.0

    # timer & WPM calculation (5 keystrokes = 1 word)
    start_time = session.get("start_time")
    end_time = time.time()
    elapsed = end_time - start_time if start_time else 1.0
    wpm = round(((len(typed_text) / 5) / elapsed) * 60, 2) if elapsed > 0 else 0.0

    # save per-character stats to session (for analysis route)
    session["per_char_stats"] = per_char_stats

    # For "Mistakes" stat we show number of mistyped words (not char-level mistakes)
    total_mistakes = len(wrong_words)

    return render_template(
        "results.html",
        wpm=wpm,
        accuracy=accuracy,
        total_mistakes=total_mistakes,
        wrong_words=wrong_words
    )

@app.route("/analysis")
def analysis():
    # read per-char stats from session and convert to fraction [0,1] or None
    stats = session.get("per_char_stats", {ch: {"correct": 0, "total": 0} for ch in LETTERS})
    accuracies = {
        ch: (stats[ch]["correct"] / stats[ch]["total"]) if stats[ch]["total"] > 0 else None
        for ch in LETTERS
    }
    return render_template("analysis.html", accuracies=accuracies)

@app.route("/debug/mistakes")
def debug_mistakes():
    """Quick HTML view of current mistake_data (for debugging)."""
    # Return an HTML table; index=False so the CSV index isn't shown
    try:
        df = load_all_data()
        html_table = df.to_html(classes="table table-dark table-striped", index=False, justify="center")
        # add a download link
        html = f"""
            <div class="container" style="padding:24px;">
              <h3>Logged mistakes ({len(df)} rows)</h3>
              <p><a href="/download/mistakes">Download CSV</a></p>
              {html_table}
            </div>
        """
        return html
    except Exception as e:
        return f"<pre>Error rendering debug table: {e}</pre>", 500

@app.route("/download/mistakes")
def download_mistakes():
    df = load_all_data()
    if not df.empty:
        tmp_path = "mistakes_log.csv"
        df.to_csv(tmp_path, index=False)
        return send_file(tmp_path, as_attachment=True)
    else:
        return abort(404, description="No mistakes_log found (run some tests first).")

@app.route("/mistakes")
def mistakes_table():
    df = load_all_data()
    return df.to_html(classes="table table-dark table-striped table-bordered", justify="center")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

