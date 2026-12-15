"""
Voice Spoof Detector - interactive GUI
Works with the 542-dim pipeline (features.extract_universal_spoof_features),
model.pkl, scaler.pkl, threshold.pkl.

Features
  * Open a single audio file (.wav / .flac) and analyse it
  * Record from the microphone and analyse it  (needs: pip install sounddevice)
  * Play / stop the loaded audio                (needs: pip install sounddevice)
  * Live threshold slider (re-decides instantly, no re-extraction)
  * Probability gauge, waveform and spectrogram
  * Batch-analyse a whole folder, double-click a row to inspect it
  * Export results to CSV

Install extras:  pip install matplotlib sounddevice
"""
import os
import csv
import queue
import tempfile
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import joblib
import librosa
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    import sounddevice as sd
    import soundfile as sf
    HAS_AUDIO = True
except Exception:
    HAS_AUDIO = False

from features import extract_universal_spoof_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SR = 16000
AUDIO_EXT = (".wav", ".flac")

GREEN, RED, AMBER = "#2e9e5b", "#d64545", "#e0a526"
BG, CARD, FG, MUTED = "#1e2128", "#2a2f39", "#e8eaed", "#9aa0a6"


def load_artifacts():
    model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
    scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
    try:
        thr = float(joblib.load(os.path.join(BASE_DIR, "threshold.pkl")))
    except Exception:
        thr = 0.5
    # column of the "spoof" class (label_encoder: genuine=0, spoof=1)
    spoof_col = list(model.classes_).index(1)
    return model, scaler, thr, spoof_col


class SpoofApp:
    def __init__(self, root):
        self.root = root
        root.title("Voice Spoof Detector")
        root.geometry("1100x780")
        root.configure(bg=BG)

        self.model, self.scaler, self.eer_thr, self.spoof_col = load_artifacts()
        self.default_thr = self.eer_thr   # start from the calibrated threshold saved by training
        self.threshold = tk.DoubleVar(value=round(self.default_thr, 3))
        self.rec_secs = tk.IntVar(value=4)
        self.status = tk.StringVar(value="Ready. Open a file or record audio.")
        self.q = queue.Queue()

        self.cur_path = None
        self.cur_prob = None
        self.cur_audio = None
        self.results = {}   # tree item id -> (path, prob)
        self.busy = False

        self._style()
        self._build()
        self.root.after(100, self._poll)

    # ------------------------------------------------------------------ UI
    def _style(self):
        s = ttk.Style()
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=FG, fieldbackground=CARD)
        s.configure("TFrame", background=BG)
        s.configure("Card.TFrame", background=CARD)
        s.configure("TLabel", background=BG, foreground=FG)
        s.configure("Muted.TLabel", background=BG, foreground=MUTED)
        s.configure("TButton", padding=8, background=CARD, foreground=FG, borderwidth=0)
        s.map("TButton", background=[("active", "#3a4150")])
        s.configure("Treeview", background=CARD, fieldbackground=CARD, foreground=FG, rowheight=24, borderwidth=0)
        s.configure("Treeview.Heading", background="#3a4150", foreground=FG)
        s.map("Treeview", background=[("selected", "#44506a")])

    def _build(self):
        # ---- top bar
        bar = ttk.Frame(self.root, padding=10)
        bar.pack(fill="x")
        ttk.Button(bar, text="📂  Open file", command=self.open_file).pack(side="left", padx=3)
        ttk.Button(bar, text="🗂  Batch folder", command=self.open_folder).pack(side="left", padx=3)
        self.btn_rec = ttk.Button(bar, text="🎙  Record", command=self.record)
        self.btn_rec.pack(side="left", padx=3)
        ttk.Label(bar, text="sec:", style="Muted.TLabel").pack(side="left", padx=(6, 0))
        ttk.Spinbox(bar, from_=2, to=15, width=3, textvariable=self.rec_secs).pack(side="left")
        ttk.Button(bar, text="▶ Play", command=self.play).pack(side="left", padx=(16, 3))
        ttk.Button(bar, text="■ Stop", command=self.stop).pack(side="left", padx=3)
        ttk.Button(bar, text="💾 Export CSV", command=self.export_csv).pack(side="right", padx=3)

        # ---- result card
        card = ttk.Frame(self.root, style="Card.TFrame", padding=14)
        card.pack(fill="x", padx=12, pady=(4, 8))
        left = ttk.Frame(card, style="Card.TFrame")
        left.pack(side="left", fill="y")
        self.lbl_verdict = tk.Label(left, text="—", font=("Segoe UI", 30, "bold"), bg=CARD, fg=MUTED, width=11, anchor="w")
        self.lbl_verdict.pack(anchor="w")
        self.lbl_file = tk.Label(left, text="No file loaded", bg=CARD, fg=MUTED, anchor="w")
        self.lbl_file.pack(anchor="w")
        self.lbl_detail = tk.Label(left, text="", bg=CARD, fg=FG, anchor="w", justify="left")
        self.lbl_detail.pack(anchor="w", pady=(6, 0))

        right = ttk.Frame(card, style="Card.TFrame")
        right.pack(side="right", fill="x", expand=True, padx=(30, 0))
        tk.Label(right, text="Spoof probability (square-root scale)", bg=CARD, fg=MUTED).pack(anchor="w")
        self.gauge = tk.Canvas(right, height=80, bg=CARD, highlightthickness=0)
        self.gauge.pack(fill="x", pady=4)
        self.gauge.bind("<Configure>", lambda e: self._draw_gauge())

        trow = ttk.Frame(right, style="Card.TFrame")
        trow.pack(fill="x", pady=(6, 0))
        tk.Label(trow, text="Decision threshold", bg=CARD, fg=MUTED).pack(side="left")
        self.lbl_thr = tk.Label(trow, text="", bg=CARD, fg=FG, width=7)
        self.lbl_thr.pack(side="right")
        ttk.Button(trow, text="Calibrated", command=self.eer_thr_set).pack(side="right", padx=2)
        ttk.Button(trow, text="0.50", command=self.reset_thr).pack(side="right", padx=2)
        self.thr_entry = ttk.Entry(trow, width=8, justify="center")
        self.thr_entry.pack(side="right", padx=6)
        self.thr_entry.bind("<Return>", self._set_thr_from_entry)
        self.thr_entry.bind("<FocusOut>", self._set_thr_from_entry)
        ttk.Scale(trow, from_=0.0, to=1.0, variable=self.threshold, command=lambda v: self._on_thr()).pack(
            side="left", fill="x", expand=True, padx=10)

        # ---- plots
        self.fig = Figure(figsize=(8, 3.4), dpi=100, facecolor=BG)
        self.ax_w = self.fig.add_subplot(211)
        self.ax_s = self.fig.add_subplot(212)
        self.fig.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.12, hspace=0.45)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=12)
        self._style_axes()

        # ---- results table
        cols = ("file", "verdict", "spoof_prob")
        self.tree = ttk.Treeview(self.root, columns=cols, show="headings", height=6)
        for c, w in zip(cols, (620, 120, 120)):
            self.tree.heading(c, text=c.replace("_", " ").title())
            self.tree.column(c, width=w, anchor="w" if c == "file" else "center")
        self.tree.pack(fill="x", padx=12, pady=8)
        self.tree.tag_configure("spoof", foreground=RED)
        self.tree.tag_configure("genuine", foreground=GREEN)
        self.tree.bind("<Double-1>", self._on_row)

        # ---- status bar
        self.progress = ttk.Progressbar(self.root, mode="determinate")
        self.progress.pack(fill="x", padx=12)
        ttk.Label(self.root, textvariable=self.status, style="Muted.TLabel").pack(fill="x", padx=12, pady=(2, 8))

        self._on_thr()
        self._draw_gauge()

    def _style_axes(self):
        for ax, title in ((self.ax_w, "Waveform"), (self.ax_s, "Spectrogram")):
            ax.clear()
            ax.set_facecolor(CARD)
            ax.set_title(title, color=MUTED, fontsize=9, loc="left")
            ax.tick_params(colors=MUTED, labelsize=8)
            for sp in ax.spines.values():
                sp.set_color("#3a4150")

    # --------------------------------------------------------------- gauge
    def _draw_gauge(self):
        c = self.gauge
        c.delete("all")
        w = max(c.winfo_width(), 200)
        x0, x1, y0, y1 = 10, w - 10, 34, 54
        n = 80
        for i in range(n):  # green -> amber -> red gradient
            t = i / (n - 1)
            if t < 0.5:
                a, b, k = (46, 158, 91), (224, 165, 38), t / 0.5
            else:
                a, b, k = (224, 165, 38), (214, 69, 69), (t - 0.5) / 0.5
            col = "#%02x%02x%02x" % tuple(int(a[j] + (b[j] - a[j]) * k) for j in range(3))
            c.create_rectangle(x0 + (x1 - x0) * i / n, y0, x0 + (x1 - x0) * (i + 1) / n + 1, y1, fill=col, outline=col)

        def pos(p):  # sqrt scale expands the low end, where calibrated thresholds usually sit
            return x0 + (x1 - x0) * float(np.sqrt(min(max(p, 0.0), 1.0)))

        c.create_text(x0 + 6, (y0 + y1) / 2, text="genuine", fill="white", anchor="w", font=("Segoe UI", 8, "bold"))
        c.create_text(x1 - 6, (y0 + y1) / 2, text="spoof", fill="white", anchor="e", font=("Segoe UI", 8, "bold"))
        thr = self.threshold.get()
        tx = pos(thr)
        c.create_line(tx, y0 - 8, tx, y1 + 8, fill="white", width=2, dash=(3, 2))
        c.create_text(tx, y1 + 18, text=f"threshold {thr:.3f}", fill=MUTED, font=("Segoe UI", 8),
                      anchor="w" if tx < x0 + 60 else "center")
        if self.cur_prob is not None:
            px = pos(self.cur_prob)
            c.create_polygon(px, y0 - 2, px - 7, y0 - 14, px + 7, y0 - 14, fill="white", outline="")
            c.create_text(px, y0 - 24, text=f"{self.cur_prob * 100:.2f}%", fill="white",
                          font=("Segoe UI", 9, "bold"), anchor="w" if px < x0 + 30 else "center")

    # ------------------------------------------------------------ decisions
    def _verdict(self, prob):
        thr = self.threshold.get()
        if abs(prob - thr) < max(0.0005, 0.05 * thr):
            return ("BORDERLINE", AMBER)
        return ("SPOOF", RED) if prob >= thr else ("GENUINE", GREEN)

    def _on_thr(self):
        self.lbl_thr.config(text=f"{self.threshold.get():.3f}")
        if hasattr(self, "thr_entry") and self.root.focus_get() is not self.thr_entry:
            self.thr_entry.delete(0, "end")
            self.thr_entry.insert(0, f"{self.threshold.get():.4f}")
        self._draw_gauge()
        self._refresh_result()

    def _set_thr_from_entry(self, _e=None):
        try:
            v = float(self.thr_entry.get().replace("%", "").strip())
        except ValueError:
            return
        if v > 1:          # allow typing a percent, e.g. 1.1
            v /= 100
        v = min(max(v, 0.0), 1.0)
        if abs(v - self.threshold.get()) > 1e-9:
            self.threshold.set(v)
            self._on_thr()

    def reset_thr(self):
        self.threshold.set(0.50)
        self._on_thr()

    def eer_thr_set(self):
        self.threshold.set(round(self.eer_thr, 3))
        self._on_thr()

    def _refresh_result(self):
        if self.cur_prob is None:
            return
        text, col = self._verdict(self.cur_prob)
        thr = self.threshold.get()
        self.lbl_verdict.config(text=text, fg=col)
        self.lbl_file.config(text=os.path.basename(self.cur_path or ""))
        dur = len(self.cur_audio) / SR if self.cur_audio is not None else 0
        self.lbl_detail.config(
            text=f"Genuine confidence: {(1 - self.cur_prob) * 100:.2f}%\n"
                 f"Spoof probability:  {self.cur_prob * 100:.2f}%\n"
                 f"Margin vs threshold: {(self.cur_prob - thr) * 100:+.2f}%\n"
                 f"Duration: {dur:.2f}s")

    # ---------------------------------------------------------------- core
    def _score(self, path):
        feat = extract_universal_spoof_features(path).reshape(1, -1)
        prob = float(self.model.predict_proba(self.scaler.transform(feat))[0][self.spoof_col])
        return prob

    def _load_plot_audio(self, path):
        y, _ = librosa.load(path, sr=SR, mono=True)
        return y

    def _run(self, fn):
        if self.busy:
            self.status.set("Busy - please wait...")
            return
        self.busy = True
        self.progress.config(mode="indeterminate")
        self.progress.start(12)
        threading.Thread(target=fn, daemon=True).start()

    def _poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "single":
                    _, path, prob, y = msg
                    self._show(path, prob, y, add_row=True)
                elif kind == "show":
                    _, path, prob, y = msg
                    self._show(path, prob, y, add_row=False)
                elif kind == "row":
                    _, path, prob, i, n = msg
                    self._add_row(path, prob)
                    self.progress.config(mode="determinate", maximum=n, value=i)
                    self.status.set(f"Batch {i}/{n}")
                elif kind == "status":
                    self.status.set(msg[1])
                elif kind == "error":
                    self._done()
                    messagebox.showerror("Error", msg[1])
                elif kind == "done":
                    self._done(msg[1])
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _done(self, text="Done."):
        self.busy = False
        self.progress.stop()
        self.progress.config(mode="determinate", value=0)
        self.btn_rec.config(text="🎙  Record")
        self.status.set(text)

    # ------------------------------------------------------------- actions
    def open_file(self):
        p = filedialog.askopenfilename(filetypes=[("Audio", "*.wav *.flac"), ("All files", "*.*")])
        if p:
            self.analyse(p)

    def analyse(self, path):
        def work():
            try:
                self.q.put(("status", f"Extracting features: {os.path.basename(path)} ..."))
                prob = self._score(path)
                y = self._load_plot_audio(path)
                self.q.put(("single", path, prob, y))
                self.q.put(("done", "Analysis complete."))
            except Exception as e:
                self.q.put(("error", str(e)))
        self._run(work)

    def record(self):
        if not HAS_AUDIO:
            messagebox.showinfo("Missing package", "Recording needs:  pip install sounddevice")
            return
        secs = self.rec_secs.get()

        def work():
            try:
                self.q.put(("status", f"Recording {secs}s... speak now"))
                # record at the mic's native rate (like a phone / Voice Recorder file); the
                # feature code then resamples to 16 kHz exactly as it does for aa.wav etc.
                dev_sr = int(sd.query_devices(kind="input")["default_samplerate"])
                data = sd.rec(int(secs * dev_sr), samplerate=dev_sr, channels=1, dtype="float32")
                sd.wait()
                path = os.path.join(tempfile.gettempdir(), f"recording_{int(np.random.rand() * 1e8)}.wav")
                sf.write(path, data, dev_sr)
                self.q.put(("status", "Analysing recording..."))
                prob = self._score(path)
                y = self._load_plot_audio(path)
                self.q.put(("single", path, prob, y))
                self.q.put(("done", "Recording analysed."))
            except Exception as e:
                self.q.put(("error", str(e)))
        self.btn_rec.config(text="🔴 Recording...")
        self._run(work)

    def open_folder(self):
        d = filedialog.askdirectory()
        if not d:
            return
        files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(AUDIO_EXT))
        if not files:
            messagebox.showinfo("No audio", "No .wav / .flac files found in that folder.")
            return
        self.tree.delete(*self.tree.get_children())
        self.results.clear()

        def work():
            n = len(files)
            for i, p in enumerate(files, 1):
                try:
                    self.q.put(("row", p, self._score(p), i, n))
                except Exception:
                    self.q.put(("row", p, float("nan"), i, n))
            self.q.put(("done", f"Batch finished: {n} files."))
        self._run(work)

    def _on_row(self, _event):
        sel = self.tree.selection()
        if not sel or sel[0] not in self.results:
            return
        path, prob = self.results[sel[0]]
        if np.isnan(prob):
            return

        def work():
            try:
                y = self._load_plot_audio(path)
                self.q.put(("show", path, prob, y))
                self.q.put(("done", "Loaded."))
            except Exception as e:
                self.q.put(("error", str(e)))
        self._run(work)

    # ------------------------------------------------------------- display
    def _add_row(self, path, prob):
        if np.isnan(prob):
            iid = self.tree.insert("", "end", values=(path, "ERROR", "-"))
        else:
            text, _ = self._verdict(prob)
            tag = "spoof" if prob >= self.threshold.get() else "genuine"
            iid = self.tree.insert("", "end", values=(path, text, f"{prob * 100:.2f}%"), tags=(tag,))
        self.results[iid] = (path, prob)
        self.tree.see(iid)

    def _show(self, path, prob, y, add_row):
        self.cur_path, self.cur_prob, self.cur_audio = path, prob, y
        self._refresh_result()
        self._draw_gauge()
        if add_row:
            self._add_row(path, prob)
        self._style_axes()
        t = np.arange(len(y)) / SR
        self.ax_w.plot(t, y, color="#6ea8fe", linewidth=0.6)
        self.ax_w.set_xlim(0, t[-1] if len(t) else 1)
        S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=512, hop_length=160)), ref=np.max)
        self.ax_s.imshow(S, origin="lower", aspect="auto", cmap="magma",
                         extent=[0, len(y) / SR, 0, SR / 2000])
        self.ax_s.set_ylabel("kHz", color=MUTED, fontsize=8)
        self.ax_s.set_xlabel("seconds", color=MUTED, fontsize=8)
        self.canvas.draw_idle()

    # --------------------------------------------------------------- audio
    def play(self):
        if not HAS_AUDIO:
            messagebox.showinfo("Missing package", "Playback needs:  pip install sounddevice")
            return
        if self.cur_audio is not None:
            sd.stop()
            sd.play(self.cur_audio, SR)

    def stop(self):
        if HAS_AUDIO:
            sd.stop()

    # -------------------------------------------------------------- export
    def export_csv(self):
        if not self.results:
            messagebox.showinfo("Nothing to export", "Analyse some files first.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not p:
            return
        thr = self.threshold.get()
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "spoof_probability", "threshold", "verdict"])
            for path, prob in self.results.values():
                v = "ERROR" if np.isnan(prob) else ("SPOOF" if prob >= thr else "GENUINE")
                w.writerow([path, f"{prob:.4f}", f"{thr:.3f}", v])
        self.status.set(f"Exported {len(self.results)} rows to {p}")


if __name__ == "__main__":
    root = tk.Tk()
    try:
        app = SpoofApp(root)
    except FileNotFoundError as e:
        messagebox.showerror("Missing model files", f"{e}\n\nRun train_model.py first.")
        raise SystemExit(1)
    root.mainloop()