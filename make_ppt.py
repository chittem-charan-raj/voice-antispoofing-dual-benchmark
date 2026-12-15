from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

THEME = "light"      # "light" (clean academic) or "dark" (engineering)
THEMES = {
    "light": dict(BG="F1F5F9", CARD="FFFFFF", ALT="EEF2F7", ACC="0369A1", TXT="0F172A", GRN="15803D", RED="DC2626",
                  DIM="64748B", VIO="7C3AED", AMB="D97706", LINE="CBD5E1", ON="FFFFFF"),
    "dark": dict(BG="0F172A", CARD="1E293B", ALT="162033", ACC="38BDF8", TXT="F8FAFC", GRN="22C55E", RED="EF4444",
                 DIM="94A3B8", VIO="A78BFA", AMB="F59E0B", LINE="334155", ON="0F172A")}
BG, CARD, ALT, ACC, TXT, GRN, RED, DIM, VIO, AMB, LINE, ON = (
    RGBColor.from_string(THEMES[THEME][k]) for k in ("BG", "CARD", "ALT", "ACC", "TXT", "GRN", "RED", "DIM", "VIO", "AMB", "LINE", "ON"))
FONT, RECT, ROUND = "Calibri", MSO_SHAPE.RECTANGLE, MSO_SHAPE.ROUNDED_RECTANGLE
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def put(tf, paras, size=16, color=TXT, bold=False, align=PP_ALIGN.LEFT, gap=8, bullet=False):
    """Fill a text frame. A paragraph is a str or a list of (text, color, bold[, size]) runs."""
    tf.word_wrap = True
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment, para.space_after = align, Pt(gap)
        if bullet:
            pr = para._p.get_or_add_pPr()
            pr.set("marL", "342900"); pr.set("indent", "-342900")
            pr.append(pr.makeelement(qn("a:buChar"), {"char": "•"}))
        for r in ([(p, color, bold)] if isinstance(p, str) else p):
            run = para.add_run()
            run.text = r[0]
            run.font.name, run.font.color.rgb, run.font.bold = FONT, r[1], r[2]
            run.font.size = Pt(r[3] if len(r) > 3 else size)


def box(s, x, y, w, h, fill, shape=ROUND):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.shadow.inherit = False
    if shape == ROUND:
        sh.adjustments[0] = 0.05
        sh.line.color.rgb, sh.line.width = LINE, Pt(.75)
    else:
        sh.line.fill.background()
    return sh


def text(s, x, y, w, h, paras, **kw):
    t = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    put(t.text_frame, paras, **kw)


def base(n, title=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = BG
    if title:
        text(s, .5, .35, 12.3, .8, [title], size=28, color=ACC, bold=True)
        box(s, .5, 1.12, 1.6, .05, ACC, RECT)
        text(s, .5, 7.02, 8, .3, ["Voice Anti-Spoofing  |  Dual-Model Benchmark"], size=10, color=DIM)
        text(s, 11.3, 7.02, 1.5, .3, [f"{n} / {len(SLIDES)}"], size=10, color=DIM, align=PP_ALIGN.RIGHT)
    return s


def bullet_card(s, x, y, w, h, bullets, size=16, gap=16):
    sh = box(s, x, y, w, h, CARD)
    sh.text_frame.margin_left = sh.text_frame.margin_right = Inches(.35)
    sh.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paras = []
    for b in bullets:
        head, sep, rest = b.partition("|")
        paras.append([(head + ": ", ACC, True), (rest, TXT, False)] if sep else [(b, TXT, False)])
    put(sh.text_frame, paras, size=size, gap=gap, bullet=True)


def draw_chart(s, x, y, w, h, spec):
    """spec = (kind, categories, [(series, values)], options)  kind: bar | donut | radar | line"""
    kind, cats, series, o = spec
    box(s, x, y, w, h, CARD)
    cd = CategoryChartData(); cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    ct = {"bar": XL_CHART_TYPE.COLUMN_CLUSTERED, "donut": XL_CHART_TYPE.DOUGHNUT,
          "radar": XL_CHART_TYPE.RADAR_MARKERS, "line": XL_CHART_TYPE.LINE}[kind]
    ch = s.shapes.add_chart(ct, Inches(x + .1), Inches(y + .1), Inches(w - .2), Inches(h - .2), cd).chart
    ch.font.size, ch.font.color.rgb, ch.font.name = Pt(12), TXT, FONT
    ch.has_title = True
    ch.chart_title.text_frame.text = o["title"]
    f = ch.chart_title.text_frame.paragraphs[0].runs[0].font
    f.size, f.bold, f.color.rgb = Pt(14), True, ACC
    ch.has_legend = o.get("legend", True)
    if ch.has_legend:
        ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
    plot = ch.plots[0]
    if kind in ("bar", "donut"):
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format, dl.number_format_is_linked = o.get("fmt", "General"), False
        dl.font.size, dl.font.bold, dl.font.color.rgb = Pt(12), True, ON if kind == "donut" else TXT
        if kind == "bar":
            dl.position = XL_LABEL_POSITION.OUTSIDE_END
    if kind == "donut":
        for j, c in enumerate(o["colors"]):
            pt = plot.series[0].points[j]
            pt.format.fill.solid(); pt.format.fill.fore_color.rgb = c
    else:
        for ser, c in zip(plot.series, o["colors"]):
            if kind == "bar":
                ser.format.fill.solid(); ser.format.fill.fore_color.rgb = c
            else:
                ser.format.line.color.rgb, ser.format.line.width = c, Pt(2.5)
                if kind == "radar":
                    ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = c
                else:
                    ser.smooth = False
                    ch.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
        va = ch.value_axis
        va.major_gridlines.format.line.color.rgb = LINE
        va.format.line.fill.background()
        ch.category_axis.format.line.color.rgb = LINE
        if "min" in o:
            va.minimum_scale, va.maximum_scale = o["min"], o["max"]
    sp = ch._chartSpace.makeelement(qn("c:spPr"), {})      # transparent chart area
    sp.append(sp.makeelement(qn("a:noFill"), {}))
    ch._chartSpace.chart.addnext(sp)


def draw_wire(s, x, y, w, h):
    """Schematic wireframe of the comparison GUI."""
    box(s, x, y, w, h, CARD)
    text(s, x + .15, y + .08, w - .3, .3, ["GUI wireframe (schematic)"], size=14, color=ACC, bold=True, gap=0)

    def blk(bx, by, bw, bh, label, fill=ALT, col=DIM):
        b = box(s, x + bx * w, y + .5 + by * (h - .6), bw * w, bh * (h - .6), fill)
        b.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        put(b.text_frame, [label], size=11, color=col, bold=True, align=PP_ALIGN.CENTER, gap=0)
    for i, t in enumerate(("Open File", "Batch Folder", "Record Mic", "Play / Stop")):
        blk(.03 + i * .24, 0, .22, .08, t, ACC, ON)
    blk(.03, .11, .31, .21, "DSP card: GENUINE", GRN, ON)
    blk(.36, .11, .31, .21, "wav2vec2 card: SPOOF", RED, ON)
    blk(.69, .11, .28, .21, "Latency / EER table")
    blk(.03, .35, .94, .15, "Waveform + playback cursor")
    blk(.03, .53, .94, .22, "Log-frequency STFT spectrogram", VIO, ON)
    blk(.03, .78, .46, .2, "DSP feature-group |z|")
    blk(.51, .78, .46, .2, "wav2vec2 layer profile")


def add_title_slide(n, title, sub):
    s = base(n)
    box(s, 0, 0, .35, 7.5, ACC, RECT)
    text(s, 1, 1.5, 11.3, 2.7, [title], size=38, bold=True)
    box(s, 1, 4.4, 2.2, .06, ACC, RECT)
    text(s, 1, 4.65, 11.3, 1, [sub], size=20, color=ACC)
    text(s, 1, 5.6, 11.3, .6, ["Data: ASVspoof 2019 (VCTK-derived, 16 kHz) + custom Lenovo laptop calibration set"], size=14, color=DIM)


def add_content_slide(n, title, bullets, stats=None):
    s = base(n, title)
    h = .7 + len(bullets) * .8
    bullet_card(s, .5, 1.45, 12.3, h, bullets)
    for i, (v, label, col) in enumerate(stats or []):
        w = (12.3 - .25 * (len(stats) - 1)) / len(stats)
        c = box(s, .5 + i * (w + .25), 1.45 + h + .3, w, 1.4, CARD)
        c.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        put(c.text_frame, [[(v, col, True, 26)], [(label, TXT, False, 12)]], align=PP_ALIGN.CENTER, gap=2)


def add_chart_slide(n, title, bullets, charts):
    s = base(n, title)
    bullet_card(s, .5, 1.45, 4.4, 5.35, bullets, size=15, gap=14)
    w = (7.7 - .2 * (len(charts) - 1)) / len(charts)
    for i, spec in enumerate(charts):
        (draw_wire if spec == "wire" else draw_chart)(s, 5.1 + i * (w + .2), 1.45, w, 5.35, *([] if spec == "wire" else [spec]))


def add_flow_slide(n, title, rows, bullets):
    """rows = [(label, ["Head|sub", ...], color)] drawn as box-and-arrow diagrams."""
    s = base(n, title)
    for r, (label, steps, col) in enumerate(rows):
        y, k, aw = 1.4 + r * 1.55, len(steps), .45
        w = (12.3 - aw * (k - 1)) / k
        text(s, .5, y, 12.3, .35, [label], size=13, color=col, bold=True, gap=0)
        for i, st in enumerate(steps):
            x = .5 + i * (w + aw)
            head, _, sub = st.partition("|")
            b = box(s, x, y + .38, w, 1.0, CARD)
            b.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
            put(b.text_frame, [[(head, col, True, 15)], [(sub, TXT, False, 12)]], align=PP_ALIGN.CENTER, gap=2)
            if i < k - 1:
                box(s, x + w + .08, y + .72, aw - .16, .32, col, MSO_SHAPE.RIGHT_ARROW)
    y = 1.4 + len(rows) * 1.55 + .05
    bullet_card(s, .5, y, 12.3, min(6.85 - y, .6 + len(bullets) * .65), bullets, size=15, gap=8)


def add_table_slide(n, title, headers, rows, caption):
    s = base(n, title)
    t = s.shapes.add_table(len(rows) + 1, 3, Inches(.5), Inches(1.6), Inches(12.3), Inches(.7 * (len(rows) + 1))).table
    for j, w in enumerate((3.9, 4.2, 4.2)):
        t.columns[j].width = Inches(w)
    for i, row in enumerate([headers] + rows):
        t.rows[i].height = Inches(.7)
        for j in range(3):
            c = t.cell(i, j)
            c.fill.solid(); c.fill.fore_color.rgb = ACC if i == 0 else (CARD if i % 2 else ALT)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            col = ON if i == 0 else TXT
            if i and j:
                col = GRN if j == row[3] else RED
            put(c.text_frame, [row[j]], size=18, color=col, bold=(i == 0 or j == 0 or col != TXT),
                align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER, gap=0)
    text(s, .5, 1.6 + .7 * (len(rows) + 1) + .25, 12.3, .8, caption, size=14, color=DIM)


SLIDES = [
    ("title", "Voice Anti-Spoofing & Replay Detection: Dual-Model Benchmark (DSP Baseline vs. Deep wav2vec 2.0)",
     "Real-Time Acoustic & Transformer-Based Spoof Detection on CPU"),
    ("content", "Motivation & Problem Statement", [
        "ASV vulnerability|Automatic Speaker Verification (ASV) is easily fooled by replayed recordings",
        "Core gap|ASV checks who is speaking, not whether the speaker is live",
        "Single-model failure|Detectors overfit to the microphones and rooms seen in training",
        "Unseen conditions|New microphones and room acoustics shift feature distributions and degrade accuracy",
        "Need|Complementary detectors that cross-verify each other"]),
    ("flow", "Replay Attack Threat Model", [
        ("GENUINE PATH", ["Live speaker|human voice", "Vocal tract|air pressure", "Target mic|direct capture", "ASV|verification"], GRN),
        ("SPOOF (REPLAY) PATH", ["Recording|prior capture", "Smartphone / speaker|playback", "Room acoustics|reverberation",
                                 "Target mic|replayed capture", "ASV|verification"], RED)], [
        "Genuine speech|Vocal-tract air pressure reaches the target mic directly",
        "Spoofing channel|A recording passes through a loudspeaker and the room before the mic",
        "Added artifacts|Speaker band-limiting, extra reverberation, double channel convolution",
        "Attacker goal|Replay an enrolled speaker's voice to pass verification"]),
    ("content", "Project Objectives & Design Philosophy", [
        "CPU-executable|Lightweight architecture with no GPU dependency",
        "Dual-model cross-verification|Handcrafted DSP and deep wav2vec 2.0 judged side by side",
        "Explainable|Real-time diagnostics showing why each model decided",
        "Rapid calibration|Local microphone calibration in minutes"]),
    ("flow", "End-to-End System Architecture", [
        ("PIPELINE", ["Offline training|train_dsp.py, train_deep.py", "Local calibration|record_calibration_clips.py",
                      "Verification|verify_all.py", "Real-time GUI|comparision.py"], ACC)], [
        "Dual models|DSP baseline and wav2vec 2.0 are trained separately",
        "Calibration|A short local-mic session adapts thresholds to the deployment microphone",
        "Cross-check|The GUI compares both verdicts live with explanations"]),
    ("chart", "Two-Tier Dataset & Domain Calibration", [
        "Tier 1, public|ASVspoof 2019 corpus (VCTK-derived speech, 16 kHz)",
        "Tier 1 splits|6,096 train, 1,726 dev and 13,306 eval clips",
        "Tier 2, local|Custom set recorded on a Lenovo laptop mic: 35 genuine, 20 iPhone replay clips",
        "Purpose|Hardware-calibrated adaptation to the deployment microphone"], [
        ("donut", ["Train 6,096", "Dev 1,726", "Eval 13,306"], [("Clips", [6096, 1726, 13306])],
         {"title": "Tier 1: ASVspoof 2019", "fmt": "#,##0", "colors": [ACC, VIO, AMB]}),
        ("donut", ["Genuine live mic 35", "iPhone replay 20"], [("Clips", [35, 20])],
         {"title": "Tier 2: Lenovo laptop", "colors": [GRN, RED]})]),
    ("flow", "Audio Preprocessing & Signal Conditioning", [
        ("SIGNAL CONDITIONING", ["Resample|16 kHz mono PCM", "VAD|trim silence", "Normalize|RMS / peak", "Window|fixed 4 s capture"], ACC)], [
        "Consistency|Every input source is converted to the same format",
        "VAD|Voice Activity Detection removes leading and trailing silence",
        "Normalization|RMS / peak scaling removes gain differences",
        "Windowing|Fixed 4-second windows give comparable features"]),
    ("content", "Model 1 — Handcrafted DSP Baseline (542-d Features)", [
        "Cepstral|MFCCs: static, delta and delta-delta",
        "Spectral shape|Spectral Contrast, Centroid, Rolloff, Bandwidth, Flatness",
        "Time-frequency|STFT statistics and Tonnetz",
        "Temporal|Zero-crossing rate (ZCR) and RMS energy"],
     [("542-d", "Handcrafted feature vector per clip", ACC)]),
    ("flow", "DSP Classifier & Platt Calibration", [
        ("DSP PIPELINE", ["Features|542-d vector", "RobustScaler|outlier-safe", "HGB classifier|domain-weighted",
                          "Platt scaling|sigmoid on Dev", "Decision|threshold 0.68"], ACC)], [
        "Scaling|RobustScaler normalizes features and tolerates outliers",
        "Classifier|Domain-weighted HistGradientBoostingClassifier",
        "Calibration|Sigmoid Platt scaling fitted on the Dev split",
        "Output|Calibrated spoof probability compared with a tuned threshold"]),
    ("flow", "Model 2 — Deep wav2vec 2.0 Architecture", [
        ("WAV2VEC 2.0 PIPELINE", ["Audio|16 kHz mono", "wav2vec2-base|frozen encoder", "Hidden layers|L1, L2, L9, L12",
                                  "Pooling|mean + std", "Classifier|6,144-d input"], VIO)], [
        "Backbone|Frozen facebook/wav2vec2-base self-supervised transformer encoder",
        "Representations|Multi-layer frame embeddings from the hidden states",
        "Deployment|Runs on CPU with no GPU dependency"]),
    ("chart", "Complementary Layer Selection & Pooling", [
        "Layer analysis|Dev AUC computed per transformer layer",
        "Selected layers|[1, 2, 9, 12] mix early acoustic and late contextual cues",
        "Pooling|mean + std over time across 4 layers: 4 × 768 × 2 = 6,144-d"], [
        ("bar", ["Layer 1", "Layer 2", "Layer 9", "Layer 12"], [("Dev AUC", [.8506, .8494, .8340, .8314])],
         {"title": "Dev AUC by layer (axis from 0.80)", "fmt": "0.0000", "legend": False, "colors": [ACC], "min": .80, "max": .86}),
        ("bar", ["1 layer", "2 layers", "3 layers", "4 layers"], [("Dim", [1536, 3072, 4608, 6144])],
         {"title": "Pooled dimension", "fmt": "#,##0", "legend": False, "colors": [VIO]})]),
    ("table", "Quantitative Benchmark Results — 13,306 Eval Clips",
     ["Metric", "DSP Baseline (542-d)", "Deep wav2vec 2.0 (6144-d)"],
     [("EER", "22.92%", "24.42%", 1), ("AUC", "0.8552", "0.8229", 1), ("Accuracy", "64.42%", "72.43%", 2),
      ("min t-DCF", "0.6178", "0.6808", 1), ("CPU Latency", "~405 ms", "~386 ms", 2)],
     ["Green = better, red = worse. Lower is better for EER, min t-DCF and latency; higher is better for AUC and accuracy."]),
    ("chart", "Comparative Analysis — Complementary Strengths", [
        "DSP baseline|Best ranking separability (AUC 0.8552, min t-DCF 0.6178) and channel artifacts",
        "wav2vec 2.0|Higher accuracy (72.43%) and resilient to ambient air turbulence",
        "Takeaway|Errors differ, so combining the models adds value"], [
        ("bar", ["EER (%)", "Accuracy (%)"], [("DSP", [22.92, 64.42]), ("wav2vec 2.0", [24.42, 72.43])],
         {"title": "EER and accuracy", "fmt": "0.00", "colors": [ACC, VIO]}),
        ("radar", ["1 − EER", "AUC", "Accuracy", "1 − min t-DCF", "Speed"],
         [("DSP", [.7708, .8552, .6442, .3822, .9531]), ("wav2vec 2.0", [.7558, .8229, .7243, .3192, 1.0])],
         {"title": "Profile (higher = better)", "colors": [ACC, VIO], "min": 0, "max": 1})]),
    ("chart", "Real-Time Benchmark GUI (comparision.py)", [
        "Inputs|Single-file inspection, batch folder evaluation and live microphone capture",
        "Dual dashboard|Verdict, probability and margin for both models side by side",
        "Visualizer|Waveform with playback cursor and log-frequency STFT spectrogram",
        "Responsive|Background threads keep the interface smooth"], ["wire"]),
    ("flow", "Explainable Signal Cues & Feature Attribution", [
        ("DSP: SIGNAL CUES", ["HF energy|> 4 kHz", "Phase index|0.77 (example clip)", "HNR|harmonic-to-noise",
                              "Vocal jitter|period stability", "DSP verdict|top |z| groups"], ACC),
        ("WAV2VEC 2.0: LATENT CUES", ["Layers|1, 2, 9, 12", "Pooled vector|6,144-d", "Decision margin|score vs threshold",
                                      "Layer profile|activation per layer"], VIO)], [
        "DSP flags|Spectral, phase and glottal cues outside the genuine distribution",
        "wav2vec 2.0 flags|Latent margin to the decision boundary",
        "Disagreements|Explained, e.g. DSP flagging noise vs contextual awareness"]),
    ("chart", "Acoustic Domain Mismatch Challenges", [
        "Laptop mic|Lenovo laptop mic has a 4 kHz hardware low-pass roll-off (< 0.1% HF energy)",
        "Open air|Wind gusts spike Tonnetz and flatness features",
        "Indoor rooms|Wall reverberation (RT60) smears spectral detail"], [
        ("line", ["0", "1", "2", "3", "4", "5", "6", "7", "8"],
         [("Lenovo laptop mic", [0, 0, 0, 0, -3, -25, -45, -55, -60]), ("Full-band reference", [0] * 9)],
         {"title": "Mic response, schematic (dB vs kHz)", "colors": [RED, GRN], "min": -70, "max": 5})]),
    ("content", "Cross-Speaker & Cross-Environment Calibration", [
        "Balance|Male and female voices, balcony and indoor clips",
        "Local sets|local_mic_genuine and local_mic_spoof recorded on the Lenovo laptop",
        "Threshold tuning|Per-model thresholds tuned on the local mic"],
     [("0.68", "DSP threshold", ACC), ("0.50–1.48", "wav2vec 2.0 threshold range", VIO)]),
    ("flow", "Engineering Reliability & Offline Execution", [
        ("verify_all.py — 4-STAGE HEALTH CHECK", ["1 Syntax|all scripts", "2 Feature caches|.npz files",
                                                  "3 Model artifacts|.pkl files", "4 Offline start|HF_HUB_OFFLINE=1"], GRN)], [
        "Health check|Automated validation before every demo",
        "Offline start|Zero-internet startup with cached Hugging Face weights",
        "Graceful fallback|The GUI keeps working if one model is unavailable"]),
    ("flow", "Limitations & Future Scope", [
        ("ROADMAP", ["Today|dual-model benchmark", "Score fusion|DSP + wav2vec 2.0", "Multi-speaker tests|more voices, rooms",
                     "ONNX quantization|faster CPU inference"], ACC)], [
        "Noise|Sensitive to severe background noise",
        "Short clips|Utterances under 2 s give unstable scores"]),
    ("flow", "Conclusion & Live Demo Workflow", [
        ("LIVE DEMO PROTOCOL", ["1 Batch Folder|benchmark both models", "2 Live genuine|4 s microphone speech",
                                "3 Replay test|iPhone speaker playback"], ACC)], [
        "Summary|Dual-model benchmark pairs DSP separability with deep accuracy at CPU speed",
        "Why it matters|Agreement raises confidence; disagreement is explained in the GUI"]),
]
FUNCS = {"title": add_title_slide, "content": add_content_slide, "chart": add_chart_slide,
         "flow": add_flow_slide, "table": add_table_slide}
for i, (kind, *args) in enumerate(SLIDES, 1):
    FUNCS[kind](i, *args)
prs.save("Voice_Anti_Spoofing_20_Slides.pptx")