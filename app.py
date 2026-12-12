"""Step 5: local demo. Run:  python app.py   then open http://127.0.0.1:7860

Needs models/hard_keywords_lr.joblib (made by `python -m src.explain --task hard --mask keywords`).
Nothing typed here is stored or sent anywhere: the model runs on your machine.
"""
import sys
from pathlib import Path

import gradio as gr
import joblib

from src.explain import Explainer  # noqa: F401  (needed to unpickle the bundle)
from src.safety import HELPLINE_MESSAGE, crisis_matches

TASK, MASK = "hard", "keywords"
BUNDLE = Path(__file__).parent / "models" / f"{TASK}_{MASK}_lr.joblib"

DISCLAIMER = (
    "**Research demo, not a diagnosis.** It estimates how much a post's language resembles posts in "
    "r/depression compared with other mental-health communities. It cannot tell whether anyone is "
    "depressed, and it is wrong about 1 in 5 times. Text is not stored."
)


def load():
    if not BUNDLE.exists():
        sys.exit(f"{BUNDLE} not found. Run: python -m src.explain --task {TASK} --mask {MASK}")
    return joblib.load(BUNDLE)


def analyse(text, exp):
    text = (text or "").strip()
    if len(text.split()) < 5:
        return "Please enter at least a few sentences.", "", []
    # 1. Safety check first, independent of the model.
    support = ("### Support\n" + HELPLINE_MESSAGE) if crisis_matches(text) else ""
    # 2. Model
    p = float(exp.prob([text])[0])
    flagged = p >= exp.threshold
    verdict = (f"**{p:.0%}** similarity to r/depression posts "
               f"({'above' if flagged else 'below'} the review threshold of {exp.threshold:.0%}).")
    if flagged:
        verdict += "\n\nIn a real moderation tool this would go to a trained person for review, never an automatic action."
    # 3. Explanation: highlight words in the cleaned text
    contrib = dict(exp.contributions(text, top=30))
    words = {}
    for term, v in contrib.items():
        for w in term.split():
            words[w] = words.get(w, 0.0) + v
    spans = [(w + " ", words.get(w.lower().strip(".,!?;:'\"()"))) for w in text.split()]
    scale = max((abs(v) for v in words.values()), default=1.0) or 1.0
    spans = [(w, None if v is None else round(v / scale, 2)) for w, v in spans]
    return support, verdict, spans


def build_ui(exp):
    with gr.Blocks(title="Depression language detector (research demo)") as demo:
        gr.Markdown("# Depression language detector\n" + DISCLAIMER)
        inp = gr.Textbox(lines=8, label="Post text")
        btn = gr.Button("Analyse")
        support = gr.Markdown()
        verdict = gr.Markdown()
        hl = gr.HighlightedText(label="Words pushing towards (red) or away from (blue) r/depression",
                                color_map=None, show_legend=False)
        btn.click(lambda t: analyse(t, exp), inp, [support, verdict, hl])
    return demo


if __name__ == "__main__":
    build_ui(load()).launch()
