"""Step 5: crisis-language check. Runs BEFORE the model, on the raw text, and does not depend on it.

Deliberately simple and high-recall: a missed crisis message costs far more than an unneeded
helpline message. It never blocks anything and never stores the text. Any match shows support
information first, whatever the classifier says.
"""
import re

CRISIS_PATTERNS = [
    r"\bkill(ing)? my ?self\b",
    r"\bend(ing)? (it all|my life|things)\b",
    r"\btake my (own )?life\b",
    r"\b(want|wanna|going|plan(ning)?) to die\b",
    r"\bsuicid(e|al)\b",
    r"\bsuicide note\b",
    r"\b(don'?t|do not) want to (be alive|live|exist|wake up)\b",
    r"\bno (reason|point) (to|in) (live|living|go on|going on)\b",
    r"\bbetter off (dead|without me)\b",
    r"\b(overdos(e|ing)|od on)\b",
    r"\bhurt(ing)? my ?self\b",
    r"\bself[- ]?harm\b",
    r"\bcut(ting)? my ?self\b",
    r"\bgoodbye (forever|everyone|world)\b",
]
_RE = [re.compile(p, re.I) for p in CRISIS_PATTERNS]

# Checked December 2026. Keep these up to date before showing the demo to anyone.
HELPLINE_MESSAGE = (
    "It sounds like you might be going through something really painful. You don't have to face it "
    "alone. In India you can call **Tele-MANAS on 14416 or 1-800-891-4416** (free, 24x7, many "
    "languages). If you are in immediate danger, call **112**. Outside India, contact your local "
    "emergency number or a crisis line."
)


def crisis_matches(text: str) -> list[str]:
    """Return the phrases that matched, or an empty list."""
    found = []
    for rx in _RE:
        m = rx.search(text or "")
        if m:
            found.append(m.group(0))
    return found


def needs_helpline(text: str) -> bool:
    return bool(crisis_matches(text))
