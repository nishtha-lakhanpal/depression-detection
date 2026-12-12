# Ethics and limits

**What the model measures.** Whether a post's language resembles posts in r/depression more than
posts in other mental-health communities. That is a proxy. Posting in r/depression is not a
diagnosis, and most people with depression never post there.

**What it must not be used for.** Diagnosing anyone, screening people without their knowledge,
or any automatic action (bans, alerts to employers, insurers or schools). Its F1 on the hard test is
about 0.8, so roughly one in five decisions is wrong.

**Data.** Reddit Mental Health Dataset (Low et al., 2020), public domain, collected from public
posts. Usernames are used only to keep each person's posts in a single split, and are never shown
or published. No post text is reproduced in this repo except short excerpts in local reports.

**Safety in the demo.**
- A rule-based crisis check runs on the raw text *before* the model, and does not depend on it.
  Any match shows helpline information (Tele-MANAS 14416 / 1-800-891-4416, emergency 112) first.
  It is tuned to catch too much rather than too little.
- Flagged posts are described as "would go to a trained person for review", never an automatic action.
- Nothing typed into the demo is stored or sent anywhere; the model runs locally.
- The demo states that it is a research tool, not a diagnosis, on every page.

**Known biases.**
- Reddit users skew young, male, English-speaking and Western; the model will be less accurate for
  other groups, including Indian English and code-mixed text.
- Posts are from 2018-2020; language drifts.
- Masking "depress*" and "suicid*" leaves traces (for example "my is" from "my depression is"),
  so the masked scores are a slight overestimate.

**Helplines** were checked in December 2026. Re-check them before showing the demo to anyone.
