from __future__ import annotations

import streamlit as st

THEME_CSS = """
<style>
:root {
  --paper: #F6F0E6;
  --paper-deep: #EEE4D5;
  --card: #FFFBF4;
  --ink: #26221E;
  --muted: #6F6458;
  --line: #DED3C4;
  --clay: #B85C38;
  --clay-dark: #8E3F21;
  --clay-soft: #F2DDD1;
  --sage: #5E715C;
  --gold: #C89B3C;
  --shadow: 0 12px 34px rgba(49, 38, 28, 0.07);
}

html, body, [class*="css"] {
  color: var(--ink);
}

.stApp {
  background:
    radial-gradient(circle at 88% 4%, rgba(184, 92, 56, 0.10), transparent 26rem),
    radial-gradient(circle at 4% 96%, rgba(94, 113, 92, 0.10), transparent 28rem),
    var(--paper);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}

[data-testid="stAppViewContainer"] {
  background: transparent;
}

[data-testid="stHeader"] {
  background: transparent;
}

.block-container {
  max-width: 1180px;
  padding-top: 2.2rem;
  padding-bottom: 3.5rem;
}

h1, h2, h3, h4 {
  font-family: Georgia, "Times New Roman", serif;
  color: var(--ink);
  letter-spacing: -0.02em;
}

p, li, label, span, div {
  color: var(--ink);
}

[data-testid="stSidebar"] {
  background: var(--paper-deep);
  border-right: 1px solid var(--line);
}

[data-testid="stSidebar"] .block-container {
  padding-top: 1.4rem;
}

.sidebar-brand {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 1.55rem;
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.05;
  margin-bottom: 0.25rem;
}

.sidebar-brand span {
  color: var(--clay);
}

.sidebar-kicker {
  color: var(--muted);
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  margin-bottom: 1.25rem;
}

.sidebar-heading {
  color: var(--muted);
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.13em;
  text-transform: uppercase;
  margin: 1.2rem 0 0.55rem;
}

.sidebar-rule {
  border-top: 1px solid var(--line);
  margin: 1rem 0 0.8rem;
}

.status-list {
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
}

.status-row {
  align-items: flex-start;
  display: flex;
  gap: 0.55rem;
}

.status-dot {
  border-radius: 50%;
  flex: 0 0 auto;
  height: 0.55rem;
  margin-top: 0.32rem;
  width: 0.55rem;
}

.status-dot.ready {
  background: var(--sage);
  box-shadow: 0 0 0 3px rgba(94, 113, 92, 0.14);
}

.status-dot.missing {
  background: #A89B8B;
  box-shadow: 0 0 0 3px rgba(168, 155, 139, 0.15);
}

.status-label {
  font-size: 0.84rem;
  font-weight: 650;
  line-height: 1.25;
}

.status-detail {
  color: var(--muted);
  font-size: 0.68rem;
  line-height: 1.3;
  overflow-wrap: anywhere;
}

.hero {
  animation: rise 420ms ease-out both;
  border-bottom: 1px solid var(--line);
  margin-bottom: 1.8rem;
  padding-bottom: 1.5rem;
}

.eyebrow {
  color: var(--clay-dark);
  font-size: 0.7rem;
  font-weight: 800;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  margin-bottom: 0.55rem;
}

.hero h1 {
  font-size: clamp(2.4rem, 5vw, 4.4rem);
  line-height: 0.98;
  margin: 0 0 0.7rem;
  max-width: 14ch;
}

.hero h1 span {
  color: var(--clay);
  font-style: italic;
}

.hero p {
  color: var(--muted);
  font-size: 1.02rem;
  line-height: 1.55;
  margin: 0;
  max-width: 68ch;
}

.card {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 18px;
  box-shadow: var(--shadow);
  padding: 1.15rem 1.25rem;
}

.section-heading {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 1.35rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  margin: 0.2rem 0 0.7rem;
}

.section-copy {
  color: var(--muted);
  font-size: 0.9rem;
  line-height: 1.5;
  margin-bottom: 0.9rem;
}

.metric-grid {
  display: grid;
  gap: 0.9rem;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  margin-bottom: 1.25rem;
}

.metric-card {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 16px;
  box-shadow: var(--shadow);
  padding: 1rem 1.1rem;
}

.metric-label {
  color: var(--muted);
  font-size: 0.66rem;
  font-weight: 800;
  letter-spacing: 0.13em;
  text-transform: uppercase;
  margin-bottom: 0.35rem;
}

.metric-value {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 2rem;
  font-weight: 700;
  letter-spacing: -0.04em;
  line-height: 1;
}

.metric-note {
  color: var(--muted);
  font-size: 0.76rem;
  line-height: 1.35;
  margin-top: 0.35rem;
}

.chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  margin: 0.25rem 0 0.85rem;
}

.chip {
  background: var(--clay-soft);
  border: 1px solid rgba(184, 92, 56, 0.25);
  border-radius: 999px;
  color: var(--clay-dark);
  display: inline-block;
  font-size: 0.78rem;
  font-weight: 750;
  letter-spacing: 0.01em;
  padding: 0.3rem 0.72rem;
}

.chip.ghost {
  background: transparent;
  border-color: var(--line);
  color: var(--muted);
}

.chip.anger { background: rgba(194, 75, 58, 0.12); border-color: rgba(194, 75, 58, 0.28); color: #8E2F22; }
.chip.disgust { background: rgba(124, 140, 74, 0.14); border-color: rgba(124, 140, 74, 0.30); color: #55632E; }
.chip.fear { background: rgba(122, 92, 153, 0.12); border-color: rgba(122, 92, 153, 0.28); color: #5B4278; }
.chip.joy { background: rgba(214, 154, 45, 0.15); border-color: rgba(214, 154, 45, 0.32); color: #8A5E0D; }
.chip.sadness { background: rgba(78, 121, 167, 0.12); border-color: rgba(78, 121, 167, 0.28); color: #355B85; }
.chip.surprise { background: rgba(195, 107, 155, 0.12); border-color: rgba(195, 107, 155, 0.28); color: #8B3E69; }
.chip.neutral { background: rgba(138, 129, 118, 0.13); border-color: rgba(138, 129, 118, 0.28); color: #665D53; }

.result-panel {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 18px;
  box-shadow: var(--shadow);
  margin-top: 1.2rem;
  padding: 1.2rem 1.3rem;
}

.result-kicker {
  color: var(--muted);
  font-size: 0.66rem;
  font-weight: 800;
  letter-spacing: 0.13em;
  text-transform: uppercase;
  margin-bottom: 0.3rem;
}

.prob-row {
  border-bottom: 1px solid rgba(222, 211, 196, 0.75);
  padding: 0.6rem 0;
}

.prob-row:last-child {
  border-bottom: 0;
}

.prob-meta {
  align-items: baseline;
  display: flex;
  justify-content: space-between;
  margin-bottom: 0.35rem;
}

.prob-label {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 0.98rem;
  font-weight: 700;
}

.prob-value {
  font-variant-numeric: tabular-nums;
  font-weight: 750;
}

.prob-track {
  background: var(--paper-deep);
  border-radius: 999px;
  height: 0.55rem;
  overflow: visible;
  position: relative;
}

.prob-fill {
  border-radius: 999px;
  height: 100%;
  min-width: 2px;
}

.prob-fill.anger { background: #C24B3A; }
.prob-fill.disgust { background: #7C8C4A; }
.prob-fill.fear { background: #7A5C99; }
.prob-fill.joy { background: #D69A2D; }
.prob-fill.sadness { background: #4E79A7; }
.prob-fill.surprise { background: #C36B9B; }
.prob-fill.neutral { background: #8A8176; }

.threshold-mark {
  background: var(--ink);
  border-radius: 2px;
  height: 0.95rem;
  opacity: 0.8;
  position: absolute;
  top: -0.2rem;
  width: 2px;
}

.prob-threshold {
  color: var(--muted);
  font-size: 0.7rem;
  margin-top: 0.28rem;
}

.processed-box {
  background: #F1E8DB;
  border: 1px solid var(--line);
  border-radius: 12px;
  color: #544A40;
  font-family: "Cascadia Code", Consolas, monospace;
  font-size: 0.82rem;
  line-height: 1.5;
  padding: 0.75rem 0.85rem;
  white-space: pre-wrap;
}

.empty-state {
  background: var(--card);
  border: 1px dashed #C9B9A6;
  border-radius: 18px;
  padding: 1.4rem;
}

.bar-list {
  display: flex;
  flex-direction: column;
  gap: 0.7rem;
  margin-top: 0.8rem;
}

.bar-row {
  align-items: center;
  display: grid;
  gap: 0.8rem;
  grid-template-columns: minmax(150px, 1.1fr) 3fr 4.2rem;
}

.bar-name {
  font-size: 0.84rem;
  font-weight: 650;
}

.bar-track {
  background: var(--paper-deep);
  border-radius: 999px;
  height: 0.62rem;
  overflow: hidden;
}

.bar-fill {
  background: linear-gradient(90deg, var(--clay), #D88B55);
  border-radius: 999px;
  height: 100%;
}

.bar-value {
  font-variant-numeric: tabular-nums;
  font-size: 0.84rem;
  font-weight: 750;
  text-align: right;
}

.small-note {
  color: var(--muted);
  font-size: 0.78rem;
  line-height: 1.45;
}

.artifact-path {
  background: rgba(255, 251, 244, 0.65);
  border: 1px solid var(--line);
  border-radius: 10px;
  color: var(--muted);
  font-family: "Cascadia Code", Consolas, monospace;
  font-size: 0.68rem;
  line-height: 1.35;
  overflow-wrap: anywhere;
  padding: 0.5rem 0.6rem;
}

div.stButton > button {
  border-radius: 10px;
  border: 1px solid var(--line);
  background: var(--card);
  color: var(--ink);
  font-weight: 650;
}

div.stButton > button:hover {
  border-color: var(--clay);
  color: var(--clay-dark);
}

div.stButton > button[kind="primary"] {
  background: var(--clay);
  border-color: var(--clay);
  color: #FFF9F1;
}

div.stButton > button[kind="primary"]:hover {
  background: var(--clay-dark);
  border-color: var(--clay-dark);
  color: #FFF9F1;
}

div.stDownloadButton > button {
  border-radius: 10px;
  border: 1px solid var(--clay);
  background: var(--clay);
  color: #FFF9F1;
  font-weight: 650;
}

div.stDownloadButton > button:hover {
  background: var(--clay-dark);
  border-color: var(--clay-dark);
  color: #FFF9F1;
}

textarea {
  background: var(--card) !important;
  border-radius: 12px !important;
}

[data-testid="stFileUploader"] {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 0.5rem;
}

[data-testid="stDataFrame"] {
  border: 1px solid var(--line);
  border-radius: 12px;
  overflow: hidden;
}

[data-testid="stAlert"] {
  border-radius: 12px;
}

code {
  color: var(--clay-dark);
}

@keyframes rise {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}

@media (max-width: 700px) {
  .bar-row { grid-template-columns: 1fr; gap: 0.25rem; }
  .bar-value { text-align: left; }
  .hero h1 { font-size: 2.5rem; }
}
</style>
"""


def apply_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)
