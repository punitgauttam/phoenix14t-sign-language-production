"""Small, scoped CSS additions for a calm research-demo interface."""

APP_CSS = """
<style>
  .stApp { background: #f5f8f7; }
  [data-testid="stHeader"] { background: rgba(245,248,247,.92); }
  .hero { padding: 1.55rem 1.75rem; border: 1px solid #dce8e5; border-radius: 18px;
          background: linear-gradient(120deg,#fff 0%,#edf7f4 100%); margin-bottom: 1rem; }
  .hero-kicker { color:#207a72; text-transform:uppercase; letter-spacing:.12em; font-weight:700; font-size:.75rem; }
  .hero h1 { color:#18373e; margin:.35rem 0 .45rem; font-size:2.1rem; }
  .hero p { color:#536c70; font-size:1rem; margin:0; }
  .workflow { display:flex; align-items:center; justify-content:center; gap:.65rem; flex-wrap:wrap;
              padding:1.15rem; margin:1rem 0 1.4rem; border:1px solid #e0eae7; border-radius:14px; background:#fff; }
  .workflow-step { padding:.65rem .9rem; border-radius:10px; color:#19454a; background:#eaf5f2; font-weight:650; }
  .workflow-arrow { color:#8aa6a2; font-size:1.15rem; }
  .gloss-box { padding:1.2rem 1.3rem; border:1px solid #b8ddd5; border-radius:14px; background:#edf8f5; }
  .gloss-label { color:#207a72; font-size:.75rem; font-weight:750; letter-spacing:.1em; text-transform:uppercase; }
  .gloss-text { margin:.45rem 0 0; color:#18373e; font-family:ui-monospace, SFMono-Regular, Menlo, monospace;
                font-size:1.25rem; line-height:1.75; overflow-wrap:anywhere; }
  .muted { color:#667d80; font-size:.9rem; }
  div[data-testid="stForm"] { border:1px solid #dce8e5; border-radius:14px; background:#fff; padding:1.1rem; }
  @media (max-width: 650px) { .hero h1 { font-size:1.6rem; } .workflow { justify-content:flex-start; } }
</style>
"""
