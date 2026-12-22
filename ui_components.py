"""Premium dark-theme fintech CSS, SVG icons, cards, and Plotly charts."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from constants import CONFUSION_MATRIX, EVALUATION_METRICS

# Clean single-line SVG icons for a crisp, cohesive fintech UI
ICONS = {
    "database": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/></svg>',
    "cpu": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>',
    "target": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "activity": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "shield": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>',
    "user": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>',
    "briefcase": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="7" width="20" height="14" rx="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/></svg>',
    "wallet": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M19 7V4a1 1 0 0 0-1-1H5a2 2 0 0 0 0 4h15a1 1 0 0 1 1 1v4h-3a2 2 0 0 0 0 4h3a1 1 0 0 0 1-1v-2a1 1 0 0 0-1-1"/><path d="M3 5v14a2 2 0 0 0 2 2h15a1 1 0 0 0 1-1v-4"/></svg>',
    "file": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>',
    "check": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    "alert": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>',
    "chart": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    "scale": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/></svg>',
    "spark": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.912 5.813a2 2 0 0 0 1.275 1.275L21 12l-5.813 1.912a2 2 0 0 0-1.275 1.275L12 21l-1.912-5.813a2 2 0 0 0-1.275-1.275L3 12l5.813-1.912a2 2 0 0 0 1.275-1.275L12 3z"/></svg>',
    "arrow_right": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>',
    "info": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
}


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --lv-bg: #080D18;
    --lv-bg-sec: #0D1729;
    --lv-card: #111E33;
    --lv-card-hover: #14243D;
    --lv-border: rgba(155, 170, 192, 0.14);
    --lv-border-strong: rgba(49, 133, 255, 0.36);
    --lv-primary: #3185FF;
    --lv-primary-hover: #4A95FF;
    --lv-cyan: #27C8E8;
    --lv-text: #F5F7FC;
    --lv-muted: #9BAAC0;
    --lv-green: #34D399;
    --lv-green-bg: rgba(16, 185, 129, 0.11);
    --lv-green-border: rgba(52, 211, 153, 0.35);
    --lv-red: #F87171;
    --lv-red-bg: rgba(239, 68, 68, 0.11);
    --lv-red-border: rgba(248, 113, 113, 0.35);
}

html, body, [class*="css"] {
    font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    color: var(--lv-text);
}

/* Remove harsh default Streamlit chrome & apply almost-black canvas */
.stApp {
    background-color: var(--lv-bg);
}

header[data-testid="stHeader"] {
    background-color: rgba(8, 13, 24, 0.85);
    backdrop-filter: blur(8px);
}

.main .block-container {
    max-width: 1200px;
    padding-top: 0.9rem;
    padding-bottom: 2.5rem;
}

/* Slim Top Navigation Bar */
.lv-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: rgba(13, 23, 41, 0.88);
    border: 1px solid rgba(155, 170, 192, 0.14);
    border-radius: 12px;
    padding: 0.65rem 1.15rem;
    margin-bottom: 1.25rem;
    backdrop-filter: blur(10px);
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.25);
}

.lv-topbar-left {
    display: flex;
    align-items: center;
    gap: 0.65rem;
}

.lv-topbar-mark {
    width: 8px;
    height: 8px;
    border-radius: 999px;
    background: linear-gradient(135deg, #3185FF 0%, #27C8E8 100%);
    box-shadow: 0 0 10px rgba(49, 133, 255, 0.75);
    flex-shrink: 0;
}

.lv-topbar-title {
    font-size: 0.94rem;
    font-weight: 600;
    color: var(--lv-text);
    letter-spacing: -0.005em;
}

.lv-topbar-right {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}

.lv-topbar-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(49, 133, 255, 0.11);
    border: 1px solid rgba(49, 133, 255, 0.26);
    color: #93C5FD;
    font-size: 0.74rem;
    font-weight: 500;
    border-radius: 999px;
    padding: 0.22rem 0.7rem;
}

.lv-topbar-chip.live {
    background: rgba(16, 185, 129, 0.10);
    border-color: rgba(52, 211, 153, 0.30);
    color: #6EE7B7;
}

/* Fintech Split Hero Shell */
.lv-hero-shell {
    position: relative;
    background:
        radial-gradient(620px 320px at 84% 48%, rgba(49, 133, 255, 0.18) 0%, rgba(39, 200, 232, 0.06) 45%, transparent 72%),
        radial-gradient(480px 260px at 14% 0%, rgba(49, 133, 255, 0.12) 0%, transparent 65%),
        linear-gradient(160deg, #0D182C 0%, #0A1324 55%, #09101E 100%);
    border: 1px solid rgba(49, 133, 255, 0.24);
    border-radius: 20px;
    padding: 2rem 2.2rem;
    margin-bottom: 1.35rem;
    box-shadow:
        0 18px 44px rgba(0, 0, 0, 0.42),
        inset 0 1px 0 rgba(123, 179, 255, 0.16);
    overflow: hidden;
}

.lv-hero-shell .lv-hero-heading {
    font-size: 2.35rem;
    font-weight: 800;
    line-height: 1.12;
    letter-spacing: -0.028em;
    color: var(--lv-text);
    margin: 0 0 0.75rem 0;
}

.lv-hero-shell .lv-hero-copy {
    font-size: 1.01rem;
    line-height: 1.62;
    color: var(--lv-muted);
    max-width: 470px;
    margin: 0 0 1.35rem 0;
}

.lv-hero-trust {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    margin-top: 1rem;
    font-size: 0.78rem;
    color: #8EA0BC;
}

.lv-hero-trust span {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
}

.lv-hero-trust i {
    display: inline-block;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--lv-cyan);
    font-style: normal;
}

.lv-hero-art-wrap {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 100%;
    padding: 0.15rem 0;
}

.lv-hero-art-wrap img {
    width: 100%;
    max-width: 500px;
    height: auto;
    display: block;
    border-radius: 14px;
}

/* Home 3-card refined KPI glow */
.lv-kpi-glow {
    background:
        radial-gradient(240px 110px at 88% 0%, rgba(49, 133, 255, 0.12) 0%, transparent 70%),
        #111E33;
    border: 1px solid rgba(155, 170, 192, 0.15);
    border-radius: 16px;
    padding: 1.35rem 1.4rem;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.28);
    height: 100%;
    transition: border-color 0.18s ease, transform 0.18s ease;
}

.lv-kpi-glow:hover {
    border-color: rgba(49, 133, 255, 0.42);
    transform: translateY(-2px);
}

.lv-kpi-glow.cyan {
    background:
        radial-gradient(240px 110px at 88% 0%, rgba(39, 200, 232, 0.13) 0%, transparent 70%),
        #111E33;
}

.lv-kpi-glow.green {
    background:
        radial-gradient(240px 110px at 88% 0%, rgba(52, 211, 153, 0.13) 0%, transparent 70%),
        #111E33;
}

.lv-kpi-glow-val {
    font-size: 1.72rem;
    font-weight: 700;
    color: var(--lv-text);
    line-height: 1.18;
    letter-spacing: -0.02em;
    margin: 0.25rem 0 0.28rem 0;
}

.lv-kpi-glow-lbl {
    font-size: 0.84rem;
    font-weight: 500;
    color: var(--lv-muted);
}

/* Make hero-embedded CTA button crisp & properly proportioned */
@media (max-width: 860px) {
    .lv-topbar {
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .lv-hero-shell {
        padding: 1.35rem 1.25rem;
    }
    .lv-hero-shell .lv-hero-heading {
        font-size: 1.75rem;
    }
}

/* Compact Dark Navy Sidebar */
section[data-testid="stSidebar"] {
    background-color: var(--lv-bg-sec);
    border-right: 1px solid var(--lv-border);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem;
    padding-left: 1rem;
    padding-right: 1rem;
}

section[data-testid="stSidebar"] hr {
    border-color: var(--lv-border);
    margin: 0.9rem 0;
}

/* Sidebar radio navigation styled as crisp fintech menu items */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 0.35rem;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent;
    border: 1px solid transparent;
    border-left: 3px solid transparent;
    border-radius: 10px;
    padding: 0.62rem 0.9rem;
    margin: 0;
    transition: background-color 0.16s ease, border-color 0.16s ease;
    cursor: pointer;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(49, 133, 255, 0.10);
    border-color: rgba(49, 133, 255, 0.18);
}

section[data-testid="stSidebar"] div[role="radiogroup"] label[data-baseweb="radio"] > div:first-child {
    display: none;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: rgba(49, 133, 255, 0.16);
    border-color: rgba(49, 133, 255, 0.32);
    border-left: 3px solid var(--lv-primary);
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: var(--lv-text) !important;
    font-weight: 600 !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] p {
    font-size: 0.92rem;
    color: var(--lv-muted);
    margin: 0;
}

.lv-brand {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.25rem 0.15rem 0.1rem 0.15rem;
}

.lv-brand-name {
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--lv-text);
    letter-spacing: -0.01em;
    line-height: 1.2;
}

.lv-brand-tag {
    font-size: 0.72rem;
    color: var(--lv-muted);
    margin-top: 2px;
}

.lv-nav-label {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #6B7C96;
    padding: 0 0.25rem;
    margin-bottom: 0.4rem;
}

.lv-status {
    background: var(--lv-card);
    border: 1px solid var(--lv-border);
    border-radius: 12px;
    padding: 0.8rem 0.9rem;
    font-size: 0.78rem;
    line-height: 1.5;
    color: var(--lv-muted);
}

.lv-status-head {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-weight: 600;
    color: var(--lv-text);
    margin-bottom: 0.25rem;
}

.lv-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}
.lv-dot.ok { background: var(--lv-green); box-shadow: 0 0 8px rgba(52, 211, 153, 0.55); }
.lv-dot.err { background: var(--lv-red); box-shadow: 0 0 8px rgba(248, 113, 113, 0.55); }

/* Hero Welcome Card (clean dark fintech — restrained, no loud rainbow gradients) */
.lv-hero {
    background-color: var(--lv-card);
    border: 1px solid var(--lv-border);
    border-radius: 18px;
    padding: 2rem 2.2rem;
    margin-bottom: 1.35rem;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    position: relative;
    overflow: hidden;
}

.lv-hero::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--lv-primary) 0%, var(--lv-cyan) 100%);
}

.lv-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(49, 133, 255, 0.13);
    border: 1px solid rgba(49, 133, 255, 0.30);
    color: #7BB3FF;
    border-radius: 999px;
    padding: 0.22rem 0.72rem;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 0.9rem;
}

.lv-hero-title {
    font-size: 1.9rem;
    font-weight: 700;
    color: var(--lv-text);
    line-height: 1.22;
    letter-spacing: -0.02em;
    margin: 0 0 0.45rem 0;
}

.lv-hero-sub {
    font-size: 1.02rem;
    font-weight: 500;
    color: var(--lv-cyan);
    margin: 0 0 0.8rem 0;
}

.lv-hero-desc {
    font-size: 0.93rem;
    color: var(--lv-muted);
    line-height: 1.62;
    max-width: 760px;
    margin: 0;
}

/* Metric Cards */
.lv-kpi {
    background-color: var(--lv-card);
    border: 1px solid var(--lv-border);
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.22);
    height: 100%;
    transition: border-color 0.15s ease;
}

.lv-kpi:hover {
    border-color: var(--lv-border-strong);
    transform: translateY(-2px);
}

.lv-kpi-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.65rem;
}

.lv-kpi-label {
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--lv-muted);
}

.lv-icon-badge {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.lv-icon-badge.blue { background: rgba(49, 133, 255, 0.14); color: var(--lv-primary); }
.lv-icon-badge.cyan { background: rgba(39, 200, 232, 0.13); color: var(--lv-cyan); }
.lv-icon-badge.green { background: rgba(52, 211, 153, 0.13); color: var(--lv-green); }
.lv-icon-badge.red { background: rgba(248, 113, 113, 0.13); color: var(--lv-red); }

.lv-kpi-value {
    font-size: 1.56rem;
    font-weight: 700;
    color: var(--lv-text);
    line-height: 1.18;
    letter-spacing: -0.015em;
    margin-bottom: 0.28rem;
}

.lv-kpi-sub {
    font-size: 0.8rem;
    color: var(--lv-muted);
}

/* Page Headers */
.lv-page-head {
    margin-bottom: 1.15rem;
}

.lv-page-head h1 {
    font-size: 1.62rem;
    font-weight: 700;
    color: var(--lv-text);
    letter-spacing: -0.018em;
    margin: 0 0 0.28rem 0;
}

.lv-page-head p {
    font-size: 0.92rem;
    color: var(--lv-muted);
    margin: 0;
}

/* Section Label inside Home / Performance */
.lv-section-label {
    font-size: 0.8rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--lv-cyan);
    margin: 0.8rem 0 0.7rem 0;
}

/* Content Cards */
.lv-card {
    background-color: var(--lv-card);
    border: 1px solid var(--lv-border);
    border-radius: 14px;
    padding: 1.25rem 1.4rem;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.22);
    margin-bottom: 1rem;
    height: 100%;
}

.lv-card-title {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    font-size: 1.01rem;
    font-weight: 600;
    color: var(--lv-text);
    margin: 0 0 0.55rem 0;
}

.lv-card-text {
    font-size: 0.9rem;
    line-height: 1.62;
    color: var(--lv-muted);
    margin: 0;
}

.lv-card-text b, .lv-card-text strong {
    color: var(--lv-text);
    font-weight: 600;
}

.lv-list {
    margin: 0.3rem 0 0 0;
    padding-left: 1.15rem;
    color: var(--lv-muted);
    font-size: 0.89rem;
    line-height: 1.68;
}

.lv-list b, .lv-list strong {
    color: var(--lv-text);
    font-weight: 600;
}

/* 3-Step Visual Process Row */
.lv-steps-row {
    display: grid;
    grid-template-columns: 1fr auto 1fr auto 1fr;
    gap: 0.75rem;
    align-items: center;
    margin-top: 0.3rem;
}

.lv-step-box {
    background-color: var(--lv-card);
    border: 1px solid var(--lv-border);
    border-radius: 14px;
    padding: 1.15rem 1.2rem;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.2);
    transition: border-color 0.16s ease, transform 0.16s ease;
}

.lv-step-box:hover {
    border-color: rgba(49, 133, 255, 0.36);
    transform: translateY(-2px);
}

.lv-step-meta {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.5rem;
}

.lv-step-idx {
    font-size: 0.7rem;
    font-weight: 700;
    color: var(--lv-primary);
    background: rgba(49, 133, 255, 0.14);
    border: 1px solid rgba(49, 133, 255, 0.28);
    border-radius: 999px;
    padding: 0.14rem 0.52rem;
    letter-spacing: 0.04em;
}

.lv-step-title {
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--lv-text);
    margin: 0 0 0.25rem 0;
}

.lv-step-desc {
    font-size: 0.83rem;
    color: var(--lv-muted);
    line-height: 1.5;
    margin: 0;
}

.lv-step-arrow {
    color: var(--lv-cyan);
    opacity: 0.8;
    display: flex;
    align-items: center;
    justify-content: center;
}

@media (max-width: 860px) {
    .lv-steps-row {
        grid-template-columns: 1fr;
    }
    .lv-step-arrow {
        transform: rotate(90deg);
        padding: 0.1rem 0;
    }
    .lv-hero {
        padding: 1.4rem 1.35rem;
    }
    .lv-hero-title {
        font-size: 1.5rem;
    }
}

/* Style Streamlit native bordered containers (used for the 4 clean form section cards) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--lv-card);
    border: 1px solid var(--lv-border) !important;
    border-radius: 16px !important;
    padding: 1.15rem 1.35rem 1.0rem 1.35rem !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
    margin-bottom: 1rem;
}

/* Subtle electric-blue lighting specifically on the homepage hero card */
div[data-testid="stVerticalBlockBorderWrapper"]:has(.lv-hero-art-wrap) {
    background:
        radial-gradient(560px 310px at 82% 48%, rgba(49, 133, 255, 0.18) 0%, rgba(39, 200, 232, 0.06) 46%, transparent 74%),
        radial-gradient(420px 240px at 14% 0%, rgba(49, 133, 255, 0.13) 0%, transparent 65%),
        linear-gradient(160deg, #0E1B31 0%, #0A1426 56%, #091120 100%) !important;
    border: 1px solid rgba(49, 133, 255, 0.28) !important;
    border-radius: 20px !important;
    padding: 1.65rem 2rem !important;
    box-shadow:
        0 18px 42px rgba(0, 0, 0, 0.44),
        inset 0 1px 0 rgba(123, 179, 255, 0.18) !important;
}

/* Keep outer form transparent so each of the 4 section cards stands out cleanly */
div[data-testid="stForm"] {
    background: transparent;
    border: none;
    padding: 0;
    box-shadow: none;
}

/* Section Card Header inside Form */
.lv-form-sec-head {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding-bottom: 0.75rem;
    margin-bottom: 0.85rem;
    border-bottom: 1px solid var(--lv-border);
}

.lv-form-sec-title {
    font-size: 1rem;
    font-weight: 600;
    color: var(--lv-text);
    line-height: 1.25;
}

.lv-form-sec-sub {
    font-size: 0.79rem;
    color: var(--lv-muted);
    margin-top: 2px;
}

/* Field helper hint text rendered neatly beneath inputs */
.lv-field-hint {
    font-size: 0.76rem;
    color: #8294AF;
    margin-top: -0.55rem;
    margin-bottom: 0.65rem;
    line-height: 1.35;
}

/* Crisp dark inputs & selectboxes */
div[data-testid="stWidgetLabel"] p {
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    color: #E2E8F4 !important;
}

div[data-testid="stNumberInput"] input,
div[data-testid="stTextInput"] input {
    background-color: var(--lv-bg-sec) !important;
    color: var(--lv-text) !important;
    border: 1px solid rgba(155, 170, 192, 0.22) !important;
    border-radius: 10px !important;
    font-size: 0.92rem !important;
}

div[data-testid="stNumberInput"] input:focus,
div[data-testid="stTextInput"] input:focus {
    border-color: var(--lv-primary) !important;
    box-shadow: 0 0 0 1px rgba(49, 133, 255, 0.45) !important;
}

div[data-testid="stNumberInput"] button {
    background-color: var(--lv-bg-sec) !important;
    border-color: rgba(155, 170, 192, 0.16) !important;
    color: var(--lv-muted) !important;
}

div[data-testid="stNumberInput"] button:hover {
    background-color: rgba(49, 133, 255, 0.16) !important;
    color: var(--lv-text) !important;
}

div[data-baseweb="select"] > div {
    background-color: var(--lv-bg-sec) !important;
    border: 1px solid rgba(155, 170, 192, 0.22) !important;
    border-radius: 10px !important;
    color: var(--lv-text) !important;
}

div[data-baseweb="select"] > div:focus-within {
    border-color: var(--lv-primary) !important;
    box-shadow: 0 0 0 1px rgba(49, 133, 255, 0.45) !important;
}

/* Primary Electric Blue Buttons */
div.stButton > button[kind="primary"],
div.stFormSubmitButton > button[kind="primary"] {
    background-color: var(--lv-primary) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(123, 179, 255, 0.35) !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 0.96rem !important;
    padding: 0.72rem 1.4rem !important;
    box-shadow: 0 6px 20px rgba(49, 133, 255, 0.28) !important;
    transition: background-color 0.15s ease, transform 0.1s ease !important;
}

div.stButton > button[kind="primary"]:hover,
div.stFormSubmitButton > button[kind="primary"]:hover {
    background-color: var(--lv-primary-hover) !important;
    box-shadow: 0 8px 24px rgba(49, 133, 255, 0.38) !important;
}

/* Secondary Subtle Dark Buttons */
div.stButton > button[kind="secondary"] {
    background-color: var(--lv-card) !important;
    color: var(--lv-text) !important;
    border: 1px solid var(--lv-border) !important;
    border-radius: 10px !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    padding: 0.5rem 0.9rem !important;
    transition: border-color 0.15s ease, background-color 0.15s ease !important;
}

div.stButton > button[kind="secondary"]:hover {
    background-color: var(--lv-card-hover) !important;
    border-color: var(--lv-border-strong) !important;
}

/* Prediction Result Card */
.lv-result-card {
    background-color: var(--lv-card);
    border-radius: 16px;
    padding: 1.55rem 1.7rem;
    border: 1px solid var(--lv-border);
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.32);
    height: 100%;
}

.lv-result-card.approved {
    background: linear-gradient(155deg, rgba(16, 185, 129, 0.13) 0%, #111E33 65%);
    border-color: var(--lv-green-border);
}

.lv-result-card.rejected {
    background: linear-gradient(155deg, rgba(239, 68, 68, 0.12) 0%, #111E33 65%);
    border-color: var(--lv-red-border);
}

.lv-result-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.26rem 0.78rem;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.85rem;
}

.lv-result-pill.approved {
    background: var(--lv-green-bg);
    color: var(--lv-green);
    border: 1px solid var(--lv-green-border);
}

.lv-result-pill.rejected {
    background: var(--lv-red-bg);
    color: var(--lv-red);
    border: 1px solid var(--lv-red-border);
}

.lv-result-heading {
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0 0 0.5rem 0;
    line-height: 1.2;
}

.lv-result-heading.approved { color: var(--lv-green); }
.lv-result-heading.rejected { color: var(--lv-red); }

.lv-result-text {
    font-size: 0.91rem;
    color: var(--lv-muted);
    line-height: 1.6;
    margin: 0 0 1.1rem 0;
}

.lv-result-stats {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.7rem;
}

.lv-mini-stat {
    background: rgba(8, 13, 24, 0.55);
    border: 1px solid var(--lv-border);
    border-radius: 10px;
    padding: 0.72rem 0.85rem;
}

.lv-mini-stat-label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--lv-muted);
    margin-bottom: 0.25rem;
}

.lv-mini-stat-val {
    font-size: 1.12rem;
    font-weight: 700;
    color: var(--lv-text);
}

@media (max-width: 680px) {
    .lv-result-stats {
        grid-template-columns: 1fr;
    }
}

/* Native Streamlit metrics blended cleanly into dark cards */
div[data-testid="stMetric"] {
    background-color: var(--lv-card);
    border: 1px solid var(--lv-border);
    border-radius: 12px;
    padding: 0.85rem 1rem;
}

div[data-testid="stMetricLabel"] p {
    color: var(--lv-muted) !important;
    font-size: 0.78rem !important;
}

div[data-testid="stMetricValue"] {
    color: var(--lv-text) !important;
    font-size: 1.35rem !important;
}

/* Expanders & DataFrames */
div[data-testid="stExpander"] {
    background-color: var(--lv-card);
    border: 1px solid var(--lv-border);
    border-radius: 12px;
}

div[data-testid="stExpander"] summary p {
    color: var(--lv-text) !important;
    font-weight: 500;
}

/* Disclaimer Box */
.lv-disclaimer {
    background-color: var(--lv-bg-sec);
    border: 1px solid var(--lv-border);
    border-left: 3px solid var(--lv-primary);
    border-radius: 12px;
    padding: 0.9rem 1.15rem;
    font-size: 0.83rem;
    color: var(--lv-muted);
    line-height: 1.55;
    margin-top: 1rem;
}

.lv-disclaimer b {
    color: var(--lv-text);
}

/* Plain-English Metric Explanation Grid */
.lv-explain-item {
    background: var(--lv-bg-sec);
    border: 1px solid var(--lv-border);
    border-radius: 10px;
    padding: 0.82rem 0.95rem;
    height: 100%;
}

.lv-explain-head {
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--lv-text);
    margin-bottom: 0.25rem;
}

.lv-explain-head span {
    color: var(--lv-cyan);
}

.lv-explain-body {
    font-size: 0.8rem;
    color: var(--lv-muted);
    line-height: 1.5;
}

/* Subtle Footer */
.lv-footer {
    text-align: center;
    font-size: 0.77rem;
    color: #6B7C96;
    margin-top: 2.2rem;
    padding-top: 1rem;
    border-top: 1px solid var(--lv-border);
}

/* Inline code pills */
code {
    background: rgba(49, 133, 255, 0.12) !important;
    color: #93C5FD !important;
    border-radius: 6px;
    padding: 0.08rem 0.35rem;
    font-size: 0.82em;
}
</style>
"""


def inject_css() -> None:
    """Apply the premium dark fintech stylesheet."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_topbar(model_ready: bool) -> None:
    """Render the slim top navigation bar."""
    status_chip = (
        '<span class="lv-topbar-chip live"><span class="lv-dot ok"></span>Model Active</span>'
        if model_ready
        else '<span class="lv-topbar-chip">Model Unavailable</span>'
    )
    st.markdown(
        f"""
<div class="lv-topbar">
<div class="lv-topbar-left">
<span class="lv-topbar-mark"></span>
<span class="lv-topbar-title">Loan Approval Prediction System</span>
</div>
<div class="lv-topbar-right">
<span class="lv-topbar-chip">LoanPrediction AI</span>
{status_chip}
</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_home_metric_card(
    value: str,
    label: str,
    icon_name: str = "activity",
    tone: str = "blue",
) -> None:
    """Render a refined glowing fintech metric card for the homepage."""
    icon_svg = ICONS.get(icon_name, ICONS["activity"])
    card_cls = tone if tone in {"cyan", "green"} else ""
    badge_cls = tone if tone in {"blue", "cyan", "green"} else "blue"
    st.markdown(
        f"""
<div class="lv-kpi-glow {card_cls}">
<div class="lv-kpi-top" style="margin-bottom:0.55rem;">
<div class="lv-icon-badge {badge_cls}" style="width:40px;height:40px;border-radius:12px;">{icon_svg}</div>
</div>
<div class="lv-kpi-glow-val">{value}</div>
<div class="lv-kpi-glow-lbl">{label}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a clean page title and subtitle."""
    st.markdown(
        f"""
<div class="lv-page-head">
<h1>{title}</h1>
<p>{subtitle}</p>
</div>
""",
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    icon_name: str = "activity",
    tone: str = "blue",
) -> None:
    """Render a dark fintech metric card with a crisp SVG icon badge."""
    icon_svg = ICONS.get(icon_name, ICONS["activity"])
    tone_cls = tone if tone in {"blue", "cyan", "green", "red"} else "blue"
    st.markdown(
        f"""
<div class="lv-kpi">
<div class="lv-kpi-top">
<div class="lv-kpi-label">{label}</div>
<div class="lv-icon-badge {tone_cls}">{icon_svg}</div>
</div>
<div class="lv-kpi-value">{value}</div>
<div class="lv-kpi-sub">{subtitle}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_form_section_header(
    step_label: str,
    title: str,
    subtitle: str,
    icon_name: str,
    tone: str = "blue",
) -> None:
    """Render a sleek header inside a bordered dark form card."""
    icon_svg = ICONS.get(icon_name, ICONS["user"])
    st.markdown(
        f"""
<div class="lv-form-sec-head">
<div class="lv-icon-badge {tone}">{icon_svg}</div>
<div>
<div class="lv-form-sec-title">{step_label} &middot; {title}</div>
<div class="lv-form-sec-sub">{subtitle}</div>
</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_field_hint(text: str) -> None:
    """Render a compact muted helper caption directly beneath an input."""
    st.markdown(f"<div class='lv-field-hint'>{text}</div>", unsafe_allow_html=True)


def build_probability_ring(approval_prob: float, approved: bool) -> go.Figure:
    """Create a sleek dark-mode circular progress ring for approval probability."""
    pct = max(0.0, min(100.0, approval_prob * 100.0))
    rem = 100.0 - pct
    accent = "#34D399" if approved else "#F87171"
    track = "#1C2E4A"

    fig = go.Figure(
        data=[
            go.Pie(
                values=[pct, rem],
                hole=0.78,
                sort=False,
                direction="clockwise",
                rotation=0,
                textinfo="none",
                hovertemplate="%{label}: %{value:.2f}%<extra></extra>",
                labels=["Approval Probability", "Remaining"],
                marker=dict(
                    colors=[accent, track],
                    line=dict(color="#111E33", width=2),
                ),
            )
        ]
    )
    fig.update_layout(
        showlegend=False,
        height=252,
        margin=dict(l=16, r=16, t=22, b=16),
        paper_bgcolor="#111E33",
        plot_bgcolor="#111E33",
        font=dict(family="Inter, Segoe UI, sans-serif"),
        annotations=[
            dict(
                text=(
                    f"<span style='font-size:32px;font-weight:700;color:#F5F7FC;'>{pct:.2f}%</span>"
                    f"<br><span style='font-size:11px;color:#9BAAC0;letter-spacing:0.06em;'>APPROVAL PROB.</span>"
                ),
                x=0.5,
                y=0.5,
                showarrow=False,
                align="center",
            )
        ],
    )
    return fig


def build_confusion_matrix_chart() -> go.Figure:
    """Create a refined dark-mode Confusion Matrix heatmap using actual counts."""
    tn, fp = CONFUSION_MATRIX[0]
    fn, tp = CONFUSION_MATRIX[1]
    total = tn + fp + fn + tp

    z = [[tn, fp], [fn, tp]]
    x_labels = ["Predicted: Rejected (0)", "Predicted: Approved (1)"]
    y_labels = ["Actual: Rejected (0)", "Actual: Approved (1)"]
    tags = [
        ["True Negative (TN)", "False Positive (FP)"],
        ["False Negative (FN)", "True Positive (TP)"],
    ]

    annotations = []
    for r in range(2):
        for c in range(2):
            val = z[r][c]
            pct = (val / total) * 100.0
            annotations.append(
                dict(
                    x=x_labels[c],
                    y=y_labels[r],
                    text=(
                        f"<b>{val:,}</b>"
                        f"<br><span style='font-size:11.5px;color:#DCE6F5;'>{tags[r][c]}</span>"
                        f"<br><span style='font-size:10.5px;color:#9BAAC0;'>{pct:.2f}% of test set</span>"
                    ),
                    showarrow=False,
                    font=dict(color="#F5F7FC", size=16),
                )
            )

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            colorscale=[
                [0.0, "#13233B"],
                [0.3, "#1D3C6A"],
                [0.65, "#2563EB"],
                [1.0, "#3185FF"],
            ],
            showscale=True,
            colorbar=dict(
                tickfont=dict(color="#9BAAC0", size=11),
                outlinecolor="rgba(155,170,192,0.16)",
            ),
            hovertemplate="<b>%{y}</b><br>%{x}<br>Count: %{z:,}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text="Confusion Matrix (Test Set, n = 200,000)",
            font=dict(size=14, color="#F5F7FC"),
            x=0.02,
        ),
        annotations=annotations,
        xaxis=dict(
            side="bottom",
            tickfont=dict(size=11.5, color="#CBD5E1"),
            gridcolor="rgba(155,170,192,0.12)",
        ),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(size=11.5, color="#CBD5E1"),
            gridcolor="rgba(155,170,192,0.12)",
        ),
        height=380,
        margin=dict(l=22, r=20, t=50, b=30),
        paper_bgcolor="#111E33",
        plot_bgcolor="#111E33",
        font=dict(family="Inter, Segoe UI, sans-serif"),
    )
    return fig


def build_metrics_bar_chart() -> go.Figure:
    """Create a dark-mode bar chart for the 6 verified evaluation metrics."""
    names = list(EVALUATION_METRICS.keys())
    values = [EVALUATION_METRICS[k] for k in names]
    colors = ["#3185FF", "#3B93FF", "#27C8E8", "#38BDF8", "#34D399", "#2DD4BF"]

    fig = go.Figure(
        go.Bar(
            x=names,
            y=values,
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.2f}%" for v in values],
            textposition="outside",
            textfont=dict(size=11.5, color="#F5F7FC"),
            hovertemplate="<b>%{x}</b>: %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text="Verified Model Evaluation Metrics (%)",
            font=dict(size=14, color="#F5F7FC"),
            x=0.02,
        ),
        yaxis=dict(
            range=[0, 108],
            title=dict(text="Score (%)", font=dict(color="#9BAAC0", size=12)),
            tickfont=dict(color="#9BAAC0", size=11),
            gridcolor="rgba(155,170,192,0.12)",
            zerolinecolor="rgba(155,170,192,0.18)",
        ),
        xaxis=dict(
            tickfont=dict(size=11.5, color="#CBD5E1"),
            tickangle=-12,
        ),
        height=380,
        margin=dict(l=22, r=20, t=50, b=42),
        paper_bgcolor="#111E33",
        plot_bgcolor="#111E33",
        font=dict(family="Inter, Segoe UI, sans-serif"),
    )
    return fig


def build_feature_importance_chart(importance_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Plot genuine gain-based feature importances extracted live from the saved model."""
    top_df = importance_df.head(top_n).sort_values("Gain", ascending=True)

    fig = go.Figure(
        go.Bar(
            x=top_df["Relative_Importance_Pct"],
            y=top_df["Feature"],
            orientation="h",
            marker=dict(
                color=top_df["Relative_Importance_Pct"],
                colorscale=[[0.0, "#1E4B8F"], [0.55, "#3185FF"], [1.0, "#27C8E8"]],
            ),
            text=[f"{v:.1f}%" for v in top_df["Relative_Importance_Pct"]],
            textposition="outside",
            textfont=dict(color="#E2E8F4", size=11),
            customdata=top_df["Gain"],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Share of Gain: %{x:.2f}%<br>"
                "Mean Split Gain: %{customdata:.2f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Top {len(top_df)} Feature Drivers (Live XGBoost Gain)",
            font=dict(size=14, color="#F5F7FC"),
            x=0.02,
        ),
        xaxis=dict(
            title=dict(text="Share of Total Split Gain (%)", font=dict(color="#9BAAC0", size=12)),
            tickfont=dict(color="#9BAAC0", size=11),
            gridcolor="rgba(155,170,192,0.12)",
            range=[0, max(float(top_df["Relative_Importance_Pct"].max()) * 1.24, 10)],
        ),
        yaxis=dict(tickfont=dict(size=11.5, color="#CBD5E1")),
        height=400,
        margin=dict(l=18, r=28, t=50, b=36),
        paper_bgcolor="#111E33",
        plot_bgcolor="#111E33",
        font=dict(family="Inter, Segoe UI, sans-serif"),
    )
    return fig
