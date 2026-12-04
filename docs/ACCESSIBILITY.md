# Accessibility

What the live dashboard (`ui/dashboard`) does today, and what has not been checked.

## In the dashboard

- Page: `lang="en"`, a descriptive `<title>`, a meta description, a viewport meta tag and a `<noscript>` message.
- Landmarks: a skip link to `<main id="main">`, a `<nav aria-label="Dashboard sections">` with `aria-current` on the active tab, a sidebar `<aside>` and a top `<header>`.
- Headings: one `<h1>` per tab (visible on Live battle, visually hidden on Proof of learning), then card headers.
- Controls: the sidebar, the source toggle and the Proof play button are real `<button>` and `<a>` elements. Toggles use `aria-pressed`. Connection and latency state use `role="status"`.
- Graphics: the arena is `role="img"` with a text label of the current plan. Charts and the latency bars have `aria-label` descriptions. Decorative icons and sprites are `aria-hidden`. Hand card art has `alt` text.
- Keyboard: sidebar links, toggles and buttons show a visible `:focus-visible` outline.
- Motion: a `prefers-reduced-motion` rule in `src/styles/tokens.css` sets the animation and transition durations to near zero.
- Contrast: muted text uses `--ink-700` (`#8b8b98`) and the "waiting for server" dimming is `opacity: .9`, so both clear 4.5:1.

## What was checked

An automated axe-core run (axe-core with headless Chrome) on the built `dist/` of the Live battle and Proof of learning views, with no policy server connected, reports 0 violations. Before the landmark, heading and contrast changes the same run reported missing main landmark, content outside landmarks, a missing h1 on the Proof tab and low-contrast muted text.

## What was not checked

- No screen reader pass (NVDA, VoiceOver) and no manual keyboard-only walkthrough of every state.
- axe ran with no live feed. States that need frames from the policy server were not audited.
- The sidebar resize grip and the arena are pointer-first. The arena has a text equivalent but no keyboard interaction.
