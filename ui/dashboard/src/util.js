// Every static file is addressed relative to the page, so dist/ works offline from any folder.
export const asset = (p) => new URL(p, document.baseURI).href
export const clamp = (v, a, b) => Math.max(a, Math.min(b, v))
