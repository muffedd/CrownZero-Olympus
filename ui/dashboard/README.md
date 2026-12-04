# Live Battle Dashboard (Card 5)

Offline React + Vite dashboard. No CDN, fonts and art are bundled.

    cd ui/dashboard && npm install && npm run build   # once; dist/ is committed
    python -m ui.dashboard                            # http://127.0.0.1:8080

- Feed: read-only WebSocket to `ws://127.0.0.1:8765` (override with `?ws=ws://host:port`). Auto-reconnects; never blocks the Policy Server.
- Source toggle sends a best-effort `{"type":"set_source","source":"usb_phone"|"local_sim"}` message; the toolbar shows the source the frames actually report.
- Proof of learning reads `ui/dashboard/proof/metrics.json` (`{loss,reward,win_rate:[[step,value]...], clips:{epoch1,final}}`) and the clips beside it.
- Dev: `npm run dev`. Design reference and tokens: `design/`. Art credits: `design/assets/ASSETS.md`.
