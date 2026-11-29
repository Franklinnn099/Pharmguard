"""
"Phone cameras" dashboard tab.

Phones stream to the separate phone-camera server (``pharmguard-camera/server``, default port 8000), which runs
one PharmaGuard pipeline per phone. This tab shows those feeds inside the dashboard:

* each camera is an ``<img src="{server}/view/{camera_id}">`` (annotated MJPEG from that camera's pipeline);
* status comes from ``{server}/api/cameras`` every 0.5 s (= ``alarm.poll_interval_sec``): connected, FPS, persons,
  flagged, "no zones", and the camera's REVIEW/ALARM banner rendered by the same ``format_alarm_html`` as the
  webcam alarm strip;
* Acknowledge / Reset buttons POST to ``{server}/api/cameras/{id}/ack|reset``;
* a siren (same tone, ``alarm.volume``) plays while any phone camera's alarm is sounding, once per incident.
Phone REVIEW/ALERT events and clips are stored in the same ``data/`` DB, so they show in Event review (Camera column).

Everything runs in the browser (Gradio's ``gr.HTML`` does not execute scripts, so the logic is in
``PHONE_CAMERAS_HEAD``, added to the page head). The camera server must allow the dashboard's origin
(``PG_CORS_ORIGINS``, default http://127.0.0.1:7860 and http://localhost:7860).
"""

import os
from html import escape
from typing import Optional

import gradio as gr

PHONE_CAMERAS_HEAD = """
<script>
(() => {
  let actx = null, osc = null, gain = null, flip = null, lastKey = '';
  const unlock = () => {
    if (!actx) { const AC = window.AudioContext || window.webkitAudioContext; if (AC) actx = new AC(); }
    if (actx && actx.state === 'suspended') actx.resume();
  };
  ['pointerdown', 'keydown', 'touchstart'].forEach(ev => document.addEventListener(ev, unlock, {capture: true}));
  const sirenStop = () => {
    if (flip) clearInterval(flip); flip = null;
    try { if (osc) osc.stop(); } catch (e) {} osc = null;
    if (gain) gain.disconnect(); gain = null;
  };
  const sirenStart = (vol) => {
    unlock(); if (!actx || osc) return;
    gain = actx.createGain(); gain.gain.value = vol; gain.connect(actx.destination);
    osc = actx.createOscillator(); osc.type = 'square'; osc.connect(gain); osc.start();
    let hi = true; osc.frequency.value = 960;
    flip = setInterval(() => { hi = !hi; if (osc) osc.frequency.setValueAtTime(hi ? 960 : 640, actx.currentTime); }, 400);
  };
  const esc = (s) => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const serverOf = (root) => (root.dataset.server || (location.protocol + '//' + location.hostname + ':8000')).replace(/\\/$/, '');
  const keyOf = (root) => root.dataset.key ? '?key=' + encodeURIComponent(root.dataset.key) : '';
  const tiles = {};

  window.pgPhoneAction = async (cam, action) => {
    const root = document.getElementById('pg-phones'); if (!root) return;
    try {
      await fetch(serverOf(root) + '/api/cameras/' + encodeURIComponent(cam) + '/' + action + keyOf(root),
        {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({operator: 'dashboard'})});
    } catch (e) {}
  };

  async function poll() {
    const root = document.getElementById('pg-phones');
    if (!root) return;                         // tab not rendered yet
    const grid = root.querySelector('.pg-phone-grid'), info = root.querySelector('.pg-phone-info');
    const server = serverOf(root);
    let j;
    try { j = await (await fetch(server + '/api/cameras' + keyOf(root), {cache: 'no-store'})).json(); }
    catch (e) {
      info.innerHTML = 'Camera server not reachable at <code>' + esc(server) + '</code>. Start it with ' +
        '<code>pharmguard-camera\\\\server\\\\.venv\\\\Scripts\\\\python main.py</code>.';
      sirenStop(); return;
    }
    info.innerHTML = 'Server <code>' + esc(server) + '</code> · detector: ' + esc(j.detector) + ' (' + esc(j.model) +
      ') · ' + j.cameras.length + ' camera(s) · pair a phone at <a target="_blank" href="' + esc(j.server) + '/pair">' +
      esc(j.server) + '/pair</a>';
    let sounding = false, key = '', vol = 0.25;
    const seen = new Set();
    for (const c of j.cameras) {
      seen.add(c.camera_id);
      let t = tiles[c.camera_id];
      if (!t || !t.isConnected) {
        t = document.createElement('div'); t.className = 'pg-phone-tile';
        const id = esc(c.camera_id);
        t.innerHTML = '<div class="pg-phone-banner"></div>' +
          '<img alt="Camera ' + id + '" src="' + server + '/view/' + encodeURIComponent(c.camera_id) + keyOf(root) + '">' +
          '<div class="pg-phone-slow" hidden></div><div class="pg-phone-nozones" hidden>⚠ No shelf zone for ' + id +
          ': open <b>Zones</b> and draw one first. No alerts until then.</div>' +
          '<div class="pg-phone-ctl"><button class="ack" data-act="ack">Acknowledge alarm (silence)</button>' +
          '<button data-act="reset">Reset alarms (resolved)</button></div><div class="pg-phone-meta"></div>';
        t.querySelectorAll('button[data-act]').forEach(b => { b.onclick = () => pgPhoneAction(c.camera_id, b.dataset.act); });
        grid.appendChild(t); tiles[c.camera_id] = t;
      }
      const a = c.alarm || {}, st = a.state || 'IDLE';
      if (a.sounding) { sounding = true; vol = a.volume ?? 0.25; key += c.camera_id + ':' + a.sound_seq + ';'; }
      t.classList.toggle('hot', c.flagged > 0 || st === 'ACTIVE');
      // Same banner as the webcam alarm strip (rendered and escaped by the camera server with format_alarm_html).
      const banner = t.querySelector('.pg-phone-banner'), html = a.banner_html || '';
      if (banner.dataset.html !== html) { banner.innerHTML = html; banner.dataset.html = html; }
      t.querySelector('.pg-phone-nozones').hidden = !c.no_zones;
      const slow = t.querySelector('.pg-phone-slow'); slow.hidden = !c.slow;
      slow.textContent = '⚠ ' + c.fps + ' fps: too slow for reliable detection (need 5+). Check Wi-Fi / move closer to the router.';
      t.querySelector('.pg-phone-meta').innerHTML =
        '<span><b style="color:' + (c.connected ? '#22c55e' : '#64748b') + '">●</b> <b>' + esc(c.camera_id) + '</b> ' +
        (c.connected ? 'live' : 'offline') + '</span><span>' + c.fps + ' fps · ' + c.persons + ' person(s)' +
        (c.flagged ? ' · <span class="pg-badge rv">' + c.flagged + ' for staff review</span>' : '') +
        (st !== 'IDLE' ? ' · <span class="pg-badge ' + (st === 'ACTIVE' ? 'al' : 'rv') + '">' + esc(st) + '</span>' : '') +
        ' · <a target="_blank" href="' + server + '/zones/' + encodeURIComponent(c.camera_id) + '">Zones</a></span>';
    }
    for (const k of Object.keys(tiles)) if (!seen.has(k)) { tiles[k].remove(); delete tiles[k]; }
    root.querySelector('.pg-phone-empty').style.display = j.cameras.length ? 'none' : 'block';
    if (sounding && key !== lastKey) { sirenStop(); sirenStart(vol); }
    if (!sounding) sirenStop();
    lastKey = sounding ? key : '';
  }
  setInterval(poll, 500);   // = alarm.poll_interval_sec of the webcam alarm strip
})();
</script>
<style>
#pg-phones .pg-phone-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,380px),1fr));gap:12px;margin-top:10px}
#pg-phones .pg-phone-tile{background:#111827;border:1px solid #334155;border-radius:8px;overflow:hidden}
#pg-phones .pg-phone-tile.hot{border-color:#ef4444;box-shadow:0 0 0 2px #ef4444}
#pg-phones img{display:block;width:100%;aspect-ratio:4/3;object-fit:contain;background:#000}
#pg-phones .pg-phone-banner{padding:0 6px}
#pg-phones .pg-phone-nozones{background:#eab308;color:#1c1300;font-weight:700;padding:6px 10px;font-size:13px}
#pg-phones .pg-phone-ctl{display:flex;gap:6px;padding:8px 10px 0}
#pg-phones .pg-phone-ctl button{margin:0;padding:4px 10px;background:#334155;color:#e2e8f0}
#pg-phones .pg-phone-ctl button.ack{background:#dc2626;color:#fff}
#pg-phones .pg-phone-slow{background:#eab308;color:#1c1300;font-weight:700;padding:6px 10px;font-size:13px}
#pg-phones .pg-phone-meta{display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;padding:8px 10px;font-size:13px;color:#e2e8f0}
#pg-phones .pg-phone-info{font-size:13px;color:#94a3b8}
#pg-phones .pg-phone-empty{padding:24px 0;color:#94a3b8}
#pg-phones .pg-badge{padding:1px 6px;border-radius:4px;font-weight:600}
#pg-phones .pg-badge.rv{background:#f59e0b;color:#111}
#pg-phones .pg-badge.al{background:#ef4444;color:#fff}
#pg-phones button{margin-left:6px;background:#0ea5e9;color:#04111c;border:0;border-radius:4px;padding:2px 8px;font-weight:600;cursor:pointer}
#pg-phones code{background:#1e293b;padding:1px 5px;border-radius:4px}
#pg-phones a{color:#38bdf8}
</style>
"""


def phone_cameras_html(server_url: Optional[str] = None) -> str:
    """Container the head script fills in. ``server_url`` None = same host as the dashboard, port 8000."""
    attr = f' data-server="{escape(server_url.rstrip("/"))}"' if server_url else ""
    key = os.environ.get("PG_ACCESS_KEY", "").strip()   # camera server's key; the dashboard is behind its own login
    attr += f' data-key="{escape(key)}"' if key else ""
    return (f'<div id="pg-phones"{attr}><div class="pg-phone-info">Connecting to the phone camera server…</div>'
            '<div class="pg-phone-empty">No phone cameras yet. Start the camera server and scan its QR code '
            'with a phone.</div><div class="pg-phone-grid"></div></div>')


def build_phones_tab(server_url: Optional[str] = None) -> None:
    gr.HTML(phone_cameras_html(server_url))
