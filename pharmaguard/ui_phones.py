"""
"Phone cameras" dashboard tab.

Phones stream to the separate phone-camera server (``pharmguard-camera/server``, default port 8000), which runs
one PharmaGuard pipeline per phone. This tab shows those feeds inside the dashboard:

* each camera is an ``<img src="{server}/view/{camera_id}">`` (annotated MJPEG from that camera's pipeline);
* status comes from ``{server}/api/cameras`` every 0.5 s (= ``alarm.poll_interval_sec``): connected, FPS, persons,
  flagged, "no zones", and the camera's alarm / review alerts with their reasons (drawn as an alert card);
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
  const hm = (iso) => String(iso || '').slice(11, 19);
  const why = (a) => (a.reasons || []).map(r => '<li>' + esc(r) + '</li>').join('');

  window.pgPhoneAction = async (cam, action) => {
    const root = document.getElementById('pg-phones'); if (!root) return;
    try {
      await fetch(serverOf(root) + '/api/cameras/' + encodeURIComponent(cam) + '/' + action + keyOf(root),
        {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({operator: 'dashboard'})});
    } catch (e) {}
  };

  // Alert card from the camera's alarm JSON (reasons included). Empty while all quiet.
  const card = (c) => {
    const a = c.alarm || {}, st = a.state || 'IDLE';
    if (st === 'ACTIVE' || st === 'ACKNOWLEDGED') {
      const v = (a.active || [])[(a.active || []).length - 1] || {};
      return '<div class="pg-card ' + (st === 'ACTIVE' ? 'al' : 'ack') + '"><div class="pg-what">' +
        (st === 'ACTIVE' ? 'Alarm - review now' : 'Alarm acknowledged' + (a.acknowledged_by ? ' by ' + esc(a.acknowledged_by) : '')) +
        '</div><div>Person #' + esc(v.track_id) + ' at ' + esc(v.zone) + ' · ' + esc(hm(v.time)) + '</div><ul>' + why(v) +
        '</ul><div class="pg-ctl">' + (st === 'ACTIVE' ? '<button class="ack" data-act="ack">Acknowledge</button>' : '') +
        '<button data-act="reset">Reset (resolved)</button></div><div class="pg-note">For staff review; it does not establish theft.</div></div>';
    }
    if (a.latest_review) {
      const v = a.latest_review;
      return '<div class="pg-card rv"><div class="pg-what">Review suggested</div><div>Person #' + esc(v.track_id) + ' at ' +
        esc(v.zone) + ' · ' + esc(hm(v.time)) + '</div><ul>' + why(v) + '</ul><div class="pg-note">Visual only, no alarm.</div></div>';
    }
    return '';
  };

  // ON/OFF switches for all phone cameras (object scan, zone debug overlay). Each button names its camera-server
  // route (data-api) and the /api/cameras field that reports it (data-field). 'busy' keeps the poll from
  // overwriting a label mid-switch.
  const SWITCHES = {
    '/api/objects': {name: 'Object scan', field: 'objects_on', wait: 'Turning on… (loading model)',
      on: 'Showing every object (slower). Click to turn off and speed up people tracking.',
      off: 'Only people and bags. Click to also show every object (slower).'},
    '/api/debug': {name: 'Zone debug', field: 'debug_on', wait: 'Turning on…',
      on: 'Foot and wrist points and zone triggers are drawn on the video. Click to hide.',
      off: 'Click to draw foot and wrist points and label each zone event with the point that triggered it.'},
  };
  const busy = new Set();
  const swLabel = (btn, on) => {
    const s = SWITCHES[btn.dataset.api];
    btn.dataset.on = on ? '1' : '0';
    btn.textContent = s.name + (on ? ': ON' : ': OFF');
    btn.title = on ? s.on : s.off;
  };
  window.pgSwitch = async (btn) => {
    const root = document.getElementById('pg-phones'), api = btn.dataset.api, s = SWITCHES[api];
    if (!root || !s || busy.has(api)) return;
    const want = btn.dataset.on !== '1';
    busy.add(api); btn.disabled = true; btn.textContent = want ? s.wait : 'Turning off…';
    try {
      const r = await fetch(serverOf(root) + api + keyOf(root), {method: 'POST',
        headers: {'Content-Type': 'application/json'}, body: JSON.stringify({on: want})});
      const j = await r.json(); swLabel(btn, !!j[s.field]);
      if (!j.ok) btn.textContent += ' (failed: ' + (j.error || r.status) + ')';
    } catch (e) { btn.textContent = s.name + ': switch failed (server unreachable)'; }
    busy.delete(api); btn.disabled = false;
  };
  document.addEventListener('click', (e) => { const b = e.target.closest && e.target.closest('.pg-switch'); if (b) pgSwitch(b); });

  async function poll() {
    const root = document.getElementById('pg-phones');
    if (!root) return;                         // tab not rendered yet
    const grid = root.querySelector('.pg-phone-grid'), info = root.querySelector('.pg-phone-info');
    const server = serverOf(root);
    let j;
    try { j = await (await fetch(server + '/api/cameras' + keyOf(root), {cache: 'no-store'})).json(); }
    catch (e) {
      info.innerHTML = 'Camera server not reachable at <code>' + esc(server) + '</code>. Start it with ' +
        '<code>start_demo.bat</code>.';
      sirenStop(); return;
    }
    root.querySelectorAll('.pg-switch').forEach(b => {
      if (!busy.has(b.dataset.api)) swLabel(b, !!j[SWITCHES[b.dataset.api].field]);
    });
    info.innerHTML = esc(j.detector) + ' · ' + esc(j.model) + ' · ' + j.cameras.length + ' camera(s) · ' +
      '<a target="_blank" href="' + esc(j.server) + '/monitor' + keyOf(root) + '">Full-screen monitor</a> · ' +
      '<a target="_blank" href="' + esc(j.server) + '/pair' + keyOf(root) + '">Pair a phone</a>';
    let sounding = false, key = '', vol = 0.25;
    const seen = new Set();
    for (const c of j.cameras) {
      seen.add(c.camera_id);
      let t = tiles[c.camera_id];
      if (!t || !t.isConnected) {
        t = document.createElement('div'); t.className = 'pg-phone-tile';
        const id = esc(c.camera_id);
        t.innerHTML = '<div class="pg-stage"><img alt="Camera ' + id + '" src="' + server + '/view/' +
          encodeURIComponent(c.camera_id) + keyOf(root) + '"><div class="pg-tag"></div><div class="pg-warn" hidden></div></div>' +
          '<div class="pg-side"><div class="pg-alert"></div><div class="pg-phone-meta"></div></div>';
        t.querySelector('.pg-alert').onclick = (e) => {
          const b = e.target.closest('button[data-act]'); if (b) pgPhoneAction(c.camera_id, b.dataset.act);
        };
        grid.appendChild(t); tiles[c.camera_id] = t;
      }
      const a = c.alarm || {}, st = a.state || 'IDLE';
      if (a.sounding) { sounding = true; vol = a.volume ?? 0.25; key += c.camera_id + ':' + a.sound_seq + ';'; }
      t.classList.toggle('hot', st === 'ACTIVE');
      const box = t.querySelector('.pg-alert'), html = card(c);
      if (box.dataset.html !== html) { box.innerHTML = html; box.dataset.html = html; }
      t.querySelector('.pg-tag').innerHTML = '<b style="color:' + (c.connected ? '#3ddc84' : '#666') + '">●</b> ' +
        esc(c.camera_id) + ' · ' + (c.connected ? 'live' : 'offline');
      const warn = t.querySelector('.pg-warn');
      const msg = c.slow ? '⚠ ' + c.fps + ' fps: too slow for reliable detection (need 5+). Check Wi-Fi / move closer to the router.'
                : c.no_zones ? '⚠ No zones for ' + c.camera_id + ': draw them in Edit zones. No alerts until then.' : '';
      warn.hidden = !msg; warn.textContent = msg;
      t.querySelector('.pg-phone-meta').innerHTML = '<span>' + c.fps + ' fps · ' + c.persons + ' person(s)</span>' +
        (c.flagged ? '<span class="pg-badge rv">' + c.flagged + ' for staff review</span>' : '') +
        '<a target="_blank" href="' + server + '/zones/' + encodeURIComponent(c.camera_id) + keyOf(root) + '">Edit zones</a>';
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
#pg-phones{--live:#3ddc84;--review:#ffb020;--alarm:#ff3b30;--line:#24272c;--dim:#8b8f96;
  font-family:"Bahnschrift","DIN Alternate","Arial Narrow",sans-serif;color:#e8e6e1}
#pg-phones .pg-phone-grid{display:flex;flex-direction:column;gap:14px;margin-top:10px}
#pg-phones .pg-phone-tile{display:grid;grid-template-columns:minmax(0,1fr) 300px;border:1px solid var(--line);background:#141619;border-radius:4px;overflow:hidden}
@media (max-width:900px){#pg-phones .pg-phone-tile{grid-template-columns:1fr}}
#pg-phones .pg-phone-tile.hot{border-color:var(--alarm);box-shadow:0 0 0 2px var(--alarm)}
#pg-phones .pg-stage{position:relative;background:#000;display:flex;justify-content:center}
#pg-phones img{display:block;max-width:100%;max-height:75vh;object-fit:contain}
#pg-phones .pg-tag{position:absolute;left:10px;top:8px;background:rgba(0,0,0,.6);padding:3px 9px;border-radius:3px;
  font-weight:700;letter-spacing:.08em;text-transform:uppercase;font-size:12px}
#pg-phones .pg-warn{position:absolute;left:0;right:0;bottom:0;background:var(--review);color:#1a1200;font-weight:700;padding:6px 10px;font-size:13px}
#pg-phones .pg-side{display:flex;flex-direction:column;justify-content:space-between;border-left:1px solid var(--line)}
#pg-phones .pg-alert:empty::before{content:"All quiet";display:block;padding:14px;color:var(--dim);letter-spacing:.1em;text-transform:uppercase;font-size:12px}
#pg-phones .pg-card{padding:12px 14px;font-size:13px}
#pg-phones .pg-card.al{background:var(--alarm);color:#fff;animation:pgpulse 1s steps(2) infinite}
#pg-phones .pg-card.ack{background:#5a1410;color:#ffd9d6}
#pg-phones .pg-card.rv{background:#2b2108;color:var(--review)}
@keyframes pgpulse{50%{background:#b3150c}}
@media (prefers-reduced-motion:reduce){#pg-phones .pg-card.al{animation:none}}
#pg-phones .pg-what{font-size:18px;font-weight:700;text-transform:uppercase;letter-spacing:.02em}
#pg-phones .pg-card ul{margin:4px 0;padding-left:18px}
#pg-phones .pg-note{font-size:11px;opacity:.8}
#pg-phones .pg-ctl{display:flex;gap:6px;margin:8px 0}
#pg-phones .pg-ctl button{background:transparent;color:inherit;border:1px solid currentColor;border-radius:3px;padding:7px 12px;font-weight:700;cursor:pointer}
#pg-phones .pg-ctl button.ack{background:#fff;color:#111;border-color:#fff}
#pg-phones .pg-phone-meta{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:10px 14px;font-size:12px;color:var(--dim);border-top:1px solid var(--line)}
#pg-phones .pg-phone-info{font-size:13px;color:var(--dim)}
#pg-phones .pg-phone-bar{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
#pg-phones .pg-switch{font:700 13px inherit;font-family:inherit;letter-spacing:.04em;padding:8px 14px;border-radius:4px;cursor:pointer;
  background:transparent;color:#e8e6e1;border:1px solid #3a3e45}
#pg-phones .pg-switch[data-on="1"]{background:#3ddc84;color:#06140c;border-color:#3ddc84}
#pg-phones .pg-switch:disabled{opacity:.6;cursor:wait}
#pg-phones .pg-phone-empty{padding:24px 0;color:var(--dim)}
#pg-phones .pg-badge{padding:1px 6px;border-radius:2px;font-weight:700}
#pg-phones .pg-badge.rv{background:var(--review);color:#1a1200}
#pg-phones code{background:#1e2126;padding:1px 5px;border-radius:3px}
#pg-phones a{color:#e8e6e1}
</style>
"""


def phone_cameras_html(server_url: Optional[str] = None) -> str:
    """Container the head script fills in. ``server_url`` None = same host as the dashboard, port 8000."""
    attr = f' data-server="{escape(server_url.rstrip("/"))}"' if server_url else ""
    key = os.environ.get("PG_ACCESS_KEY", "").strip()   # camera server's key; the dashboard is behind its own login
    attr += f' data-key="{escape(key)}"' if key else ""
    return (f'<div id="pg-phones"{attr}><div class="pg-phone-bar"><button class="pg-switch" data-api="/api/objects" data-on="0">'
            'Object scan: …</button><button class="pg-switch" data-api="/api/debug" data-on="0">Zone debug: …</button>'
            '<div class="pg-phone-info">Connecting to the phone camera server…</div></div>'
            '<div class="pg-phone-empty">No phone cameras yet. Start the camera server and scan its QR code '
            'with a phone.</div><div class="pg-phone-grid"></div></div>')


def build_phones_tab(server_url: Optional[str] = None) -> None:
    gr.HTML(phone_cameras_html(server_url))
