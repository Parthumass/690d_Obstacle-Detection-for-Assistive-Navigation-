// Speaks obstacle warnings on the laptop. The board has no speaker: it decides WHAT to say
// (audio_alerts.py) and sends {"text", "urgency"} as a "speak" event over socket.io.
// Browsers only allow speech after a click, so press "Enable sound" once.
(function () {
  var on = false, cur = null, curUrg = 0, pending = null;
  var PENDING_TTL = 1500; // ms; a phrase that waited longer than this is out of date

  var b = document.createElement('button');
  b.textContent = 'Enable sound';
  b.setAttribute('aria-label', 'Enable spoken obstacle warnings');
  b.style.cssText = 'position:fixed;top:10px;right:10px;z-index:99;padding:14px 20px;font-size:18px;border-radius:8px;border:0;background:#2563eb;color:#fff;cursor:pointer';
  b.onclick = function () {
    on = !on;
    b.textContent = on ? 'Sound on (click to mute)' : 'Enable sound';
    speechSynthesis.cancel();
    cur = null; pending = null;
    if (on) speechSynthesis.speak(new SpeechSynthesisUtterance('Sound enabled'));
  };
  document.body.appendChild(b);

  function play(m) {
    var u = new SpeechSynthesisUtterance(m.text);
    u.rate = 1.15;
    u.onend = u.onerror = function () {
      if (cur !== u) return;
      cur = null; curUrg = 0;
      if (pending && Date.now() - pending.t < PENDING_TTL) { var p = pending; pending = null; play(p); }
      else pending = null;
    };
    cur = u; curUrg = m.urgency || 0;
    speechSynthesis.speak(u);
  }

  io().on('speak', function (m) {
    if (!on) return;
    m.t = Date.now();
    // Only news (a new object, or one that came closer) may cut off a less urgent
    // phrase. Repeats wait, so a phrase is never chopped off half-way just to repeat.
    if (cur && m.interrupt !== false && (m.urgency || 0) > curUrg) {
      cur = null; pending = null;
      speechSynthesis.cancel();
      play(m);
    } else if (cur) {                             // busy: keep the most urgent waiting phrase
      if (!pending || (m.urgency || 0) >= pending.urgency) pending = m;
    } else {
      play(m);
    }
  });
})();
