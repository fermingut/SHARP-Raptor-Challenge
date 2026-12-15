/* Background animation of the header: supersonic flow (M = 2) past a diamond airfoil.
   Streamlines cross the oblique shock of the leading edge (compression, amber), turn back through the expansion fan
   at mid-chord (expansion, blue) and recover the free-stream direction at the trailing-edge shock.
   The angles come from the oblique shock and Prandtl-Meyer relations for a 8 degree half-angle at M = 2. */
(function () {
  const canvas = document.getElementById("shock-canvas");
  if (!canvas || !canvas.getContext) return;
  const ctx = canvas.getContext("2d");
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const DEG = Math.PI / 180;
  const THETA = 8 * DEG;    // half-angle of the diamond airfoil
  const BETA_LE = 37.2 * DEG; // leading-edge shock angle (M1 = 2, theta = 8 deg)
  const FAN_START = 43.6 * DEG; // first Mach line of the fan (theta + mu2, M2 = 1.72)
  const FAN_END = 17.8 * DEG; // last Mach line of the fan (mu3 - theta, M3 = 2.30)
  const BETA_TE = 31.0 * DEG; // trailing-edge shock angle (M3 = 2.30, turning 8 deg)
  const SPEED = { free: 1.0, comp: 0.86, exp: 1.12 };

  let W, H, dpr, chord, half, le, cy, particles, running = true, last = 0;

  function layout() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = canvas.clientWidth;
    H = canvas.clientHeight;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const wide = W > 820;
    chord = Math.min(wide ? 0.24 * W : 0.55 * W, 380);
    half = 0.5 * chord * Math.tan(THETA);
    le = (wide ? 0.80 : 0.50) * W - chord / 2;
    cy = (wide ? 0.42 : 0.86) * H;
    const n = Math.round(Math.min(200, (W * H) / 5000));
    particles = Array.from({ length: n }, () => spawn(true));
  }

  function spawn(anywhere) {
    return { x: anywhere ? Math.random() * W : -20 - Math.random() * 60, y: Math.random() * H, trail: [] };
  }

  // Flow direction (radians, math convention), speed factor and compression level (-1 expansion ... +1 compression)
  function field(px, py) {
    const X = px - le;
    let Y = cy - py;
    const sign = Y < 0 ? -1 : 1;
    Y = Math.abs(Y);
    let angle = 0, speed = SPEED.free, level = 0;
    if (X > 0 && Y < X * Math.tan(BETA_LE)) {           // downstream of the leading-edge shock
      const fan = Math.atan2(Y - half, X - chord / 2);
      if (X < chord / 2 || fan > FAN_START) {
        angle = THETA; speed = SPEED.comp; level = 1;
      } else if (fan < FAN_END) {
        if (X > chord && Y < (X - chord) * Math.tan(BETA_TE)) {
          angle = 0; speed = SPEED.free; level = 0;        // downstream of the trailing-edge shock
        } else {
          angle = -THETA; speed = SPEED.exp; level = -1;
        }
      } else {                                            // inside the expansion fan
        const t = (FAN_START - fan) / (FAN_START - FAN_END);
        angle = THETA * (1 - 2 * t); speed = SPEED.comp + t * (SPEED.exp - SPEED.comp); level = 1 - 2 * t;
      }
    }
    return { angle: sign * angle, speed, level };
  }

  function colour(level, alpha) {
    // free stream: grey-white; compression: amber (accent of the page); expansion: blue
    const base = [225, 228, 236], comp = [255, 140, 50], exp = [100, 165, 255];
    const target = level >= 0 ? comp : exp, t = Math.abs(level);
    const c = base.map((b, i) => Math.round(b + t * (target[i] - b)));
    return `rgba(${c[0]},${c[1]},${c[2]},${alpha})`;
  }

  function line(x0, y0, angle, length) {
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x0 + length * Math.cos(angle), y0 - length * Math.sin(angle));
    ctx.stroke();
  }

  function drawGeometry(time) {
    const L = Math.max(W, H);
    const pulse = 0.22 + 0.10 * Math.sin(time / 900);
    ctx.lineWidth = 1.2;
    ctx.strokeStyle = `rgba(255,122,26,${pulse})`;        // shocks
    for (const s of [1, -1]) {
      line(le, cy, s * BETA_LE, L);
      line(le + chord, cy, s * BETA_TE, L);
    }
    ctx.lineWidth = 0.8;
    ctx.strokeStyle = "rgba(120,170,255,0.13)";            // expansion fans
    for (const s of [1, -1]) {
      for (let k = 0; k < 5; k++) {
        const a = FAN_START + (k / 4) * (FAN_END - FAN_START);
        line(le + chord / 2, cy - s * half, s * a, L);
      }
    }
    ctx.beginPath();                                       // airfoil
    ctx.moveTo(le, cy);
    ctx.lineTo(le + chord / 2, cy - half);
    ctx.lineTo(le + chord, cy);
    ctx.lineTo(le + chord / 2, cy + half);
    ctx.closePath();
    ctx.fillStyle = "rgba(255,255,255,0.10)";
    ctx.fill();
    ctx.strokeStyle = "rgba(255,255,255,0.35)";
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  function step(dt) {
    const v = (W / 900) * 2.4 * dt;                        // pixels per 1/60 s
    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      const f = field(p.x, p.y);
      p.x += v * f.speed * Math.cos(f.angle);
      p.y -= v * f.speed * Math.sin(f.angle);
      p.level = f.level;
      p.trail.push(p.x, p.y);
      if (p.trail.length > 28) p.trail.splice(0, 2);
      if (p.x > W + 30 || p.y < -30 || p.y > H + 30) particles[i] = spawn(false);
    }
  }

  function drawParticles() {
    ctx.lineWidth = 1.1;
    for (const p of particles) {
      const t = p.trail;
      if (t.length < 4) continue;
      ctx.strokeStyle = colour(p.level || 0, 0.30);
      ctx.beginPath();
      ctx.moveTo(t[0], t[1]);
      for (let k = 2; k < t.length; k += 2) ctx.lineTo(t[k], t[k + 1]);
      ctx.stroke();
    }
  }

  // fade the animation behind the text column so that the header stays readable
  function fadeCentre() {
    const col = Math.min(520, W / 2);
    const g = ctx.createLinearGradient(W / 2 - col, 0, W / 2 + col, 0);
    const peak = W > 820 ? 0.62 : 0.5;
    g.addColorStop(0, "rgba(0,0,0,0)");
    g.addColorStop(0.3, `rgba(0,0,0,${peak})`);
    g.addColorStop(0.7, `rgba(0,0,0,${peak})`);
    g.addColorStop(1, "rgba(0,0,0,0)");
    ctx.globalCompositeOperation = "destination-out";
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, W, H);
    ctx.globalCompositeOperation = "source-over";
  }

  function frame(time) {
    if (!running) return;
    const dt = last ? Math.min((time - last) / (1000 / 60), 3) : 1;
    last = time;
    ctx.clearRect(0, 0, W, H);
    step(dt);
    drawGeometry(time);
    drawParticles();
    fadeCentre();
    requestAnimationFrame(frame);
  }

  layout();
  window.addEventListener("resize", () => { layout(); if (reduceMotion) staticFrame(); });

  function staticFrame() {
    // advance the particles without drawing until the streamlines are developed, then draw once
    for (let k = 0; k < 400; k++) step(1);
    ctx.clearRect(0, 0, W, H);
    drawGeometry(0);
    drawParticles();
    fadeCentre();
  }

  // start from a developed flow (also the still picture for users who prefer reduced motion)
  staticFrame();
  if (reduceMotion) return;
  // pause the animation when the header is not visible
  new IntersectionObserver((entries) => {
    running = entries[0].isIntersecting;
    if (running) { last = 0; requestAnimationFrame(frame); }
  }).observe(canvas);
})();
