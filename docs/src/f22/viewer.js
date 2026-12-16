// 3D animation of the Database section: the SSAM-Gen5 aircraft (Giannelis et al., 2023), the cut of its innermost
// wing partition and the airfoil of the SHARP-Raptor database with the C_p field of three training conditions.
// Data: src/f22/data.js (docs/_scripts/f22/). three.js is imported in index.html, which calls initF22Viewer.
// Debugging: ?f22t=<seconds> freezes the animation at that time. The final view is fixed (2D section).
window.initF22Viewer = function (THREE) {
  "use strict";
  const root = document.getElementById("f22-viewer");
  if (!root) return;
  const query = new URLSearchParams(location.search);
  const frozen = query.has("f22t") ? parseFloat(query.get("f22t")) : null;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function loadData() {
    return new Promise((resolve, reject) => {
      if (window.F22_DATA) return resolve(window.F22_DATA);
      const s = document.createElement("script");
      s.src = root.dataset.src;
      s.onload = () => (window.F22_DATA ? resolve(window.F22_DATA) : reject(new Error("no data")));
      s.onerror = reject;
      document.head.appendChild(s);
    });
  }
  const start = () => loadData().then(build).catch((e) => { console.error(e); root.classList.add("f22-failed"); });
  if (frozen !== null || !("IntersectionObserver" in window)) start();
  else {
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) { io.disconnect(); start(); }
    }, { rootMargin: "300px" });
    io.observe(root);
  }

  function build(data) {
    const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
    const ease = (u) => (u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2);
    const lerp = (a, b, u) => a + (b - a) * u;

    // ---------------- renderer, camera, lights ----------------
    const host = root.querySelector(".f22-canvas");
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: frozen !== null });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.localClippingEnabled = true;
    host.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(35, 2, 0.005, 20);
    scene.add(new THREE.HemisphereLight(0xe4ecff, 0x1a1e26, 1.3));
    const sun = new THREE.DirectionalLight(0xffffff, 2.2); sun.position.set(-1.2, 2.0, 1.6); scene.add(sun);
    const rim = new THREE.DirectionalLight(0xffb27a, 1.0); rim.position.set(1.5, 0.4, -1.6); scene.add(rim);

    // model frame = SSAM coordinates (x nose -> tail, y span, z up), centred on the aircraft
    const spin = new THREE.Group(); scene.add(spin);
    const world = new THREE.Group(); world.rotation.x = -Math.PI / 2; spin.add(world);
    const model = new THREE.Group(); model.position.set(-0.375, 0, -0.035); world.add(model);

    // ---------------- aircraft ----------------
    const raw = Uint8Array.from(atob(data.aircraft), (c) => c.charCodeAt(0));
    const dv = new DataView(raw.buffer);
    const nv = dv.getUint32(0, true), nt = dv.getUint32(4, true), isz = dv.getUint32(8, true);
    const positions = new Float32Array(raw.buffer.slice(12, 12 + nv * 12));
    const off = 12 + nv * 12;
    const index = isz === 2 ? new Uint16Array(raw.buffer.slice(off, off + nt * 6))
                            : new Uint32Array(raw.buffer.slice(off, off + nt * 12));
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geo.setIndex(new THREE.BufferAttribute(index, 1));
    geo.computeVertexNormals();

    const Y = -Math.abs(data.section.y);          // cut of the left wing (the model is symmetric)
    const le = data.section.le, te = data.section.te, chord = te - le;
    // region cut away (outer left wing): y < Y, z < 0.03, x < 0.62 (keeps the fins and the stabilator)
    const cutPlanes = [[0, 1, 0, -Y], [0, 0, 1, -0.03], [1, 0, 0, -0.62]];
    const localPlanes = (sign) => cutPlanes.map(([a, b, c, d]) =>
      new THREE.Plane(new THREE.Vector3(sign * a, sign * b, sign * c), sign * d));
    const keepLocal = localPlanes(1), outerLocal = localPlanes(-1);

    const skin = (opts) => new THREE.MeshStandardMaterial(Object.assign({
      color: 0xc3c9d2, metalness: 0.35, roughness: 0.5, side: THREE.DoubleSide }, opts));
    // each part has a depth-only copy drawn first, so that when it becomes translucent only its outer skin is seen
    // (a translucent double-sided mesh alone shows all its inner faces at once, as an x-ray)
    const depthOnly = (opts) => new THREE.MeshBasicMaterial(Object.assign({ colorWrite: false, side: THREE.DoubleSide,
      polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }, opts));
    const bodyMat = skin({ clipIntersection: true });
    const body = new THREE.Mesh(geo, bodyMat); model.add(body);
    const bodyDepthMat = depthOnly({ clipIntersection: true });
    const bodyDepth = new THREE.Mesh(geo, bodyDepthMat); model.add(bodyDepth);
    const outerGroup = new THREE.Group(); model.add(outerGroup);
    const outerMat = skin({ clipIntersection: false, transparent: true, depthWrite: false });
    const outer = new THREE.Mesh(geo, outerMat); outer.renderOrder = 6; outerGroup.add(outer);
    // drawn after the aircraft and the section, before the colour of the outer wing
    const outerDepthMat = depthOnly({ clipIntersection: false, transparent: true });
    const outerDepth = new THREE.Mesh(geo, outerDepthMat); outerDepth.renderOrder = 5; outerGroup.add(outerDepth);

    // ---------------- cutting plane, section, cap ----------------
    const accent = 0xff7a1a;
    const planeMat = new THREE.MeshBasicMaterial({ color: accent, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false });
    const cutter = new THREE.Mesh(new THREE.PlaneGeometry(0.46, 0.16), planeMat);
    cutter.rotation.x = Math.PI / 2;
    const edgeMat = new THREE.LineBasicMaterial({ color: 0xffa25c, transparent: true, opacity: 0 });
    cutter.add(new THREE.LineSegments(new THREE.EdgesGeometry(cutter.geometry), edgeMat));
    model.add(cutter);

    const loop = data.section.loop.map(([x, z]) => new THREE.Vector3(x, Y, z));
    const tubeMat = new THREE.MeshBasicMaterial({ color: 0xffc48a, transparent: true, opacity: 0 });
    const tube = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(loop, true), 500, 0.0019, 8, true), tubeMat);
    tube.renderOrder = 3; model.add(tube);
    const capShape = new THREE.Shape(data.section.loop.map(([x, z]) => new THREE.Vector2(x, z)));
    const capMat = new THREE.MeshBasicMaterial({ color: accent, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false });
    const cap = new THREE.Mesh(new THREE.ShapeGeometry(capShape), capMat);
    cap.rotation.x = Math.PI / 2; cap.position.y = Y; cap.renderOrder = 2; model.add(cap);

    // ---------------- airfoil of the database, coloured by C_p ----------------
    const af = data.airfoil;
    const xmin = Math.min(...af.x), xmax = Math.max(...af.x), s = chord / (xmax - xmin);
    const P = af.x.map((x, i) => [le + (x - xmin) * s, af.y[i] * s]);
    const yA = Y - 0.0015;
    const fillMat = new THREE.MeshBasicMaterial({ color: 0x0f1218, transparent: true, opacity: 0, side: THREE.DoubleSide });
    const fill = new THREE.Mesh(new THREE.ShapeGeometry(new THREE.Shape(P.map(([x, z]) => new THREE.Vector2(x, z)))), fillMat);
    fill.rotation.x = Math.PI / 2; fill.position.y = yA; fill.renderOrder = 4; model.add(fill);

    let area = 0;
    for (let i = 0; i < P.length; i++) { const a = P[i], b = P[(i + 1) % P.length]; area += a[0] * b[1] - b[0] * a[1]; }
    const sgn = area > 0 ? 1 : -1, w = 0.005 * chord, n = P.length;
    const rpos = new Float32Array(n * 2 * 3), rcol = new Float32Array(n * 2 * 3), rind = [];
    for (let i = 0; i < n; i++) {
      const a = P[(i - 1 + n) % n], b = P[(i + 1) % n];
      let tx = b[0] - a[0], tz = b[1] - a[1]; const L = Math.hypot(tx, tz) || 1; tx /= L; tz /= L;
      const nx = sgn * tz, nz = -sgn * tx;
      rpos.set([P[i][0], yA - 0.0002, P[i][1], P[i][0] + w * nx, yA - 0.0002, P[i][1] + w * nz], i * 6);
      const j = (i + 1) % n;
      rind.push(2 * i, 2 * i + 1, 2 * j, 2 * j, 2 * i + 1, 2 * j + 1);
    }
    const rgeo = new THREE.BufferGeometry();
    rgeo.setAttribute("position", new THREE.BufferAttribute(rpos, 3));
    rgeo.setAttribute("color", new THREE.BufferAttribute(rcol, 3));
    rgeo.setIndex(rind);
    const ribbonMat = new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0, side: THREE.DoubleSide });
    const ribbon = new THREE.Mesh(rgeo, ribbonMat); ribbon.renderOrder = 4; model.add(ribbon);

    // outline of the airfoil (uniform light colour)
    for (let i = 0; i < n; i++) rcol.set([0.88, 0.91, 0.95, 0.88, 0.91, 0.95], i * 6);

    // pressure coefficient field of training conditions (docs/_scripts/f22/build_field.py), in the plane of the cut
    const field = data.field, [fx0, fx1, fy0, fy1] = field.extent;
    const fieldMat = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false, toneMapped: false });
    const fieldMesh = new THREE.Mesh(new THREE.PlaneGeometry((fx1 - fx0) * s, (fy1 - fy0) * s), fieldMat);
    fieldMesh.rotation.x = Math.PI / 2;
    fieldMesh.position.set(le + ((fx0 + fx1) / 2 - xmin) * s, Y - 0.0006, ((fy0 + fy1) / 2) * s);
    fieldMesh.renderOrder = 3; model.add(fieldMesh);
    const loader = new THREE.TextureLoader();
    const textures = field.cases.map((fc) => {
      const tex = loader.load(fc.image, () => { fieldMat.needsUpdate = true; if (window.__f22redraw) window.__f22redraw(); });
      tex.colorSpace = THREE.SRGBColorSpace;
      return tex;
    });

    const caption = root.querySelector(".f22-caption");
    const bar = root.querySelector(".f22-bar");
    function showCase(k) {
      const c = af.cases[k], fc = field.cases[k];
      fieldMat.map = textures[k]; fieldMat.needsUpdate = true;
      bar.style.background = fc.gradient;
      root.querySelector(".f22-min").textContent = fc.lo.toFixed(1);
      root.querySelector(".f22-max").textContent = fc.hi.toFixed(1);
      root.querySelector(".f22-zero").style.left = (100 * -fc.lo) / (fc.hi - fc.lo) + "%";
      caption.innerHTML = `(M<sub>&infin;</sub>, &alpha;) = (${c.mach.toFixed(2)}, ${c.aoa.toFixed(1)}&deg;)` +
                          `<span class="f22-note">training condition</span>`;
      current = k;
      if (!drag || !drag.moved) place(k);
      opts.forEach((b, i) => {
        b.classList.toggle("f22-on", i === k); b.setAttribute("aria-checked", String(i === k)); b.tabIndex = i === k ? 0 : -1;
      });
      if (window.__f22redraw) window.__f22redraw();
    }
    // case selector: segmented control whose highlighted pill slides under the names of the conditions; a condition
    // is chosen by clicking it or by dragging the pill onto it (keyboard: arrow keys)
    const seg = root.querySelector(".f22-cases");
    const last = af.cases.length - 1;
    let current = -1, drag = null;
    seg.setAttribute("role", "radiogroup"); seg.setAttribute("aria-label", "Flow condition");
    seg.style.gridTemplateColumns = `repeat(${last + 1}, 1fr)`;
    const thumb = document.createElement("span"); thumb.className = "f22-thumb";
    thumb.style.width = `calc((100% - 6px) / ${last + 1})`;
    seg.appendChild(thumb);
    const place = (pos) => { thumb.style.transform = `translateX(${pos * 100}%)`; };
    const opts = af.cases.map((c, k) => {
      const b = document.createElement("button");
      b.type = "button"; b.textContent = c.name; b.setAttribute("role", "radio");
      b.addEventListener("click", () => showCase(k));
      seg.appendChild(b);
      return b;
    });
    seg.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      const r = seg.getBoundingClientRect();
      drag = { id: e.pointerId, x0: e.clientX, left: r.left + 3, w: (r.width - 6) / (last + 1), moved: false };
    });
    seg.addEventListener("pointermove", (e) => {
      if (!drag || e.pointerId !== drag.id) return;
      if (!drag.moved) {
        if (Math.abs(e.clientX - drag.x0) < 4) return;
        drag.moved = true; seg.setPointerCapture(e.pointerId); seg.classList.add("f22-dragging");
      }
      const pos = clamp((e.clientX - drag.left) / drag.w - 0.5, 0, last);
      place(pos);
      const k = Math.round(pos);
      if (k !== current) showCase(k);
    });
    const endDrag = () => { if (!drag) return; drag = null; seg.classList.remove("f22-dragging"); place(current); };
    seg.addEventListener("pointerup", endDrag);
    seg.addEventListener("pointercancel", endDrag);
    seg.addEventListener("keydown", (e) => {
      const d = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[e.key];
      if (d === undefined) return;
      e.preventDefault();
      const k = clamp(current + d, 0, last);
      showCase(k); opts[k].focus();
    });
    showCase(Math.min(1, last));
    const title = root.parentElement.querySelector(".f22-title");
    const titles = ["SSAM-Gen5 aircraft and the cut of its innermost wing partition",
                    "Pressure coefficient field around the airfoil"];

    // ---------------- timeline ----------------
    const PH = { intro: [0, 2.6], sweep: [2.6, 4.6], glow: [4.6, 5.3], split: [5.3, 7.4], fly: [7.4, 9.9], swap: [9.9, 11.1] };
    const END = PH.swap[1];
    const u = (t, [a, b]) => clamp((t - a) / (b - a), 0, 1);
    model.updateMatrixWorld(true);
    const target0 = new THREE.Vector3(0, 0, 0);
    const P0 = new THREE.Vector3(-1.3, 0.62, 1.15), P1 = new THREE.Vector3(-0.6, 0.4, 0.74);
    const sectionPoint = () => model.localToWorld(new THREE.Vector3((le + te) / 2, Y, 0));


    function setPlanes(mat, locals, group) {
      mat.clippingPlanes = locals.map((p) => p.clone().applyMatrix4(group.matrixWorld));
    }

    function apply(t) {
      const a = ease(u(t, PH.intro)), b = ease(u(t, PH.sweep)), g = u(t, PH.glow), sp = ease(u(t, PH.split));
      const move = ease(clamp(u(t, PH.split) / 0.6, 0, 1)), fade = clamp((u(t, PH.split) - 0.55) / 0.45, 0, 1);
      const f = ease(u(t, PH.fly)), sw = ease(u(t, PH.swap));
      spin.rotation.y = lerp(-0.7, 0, a);
      outerGroup.position.y = -0.16 * move;
      scene.updateMatrixWorld(true);              // clipping planes and camera need the current matrices
      // cutting plane: from the wing tip to the station
      // at the station it closes onto the section line (instead of fading out: a large faint plane looked like a box)
      const k = ease(u(t, [PH.glow[0], PH.glow[1] - 0.1]));
      cutter.position.set(lerp(0.47, (le + te) / 2, k), lerp(-0.29, Y, b), 0);
      cutter.scale.set(lerp(1, chord / 0.46, k), lerp(1, 0.01, k), 1);
      cutter.visible = t > PH.sweep[0] && k < 1;
      planeMat.opacity = 0.26 * clamp(u(t, [PH.sweep[0], PH.sweep[0] + 0.4]), 0, 1);
      edgeMat.opacity = planeMat.opacity * 3 * (1 - k);
      // section outline and cap
      tubeMat.opacity = g * (1 - sw);
      capMat.opacity = 0.9 * g * (1 - sw);
      // split: the outer wing moves outboard and fades out
      const cut = t >= PH.split[0];
      outer.visible = outerDepth.visible = cut && fade < 1;
      outerMat.opacity = 1 - fade;
      bodyMat.clippingPlanes = []; bodyDepthMat.clippingPlanes = [];
      if (cut) {
        setPlanes(bodyMat, keepLocal, model); setPlanes(bodyDepthMat, keepLocal, model);
        setPlanes(outerMat, outerLocal, outerGroup); setPlanes(outerDepthMat, outerLocal, outerGroup);
      }
      // the aircraft becomes translucent gradually while the camera zooms on the section
      bodyMat.opacity = lerp(1, 0.16, f) * (1 - sw);
      const solid = bodyMat.opacity > 0.999;
      if (bodyMat.transparent === solid) { bodyMat.transparent = !solid; bodyMat.needsUpdate = true; }
      body.visible = bodyDepth.visible = bodyMat.opacity > 0.002;
      // airfoil of the database
      fillMat.opacity = sw; ribbonMat.opacity = sw; fieldMat.opacity = sw;
      const final = t >= PH.swap[0] + 0.4;
      root.classList.toggle("f22-final", final);
      if (title && title.textContent !== titles[+final]) title.textContent = titles[+final];
      // camera
      const S = sectionPoint();
      const P2 = S.clone().add(new THREE.Vector3(0, 0, 0.3));
      camera.position.copy(t < PH.fly[0] ? P0.clone().lerp(P1, a) : P1.clone().lerp(P2, f));
      camera.lookAt(target0.clone().lerp(S, f));
    }

    // compile the shaders of the later states now (clipping, transparent aircraft), so that the cut does not stall
    setPlanes(bodyMat, keepLocal, model); setPlanes(bodyDepthMat, keepLocal, model);
    setPlanes(outerMat, outerLocal, outerGroup); setPlanes(outerDepthMat, outerLocal, outerGroup);
    renderer.compile(scene, camera);
    bodyMat.transparent = true; bodyMat.needsUpdate = true; renderer.compile(scene, camera);
    bodyMat.transparent = false; bodyMat.needsUpdate = true;

    function resize() {
      const wpx = host.clientWidth, hpx = host.clientHeight;
      if (!wpx || !hpx) return;
      renderer.setSize(wpx, hpx, false);
      camera.aspect = wpx / hpx; camera.updateProjectionMatrix();
    }
    new ResizeObserver(resize).observe(host);
    resize();

    let t = frozen !== null ? frozen : reduced ? PH.glow[1] : 0;
    let playing = frozen === null && !reduced, visible = true, lastNow = null;
    new IntersectionObserver((e) => { visible = e.some((x) => x.isIntersecting); }).observe(root);
    const replay = root.querySelector(".f22-replay");
    // replay: available only when the animation has finished (or is paused at its static frame, reduced motion)
    if (!playing) replay.setAttribute("aria-label", "Play the animation");
    replay.addEventListener("click", () => {
      t = 0; playing = true; lastNow = null; replay.disabled = true;
      replay.setAttribute("aria-label", "Replay the animation");
    });

    function frame(now) {
      requestAnimationFrame(frame);
      if (!visible) { lastNow = null; return; }
      if (playing) {
        if (lastNow !== null) t += Math.min(0.05, (now - lastNow) / 1000);
        lastNow = now;
        if (t >= END) { t = END; playing = false; }
      }
      if (replay.disabled === !playing) replay.disabled = playing;
      apply(t);
      renderer.render(scene, camera);
    }
    root.classList.add("f22-ready");
    window.__f22redraw = () => { apply(t); renderer.render(scene, camera); };
    apply(t); renderer.render(scene, camera);   // first frame at once
    requestAnimationFrame(frame);
  }
};
