// Interactive demo of the Methods section: the MLP baseline of the paper predicts the C_p distribution of the flight
// condition chosen with the sliders (or on the map of the training conditions), in the browser. The network is
// evaluated with WebGL2 (one render pass per layer, float32), or with JavaScript on the CPU if WebGL2 or float render
// targets are not available. Data: src/model/data.js (docs/_scripts/model/export_mlp.py), loaded when the demo
// comes into view. Debugging: ?mlpcpu forces the CPU.
(function () {
  "use strict";
  const root = document.getElementById("mlp-demo");
  if (!root) return;
  root.classList.add("demo-js");

  const $ = (sel) => root.querySelector(sel);
  const status = $(".demo-status");
  const setStatus = (text) => { status.textContent = text; status.hidden = !text; };

  function loadData() {
    return new Promise((resolve, reject) => {
      if (window.MLP_DATA) return resolve(window.MLP_DATA);
      const s = document.createElement("script");
      s.src = root.dataset.src;
      s.onload = () => (window.MLP_DATA ? resolve(window.MLP_DATA) : reject(new Error("no data")));
      s.onerror = () => reject(new Error("could not load " + root.dataset.src));
      document.head.appendChild(s);
    });
  }
  const start = () => {
    setStatus("Loading the network…");
    loadData().then(build).catch((e) => {
      console.error(e);
      root.classList.add("demo-failed");
      setStatus("The demo could not be loaded. Try reloading the page.");
    });
  };
  if (!("IntersectionObserver" in window)) start();
  else {
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) { io.disconnect(); start(); }
    }, { rootMargin: "400px" });
    io.observe(root);
  }

  // ------------------------------------------------------------------------------------------- network
  function bytes(b64) {
    const bin = atob(b64), out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function halfToFloat(h) {
    const out = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) {
      const v = h[i], s = v & 0x8000 ? -1 : 1, e = (v >> 10) & 0x1f, f = v & 0x3ff;
      out[i] = e === 0 ? s * f * 5.960464477539063e-8 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15);
    }
    return out;
  }

  function parseNetwork(data) {
    const all = halfToFloat(new Uint16Array(bytes(data.weights).buffer));
    let at = 0;
    const layers = data.layers.map(([nout, nin], l) => {
      const W = all.subarray(at, at + nout * nin); at += nout * nin;
      const b = all.subarray(at, at + nout); at += nout;
      return { W, b, nin, nout, act: l < data.layers.length - 1 };
    });
    if (at !== all.length) throw new Error("unexpected size of the weights");
    const pts = new Float32Array(bytes(data.points).buffer);
    const N = pts.length / 2;
    // scaled inputs of every point: (x, z) fixed, (aoa, mach) set for each flight condition
    const { min, max, range } = data.inputs;
    const scale = (v, k) => (v - min[k]) / (max[k] - min[k]) * (range[1] - range[0]) + range[0];
    const X = new Float32Array(N * 4);
    for (let i = 0; i < N; i++) { X[4 * i] = scale(pts[2 * i], 0); X[4 * i + 1] = scale(pts[2 * i + 1], 1); }
    const setCondition = (mach, aoa) => {
      const a = scale(aoa, 2), m = scale(mach, 3);
      for (let i = 0; i < N; i++) { X[4 * i + 2] = a; X[4 * i + 3] = m; }
      return X;
    };
    return { layers, pts, N, X, setCondition, mean: data.output.mean, std: data.output.std };
  }

  // CPU: forward pass of the points ids[from:to] (scaled inputs X), C_p written to out. The points go in blocks of
  // four, so that every weight read is used four times; buffers of up to 64 points, reused between calls.
  const cpuBuffers = [];
  function cpuForward(net, X, ids, from, to, out) {
    const B = to - from, B4 = (B + 3) & ~3, width = Math.max(...net.layers.map((L) => L.nout));
    if (B > 64) throw new Error("at most 64 points per call");
    if (!cpuBuffers.length) cpuBuffers.push(new Float32Array(64 * width), new Float32Array(64 * width));
    let [h, z] = cpuBuffers;
    for (let p = 0; p < B4; p++) {               // the last block is completed with copies of the last point
      const i = ids[from + Math.min(p, B - 1)];
      for (let k = 0; k < 4; k++) h[4 * p + k] = X[4 * i + k];
    }
    for (const { W, b, nin, nout, act } of net.layers) {
      for (let p = 0; p < B4; p += 4) {
        const h0 = p * nin, h1 = h0 + nin, h2 = h1 + nin, h3 = h2 + nin, z0 = p * nout;
        for (let o = 0; o < nout; o++) {
          const wo = o * nin;
          let s0 = b[o], s1 = s0, s2 = s0, s3 = s0;
          for (let k = 0; k < nin; k++) {
            const w = W[wo + k];
            s0 += w * h[h0 + k]; s1 += w * h[h1 + k]; s2 += w * h[h2 + k]; s3 += w * h[h3 + k];
          }
          if (act) {                                 // ELU
            if (s0 < 0) s0 = Math.expm1(s0);
            if (s1 < 0) s1 = Math.expm1(s1);
            if (s2 < 0) s2 = Math.expm1(s2);
            if (s3 < 0) s3 = Math.expm1(s3);
          }
          z[z0 + o] = s0; z[z0 + nout + o] = s1; z[z0 + 2 * nout + o] = s2; z[z0 + 3 * nout + o] = s3;
        }
      }
      [h, z] = [z, h];
    }
    for (let p = 0; p < B; p++) out[ids[from + p]] = h[p] * net.std + net.mean;
  }

  // GPU (WebGL2). The points are taken in quads of four: each fragment computes four output neurons of the four
  // points of a quad (so that every weight read is used four times), and writes them to four render targets, one per
  // point of the quad. Activations: RGBA32F textures with four neurons per texel; target t holds the points 4 n + t of
  // the quads n, Q quads per texture row, and the group g of four neurons of quad q of a row is texel g * Q + q, so
  // that neighbouring fragments read the same weights and neighbouring activations. Weights and biases: RGBA16F
  // textures (they are float16 values, so they are exact). Computations in float32.
  function createGpu(net) {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 1;
    const gl = canvas.getContext("webgl2", { antialias: false, depth: false, stencil: false, alpha: false });
    if (!gl || !gl.getExtension("EXT_color_buffer_float") || gl.getParameter(gl.MAX_DRAW_BUFFERS) < 4) return null;
    const N = net.N, L = net.layers, Q = 32, R = Math.ceil(N / (4 * Q));
    const groups = (n) => Math.ceil(n / 4);
    const GI = groups(L[0].nin), GH = groups(L[0].nout), GO = groups(L[L.length - 1].nout);
    // the shaders assume this structure: inputs -> hidden layers of the same width -> one output
    if (GI !== 1 || GO !== 1 || L.some((l, i) => i > 0 && (groups(l.nin) !== GH || (i < L.length - 1 && groups(l.nout) !== GH)))) {
      return null;
    }
    if (Q * GH > gl.getParameter(gl.MAX_TEXTURE_SIZE)) return null;

    function texture(format, w, h, data) {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texStorage2D(gl.TEXTURE_2D, 1, format, w, h);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
      if (data) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.FLOAT, data);
      return t;
    }
    function target(textures) {
      const fb = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      textures.forEach((t, k) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + k, gl.TEXTURE_2D, t, 0));
      gl.drawBuffers(textures.map((_, k) => gl.COLOR_ATTACHMENT0 + k));
      return gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE ? fb : null;
    }
    const quad = (w) => [0, 1, 2, 3].map(() => texture(gl.RGBA32F, w, R));

    // weights: layer l, output group g, input group j -> texels (4 j + r, row0[l] + g) = W[4 g + r, 4 j .. 4 j + 3]
    const row0 = [];
    let rows = 0;
    for (const l of L) { row0.push(rows); rows += groups(l.nout); }
    const wData = new Float32Array(4 * GH * rows * 4), bData = new Float32Array(GH * L.length * 4);
    L.forEach(({ W, b, nin, nout }, l) => {
      for (let o = 0; o < nout; o++) {
        const g = o >> 2, r = o & 3;
        for (let k = 0; k < nin; k++) wData[(((row0[l] + g) * GH + (k >> 2)) * 4 + r) * 4 + (k & 3)] = W[o * nin + k];
        bData[(l * GH + g) * 4 + r] = b[o];
      }
    });
    const wTex = texture(gl.RGBA16F, 4 * GH, rows, wData), bTex = texture(gl.RGBA16F, GH, L.length, bData);
    const inTex = quad(Q), act = [quad(Q * GH), quad(Q * GH)], outTex = texture(gl.RGBA32F, Q, R);
    const fbs = [target(act[0]), target(act[1]), target([outTex])];
    if (fbs.some((f) => !f)) return null;

    const vs = `#version 300 es
      void main() { vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)); gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0); }`;
    // GI, GO: groups of four input and output neurons; LAST: output layer (no activation, the four points of the
    // quad in one texel)
    const fs = (gi, go, last) => `#version 300 es
      precision highp float; precision highp int; precision highp sampler2D;
      #define GI ${gi}
      #define GO ${go}
      #define Q ${Q}
      uniform sampler2D uIn0, uIn1, uIn2, uIn3, uW, uB;
      uniform int uRow0, uLayer;
      ${last ? "out vec4 o0;" : "layout(location = 0) out vec4 o0; layout(location = 1) out vec4 o1; layout(location = 2) out vec4 o2; layout(location = 3) out vec4 o3;"}
      vec4 elu(vec4 s) { return max(s, 0.0) + exp(min(s, 0.0)) - 1.0; }
      void main() {
        ivec2 c = ivec2(gl_FragCoord.xy);
        int g = c.x / Q, q = c.x - g * Q, row = uRow0 + g;
        vec4 b = texelFetch(uB, ivec2(g, uLayer), 0), s0 = b, s1 = b, s2 = b, s3 = b;
        for (int j = 0; j < GI; j++) {
          ivec2 a = ivec2(j * Q + q, c.y);
          int k = 4 * j;
          mat4 w = mat4(texelFetch(uW, ivec2(k, row), 0), texelFetch(uW, ivec2(k + 1, row), 0),
                        texelFetch(uW, ivec2(k + 2, row), 0), texelFetch(uW, ivec2(k + 3, row), 0));
          s0 += texelFetch(uIn0, a, 0) * w; s1 += texelFetch(uIn1, a, 0) * w;
          s2 += texelFetch(uIn2, a, 0) * w; s3 += texelFetch(uIn3, a, 0) * w;
        }
        ${last ? "o0 = vec4(s0.x, s1.x, s2.x, s3.x);" : "o0 = elu(s0); o1 = elu(s1); o2 = elu(s2); o3 = elu(s3);"}
      }`;
    function shader(type, src) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    }
    const vshader = shader(gl.VERTEX_SHADER, vs);
    function program(src) {
      const p = gl.createProgram();
      gl.attachShader(p, vshader);
      gl.attachShader(p, shader(gl.FRAGMENT_SHADER, src));
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      gl.useProgram(p);
      ["uIn0", "uIn1", "uIn2", "uIn3", "uW", "uB"].forEach((n, k) => gl.uniform1i(gl.getUniformLocation(p, n), k));
      return { p, row0: gl.getUniformLocation(p, "uRow0"), layer: gl.getUniformLocation(p, "uLayer") };
    }
    const progs = { first: program(fs(GI, GH, false)), hidden: program(fs(GH, GH, false)), last: program(fs(GH, GO, true)) };
    gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, wTex);
    gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, bTex);
    gl.bindVertexArray(gl.createVertexArray());
    gl.disable(gl.DITHER); gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST);
    const pbo = gl.createBuffer();
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
    gl.bufferData(gl.PIXEL_PACK_BUFFER, Q * R * 16, gl.STREAM_READ);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    const inData = [0, 1, 2, 3].map(() => new Float32Array(Q * R * 4)), readBuf = new Float32Array(Q * R * 4);
    if (gl.getError() !== gl.NO_ERROR) return null;

    // one prediction: all the layers, then an asynchronous read of the output (fence), so that the page is not
    // blocked while the GPU works
    function run(X, out) {
      for (let n = 0; n < N; n++) {                  // point n = 4 Q + t: texel Q of the input texture t
        const d = inData[n & 3], o = 4 * (n >> 2);
        d[o] = X[4 * n]; d[o + 1] = X[4 * n + 1]; d[o + 2] = X[4 * n + 2]; d[o + 3] = X[4 * n + 3];
      }
      inTex.forEach((t, k) => {
        gl.activeTexture(gl.TEXTURE0 + k); gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, Q, R, gl.RGBA, gl.FLOAT, inData[k]);
      });
      let src = inTex;
      L.forEach((l, i) => {
        const last = i === L.length - 1, pr = i === 0 ? progs.first : last ? progs.last : progs.hidden;
        gl.useProgram(pr.p);
        gl.uniform1i(pr.row0, row0[i]); gl.uniform1i(pr.layer, i);
        src.forEach((t, k) => { gl.activeTexture(gl.TEXTURE0 + k); gl.bindTexture(gl.TEXTURE_2D, t); });
        gl.bindFramebuffer(gl.FRAMEBUFFER, last ? fbs[2] : fbs[i % 2]);
        gl.viewport(0, 0, last ? Q : Q * GH, R);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        src = act[i % 2];
      });
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
      gl.readPixels(0, 0, Q, R, gl.RGBA, gl.FLOAT, 0);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      return new Promise((resolve, reject) => {
        (function poll() {
          if (gl.isContextLost()) return reject(new Error("WebGL context lost"));
          const st = gl.clientWaitSync(sync, 0, 0);
          if (st === gl.TIMEOUT_EXPIRED) return void setTimeout(poll, 1);
          gl.deleteSync(sync);
          if (st === gl.WAIT_FAILED) return reject(new Error("WebGL wait failed"));
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
          gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, readBuf);
          gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
          for (let n = 0; n < N; n++) out[n] = readBuf[n] * net.std + net.mean;   // texel Q: points 4 Q .. 4 Q + 3
          resolve(out);
        })();
      });
    }
    return { run };
  }

  // ------------------------------------------------------------------------------------------- page
  function build(data) {
    const net = parseNetwork(data);
    const N = net.N, te = data.trailingEdge, pts = net.pts;
    const GAMMA = 1.4, MACH = [0.3, 1.5], AOA = [0, 5];

    // geometry: x / c of every point, and the normals of the panels of the closed contour (as in utils.py of the
    // baselines: pressure contribution to the lift, drag and pitching moment, about the quarter chord)
    let xmin = Infinity, xmax = -Infinity;
    for (let i = 0; i < N; i++) { xmin = Math.min(xmin, pts[2 * i]); xmax = Math.max(xmax, pts[2 * i]); }
    const chord = xmax - xmin, xc = new Float32Array(N);
    for (let i = 0; i < N; i++) xc[i] = (pts[2 * i] - xmin) / chord;
    let area = 0;
    for (let i = 0; i < N; i++) {
      const j = (i + 1) % N;
      area += pts[2 * i] * pts[2 * j + 1] - pts[2 * j] * pts[2 * i + 1];
    }
    const orient = Math.sign(area), xref = pts[0] + 0.25 * chord, zref = pts[1];
    function coefficients(cp, aoa) {
      let fx = 0, fz = 0, m = 0;
      for (let i = 0; i < N; i++) {
        const j = (i + 1) % N, c = 0.5 * (cp[i] + cp[j]);
        const dx = pts[2 * j] - pts[2 * i], dz = pts[2 * j + 1] - pts[2 * i + 1];
        const Fx = -c * orient * dz, Fz = c * orient * dx;
        fx += Fx; fz += Fz;
        m += (0.5 * (pts[2 * i + 1] + pts[2 * j + 1]) - zref) * Fx - (0.5 * (pts[2 * i] + pts[2 * j]) - xref) * Fz;
      }
      const cx = fx / chord, cz = fz / chord, a = aoa * Math.PI / 180;
      return { cl: cz * Math.cos(a) - cx * Math.sin(a), cd: cx * Math.cos(a) + cz * Math.sin(a), cm: m / (chord * chord) };
    }
    const criticalCp = (M) => 2 / (GAMMA * M * M) * (((2 + (GAMMA - 1) * M * M) / (GAMMA + 1)) ** (GAMMA / (GAMMA - 1)) - 1);

    // surfaces in contour order: upper from the leading edge (0) to the trailing edge (te), lower back to the LE
    const upper = Int32Array.from({ length: te + 1 }, (_, i) => i);
    const lower = Int32Array.from({ length: N - te + 1 }, (_, i) => (te + i) % N);

    // ---------------- state and engine ----------------
    const state = { mach: 0.85, aoa: 2.0 };
    let shown = null;          // { cp, valid (CPU, partial), mach, aoa }
    let engine = null, wanted = null, busy = false;
    const cpuOnly = new URLSearchParams(location.search).has("mlpcpu");

    function makeCpu() {
      // points in an order that refines the curves progressively: every 64th point first, then every 32nd...
      const order = [], seen = new Uint8Array(N);
      for (let s = 64; s >= 1; s >>= 1) {
        for (let i = 0; i < N; i += s) if (!seen[i]) { seen[i] = 1; order.push(i); }
        if (s === 64 && !seen[te]) { seen[te] = 1; order.push(te); }
        if (s === 64 && !seen[N - 1]) { seen[N - 1] = 1; order.push(N - 1); }
      }
      const ids = Int32Array.from(order), first = Math.ceil(N / 64) + 2;
      // yield to the page between slices of work (a message is not delayed like nested timeouts)
      const channel = new MessageChannel(), queue = [];
      channel.port1.onmessage = () => queue.shift()();
      const yieldThen = (f) => { queue.push(f); channel.port2.postMessage(0); };
      return {
        name: "JavaScript (CPU)",
        predict(c, partial) {
          const X = net.setCondition(c.mach, c.aoa), cp = new Float32Array(N), valid = new Uint8Array(N);
          let done = 0;
          return new Promise((resolve) => {
            (function slice() {
              const t0 = performance.now();
              while (done < N && performance.now() - t0 < 25) {
                const to = Math.min(N, done + 32);
                cpuForward(net, X, ids, done, to, cp);
                for (let k = done; k < to; k++) valid[ids[k]] = 1;
                done = to;
              }
              if (done >= first) {
                partial({ cp, valid: done < N ? valid : null }, done / N);
                if (done < N && wanted) return resolve(null);        // a newer condition: stop here
              }
              if (done < N) yieldThen(slice); else resolve(cp);
            })();
          });
        },
      };
    }

    function makeEngine() {
      if (!cpuOnly) {
        try {
          const gpu = createGpu(net);
          if (gpu) {
            return {
              name: "WebGL (GPU)",
              predict: (c) => gpu.run(net.setCondition(c.mach, c.aoa), new Float32Array(N)),
              check(cp, c) {
                // compare a sample of points with the CPU (a broken driver must not show wrong curves)
                const ids = Int32Array.from({ length: 33 }, (_, k) => Math.min(N - 1, k * 256));
                const ref = new Float32Array(N);
                cpuForward(net, net.setCondition(c.mach, c.aoa), ids, 0, ids.length, ref);
                return ids.every((i) => Math.abs(ref[i] - cp[i]) < 2e-3);
              },
            };
          }
        } catch (e) { console.warn("MLP demo: WebGL not available", e); }
      }
      return makeCpu();
    }

    function request() {
      wanted = { mach: state.mach, aoa: state.aoa };
      if (!busy) pump();
    }
    async function pump() {
      busy = true;
      while (wanted) {
        const c = wanted;
        wanted = null;
        const t0 = performance.now();
        let cp;
        try {
          cp = await engine.predict(c, (p, frac) => { shown = { ...p, ...c }; perfText(null, frac); redraw(); });
          if (cp && engine.check) {
            const ok = engine.check(cp, c);
            delete engine.check;
            if (!ok) throw new Error("the GPU results differ from the CPU");
          }
        } catch (e) {
          console.warn("MLP demo: switching to the CPU", e);
          engine = makeCpu();
          wanted = wanted || c;
          continue;
        }
        if (!cp) continue;                                           // stopped for a newer condition
        const ms = performance.now() - t0;
        shown = { cp, valid: null, ...c };
        perfText(ms, 1);
        const coef = updateStats();
        redraw();
        // each complete prediction is also published as an event of the demo element (used by the tests)
        root.dispatchEvent(new CustomEvent("mlpprediction", { detail: { ...c, cp, ms, engine: engine.name, ...coef } }));
      }
      busy = false;
    }

    // ---------------- controls ----------------
    const sliders = { mach: $("#mlp-mach"), aoa: $("#mlp-aoa") };
    const numbers = { mach: $("#mlp-mach-value"), aoa: $("#mlp-aoa-value") };
    const digits = { mach: 2, aoa: 2 };
    function set(key, value, from) {
      const lim = key === "mach" ? MACH : AOA;
      state[key] = Math.min(lim[1], Math.max(lim[0], isFinite(value) ? value : state[key]));
      if (from !== sliders[key]) sliders[key].value = state[key];
      if (from !== numbers[key]) numbers[key].value = state[key].toFixed(digits[key]);
      sliders[key].style.setProperty("--fill", ((state[key] - lim[0]) / (lim[1] - lim[0]) * 100).toFixed(2) + "%");
    }
    for (const key of ["mach", "aoa"]) {
      sliders[key].addEventListener("input", () => { set(key, parseFloat(sliders[key].value), sliders[key]); changed(); });
      numbers[key].addEventListener("change", () => { set(key, parseFloat(numbers[key].value)); changed(); });
      numbers[key].addEventListener("input", () => {
        const v = parseFloat(numbers[key].value), lim = key === "mach" ? MACH : AOA;
        if (isFinite(v) && v >= lim[0] && v <= lim[1]) { set(key, v, numbers[key]); changed(); }
      });
      set(key, state[key]);
    }
    function changed() { drawMap(); request(); }

    // ---------------- map of the flight conditions (SVG) ----------------
    const map = $(".demo-map");
    const NS = "http://www.w3.org/2000/svg";
    const MW = 260, MH = 206, ml = 36, mr = 10, mt = 16, mb = 34;
    const mx = (M) => ml + (M - 0.25) / 1.3 * (MW - ml - mr);
    const my = (a) => mt + (5.25 - a) / 5.5 * (MH - mt - mb);
    function el(name, attrs, parent) {
      const e = document.createElementNS(NS, name);
      for (const k in attrs) e.setAttribute(k, attrs[k]);
      (parent || map).appendChild(e);
      return e;
    }
    map.setAttribute("viewBox", `0 0 ${MW} ${MH}`);
    el("rect", { x: mx(MACH[0]), y: my(AOA[1]), width: mx(MACH[1]) - mx(MACH[0]), height: my(AOA[0]) - my(AOA[1]), class: "map-box" });
    for (const M of [0.3, 0.6, 0.9, 1.2, 1.5]) {
      el("text", { x: mx(M), y: MH - mb + 14, class: "map-tick", "text-anchor": "middle" }).textContent = M.toFixed(1);
    }
    for (const a of [0, 1, 2, 3, 4, 5]) {
      el("text", { x: ml - 6, y: my(a) + 3.5, class: "map-tick", "text-anchor": "end" }).textContent = a;
    }
    el("line", { x1: mx(1), x2: mx(1), y1: my(AOA[1]), y2: my(AOA[0]), class: "map-sonic" });
    el("text", { x: mx(1), y: my(AOA[1]) - 4, class: "map-note", "text-anchor": "middle" }).textContent = "M = 1";
    const xl = el("text", { x: (ml + MW - mr) / 2, y: MH - 4, class: "map-label", "text-anchor": "middle" });
    xl.innerHTML = "M<tspan baseline-shift=\"sub\" font-size=\"75%\">∞</tspan>";
    el("text", { x: 11, y: (mt + MH - mb) / 2, class: "map-label", "text-anchor": "middle",
                 transform: `rotate(-90 11 ${(mt + MH - mb) / 2})` }).textContent = "α (°)";
    const dots = el("g", { class: "map-dots" });
    for (const [M, a] of data.conditions) el("circle", { cx: mx(M).toFixed(1), cy: my(a).toFixed(1), r: 2.2 }, dots);
    const cross = el("g", { class: "map-cross" });
    const hl = el("line", { x1: mx(MACH[0]), x2: mx(MACH[1]) }, cross), vl = el("line", { y1: my(AOA[1]), y2: my(AOA[0]) }, cross);
    const marker = el("circle", { r: 6, class: "map-marker" });
    function drawMap() {
      const x = mx(state.mach), y = my(state.aoa);
      hl.setAttribute("y1", y); hl.setAttribute("y2", y); vl.setAttribute("x1", x); vl.setAttribute("x2", x);
      marker.setAttribute("cx", x); marker.setAttribute("cy", y);
    }
    let dragging = null;
    function fromMap(e) {
      const r = map.getBoundingClientRect();
      const u = (e.clientX - r.left) / r.width * MW, v = (e.clientY - r.top) / r.height * MH;
      const M = 0.25 + (u - ml) / (MW - ml - mr) * 1.3, a = 5.25 - (v - mt) / (MH - mt - mb) * 5.5;
      set("mach", Math.round(M / 0.01) * 0.01);
      set("aoa", Math.round(a / 0.05) * 0.05);
      changed();
    }
    map.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      dragging = e.pointerId; map.setPointerCapture(e.pointerId); map.classList.add("map-dragging"); fromMap(e);
    });
    map.addEventListener("pointermove", (e) => { if (e.pointerId === dragging) fromMap(e); });
    const endDrag = () => { dragging = null; map.classList.remove("map-dragging"); };
    map.addEventListener("pointerup", endDrag);
    map.addEventListener("pointercancel", endDrag);

    // ---------------- C_p plot (canvas) ----------------
    const canvas = $(".demo-plot canvas"), ctx = canvas.getContext("2d"), tip = $(".demo-tip");
    const C = { ink: "#14161a", soft: "#4a4f57", line: "#9aa0a8", grid: "#e3e5e0", blue: "#2f6fd6", orange: "#e8650a" };
    const YLIM = [-2.4, 1.2];                                       // C_p, reversed axis (suction up)
    const FONT = '-apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif';
    let box = null, hover = null, frame = 0;
    const fmt = (v, d) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(d);
    const redraw = () => { if (!frame) frame = requestAnimationFrame(() => { frame = 0; draw(); }); };
    // text with a subscript (and an optional superscript), e.g. C_p*, right-aligned at x
    function subText(main, sub, sup, x, y, size) {
      const big = `${size}px ${FONT}`, small = `${size * 0.72}px ${FONT}`;
      ctx.textAlign = "left";
      ctx.font = big; const a = ctx.measureText(main).width, c = sup ? ctx.measureText(sup).width : 0;
      ctx.font = small; const b = ctx.measureText(sub).width;
      const x0 = x - a - b - c;
      ctx.font = big; ctx.fillText(main, x0, y);
      if (sup) ctx.fillText(sup, x0 + a + b, y);
      ctx.font = small; ctx.fillText(sub, x0 + a, y + size * 0.28);
    }

    function draw() {
      const w = canvas.clientWidth, h = canvas.clientHeight;
      if (!w || !h) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 3);
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const small = w < 420;
      box = { x: small ? 56 : 62, y: 12, w: 0, h: 0 };
      box.w = w - box.x - 14; box.h = h - box.y - 40;
      const px = (x) => box.x + x * box.w, py = (cp) => box.y + (cp - YLIM[0]) / (YLIM[1] - YLIM[0]) * box.h;
      // grid, ticks and labels
      ctx.font = `11.5px ${FONT}`; ctx.lineWidth = 1;
      ctx.fillStyle = C.soft; ctx.strokeStyle = C.grid;
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      for (const t of [0, 0.25, 0.5, 0.75, 1]) {
        const u = Math.round(px(t)) + 0.5;
        ctx.beginPath(); ctx.moveTo(u, box.y); ctx.lineTo(u, box.y + box.h); ctx.stroke();
        ctx.fillText(String(t), u, box.y + box.h + 6);
      }
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      for (let t = -2; t <= 1; t += 0.5) {
        const v = Math.round(py(t)) + 0.5;
        ctx.beginPath(); ctx.moveTo(box.x, v); ctx.lineTo(box.x + box.w, v); ctx.stroke();
        ctx.fillText((t < 0 ? "−" : "") + String(Math.abs(t)), box.x - 7, v);
      }
      ctx.strokeStyle = C.line;
      ctx.strokeRect(Math.round(box.x) + 0.5, Math.round(box.y) + 0.5, Math.round(box.w), Math.round(box.h));
      ctx.fillStyle = C.ink; ctx.font = `13px ${FONT}`; ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
      ctx.fillText("x / c", box.x + box.w / 2, h - 6);
      ctx.save();
      ctx.translate(small ? 10 : 16, box.y + box.h / 2); ctx.rotate(-Math.PI / 2);
      subText("C", "p", "", 6, 4, 13);
      ctx.restore();

      ctx.save();
      ctx.beginPath(); ctx.rect(box.x, box.y, box.w, box.h); ctx.clip();
      if (shown && shown.mach < 1) {                                  // critical C_p (local Mach number 1)
        const cps = criticalCp(shown.mach);
        if (cps > YLIM[0]) {
          const v = py(cps);
          ctx.strokeStyle = C.soft; ctx.lineWidth = 1; ctx.setLineDash([6, 3, 1.5, 3]);
          ctx.beginPath(); ctx.moveTo(box.x, v); ctx.lineTo(box.x + box.w, v); ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = C.soft; ctx.textBaseline = "alphabetic";
          subText("C", "p", "*", box.x + box.w - 5, v - 6, 11.5);
        }
      }
      if (shown) {
        const { cp, valid } = shown;
        for (const [ids, col, dash] of [[lower, C.orange, [5, 3]], [upper, C.blue, []]]) {
          ctx.strokeStyle = col; ctx.lineWidth = 1.8; ctx.lineJoin = "round"; ctx.setLineDash(dash);
          ctx.beginPath();
          let first = true;
          for (let k = 0; k < ids.length; k++) {
            const i = ids[k];
            if (valid && !valid[i]) continue;
            const u = px(xc[i]), v = py(Math.max(YLIM[0] - 1, Math.min(YLIM[1] + 1, cp[i])));
            if (first) { ctx.moveTo(u, v); first = false; } else ctx.lineTo(u, v);
          }
          ctx.stroke();
        }
        ctx.setLineDash([]);
        if (hover !== null) drawHover(px, py);
      }
      ctx.restore();
    }

    // value under the pointer: nearest point of each surface at that x / c
    function nearest(ids, x) {
      let lo = 0, hi = ids.length - 1;
      const up = xc[ids[hi]] > xc[ids[0]];
      while (hi - lo > 1) {
        const mid = (lo + hi) >> 1;
        if ((xc[ids[mid]] < x) === up) lo = mid; else hi = mid;
      }
      return Math.abs(xc[ids[lo]] - x) < Math.abs(xc[ids[hi]] - x) ? ids[lo] : ids[hi];
    }
    function drawHover(px, py) {
      const { cp } = shown, x = hover;
      const iu = nearest(upper, x), il = nearest(lower, x);
      const u = Math.round(px(x)) + 0.5;
      ctx.strokeStyle = "rgba(20,22,26,0.35)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(u, box.y); ctx.lineTo(u, box.y + box.h); ctx.stroke();
      for (const [i, col] of [[il, C.orange], [iu, C.blue]]) {
        ctx.fillStyle = col; ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(px(xc[i]), py(cp[i]), 4, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      }
      tip.innerHTML = `<span>x/c = ${x.toFixed(3)}</span><span class="tip-upper">upper ${fmt(cp[iu], 3)}</span>` +
                      `<span class="tip-lower">lower ${fmt(cp[il], 3)}</span>`;
      tip.hidden = false;
      const tw = tip.offsetWidth;
      tip.style.left = (u + 12 + tw <= box.x + box.w ? u + 12 : u - 12 - tw) + "px";
      tip.style.top = box.y + 8 + "px";
    }
    canvas.addEventListener("pointermove", (e) => {
      if (!box || !shown) return;
      const r = canvas.getBoundingClientRect(), x = (e.clientX - r.left - box.x) / box.w;
      const inside = x >= 0 && x <= 1 && e.clientY - r.top >= box.y && e.clientY - r.top <= box.y + box.h;
      hover = inside ? x : null;
      if (!inside) tip.hidden = true;
      redraw();
    });
    canvas.addEventListener("pointerleave", () => { hover = null; tip.hidden = true; redraw(); });

    // ---------------- results ----------------
    const out = { regime: $("#mlp-regime"), cl: $("#mlp-cl"), cd: $("#mlp-cd"), cm: $("#mlp-cm"), perf: $(".demo-perf") };
    function updateStats() {
      const { cp, mach, aoa } = shown;
      let min = Infinity;
      for (let i = 0; i < N; i++) min = Math.min(min, cp[i]);
      // flight regime as in the paper: supersonic freestream, or a locally supersonic point (C_p < C_p*)
      const regime = mach > 1 ? "Supersonic" : min < criticalCp(mach) ? "Transonic" : "Subsonic";
      out.regime.textContent = regime;
      out.regime.className = "regime-tag regime-" + regime.toLowerCase();
      const k = coefficients(cp, aoa);
      out.cl.textContent = fmt(k.cl, 3); out.cd.textContent = fmt(k.cd, 4); out.cm.textContent = fmt(k.cm, 4);
      return { regime, ...k };
    }
    function perfText(ms, frac) {
      if (ms === null) {
        out.perf.textContent = `Computing on the CPU… ${Math.round(frac * 100)}% of the points`;
        return;
      }
      out.perf.textContent = `${N.toLocaleString("en-US")} points predicted in ${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms ` +
                             `· ${engine.name}`;
    }

    // caption: the numbers of the exported network
    const fill = { params: data.params.toLocaleString("en-US"), seed: String(data.seed), conditions: String(data.conditions.length) };
    if (data.testRmse) {
      const e = Math.floor(Math.log10(data.testRmse));
      fill.rmse = `${(data.testRmse / 10 ** e).toFixed(2)}&times;10<sup>&minus;${-e}</sup>`;
    }
    document.querySelectorAll("[data-mlp]").forEach((s) => { if (fill[s.dataset.mlp]) s.innerHTML = fill[s.dataset.mlp]; });

    new ResizeObserver(() => draw()).observe(canvas);
    drawMap();
    setStatus("");
    root.classList.add("demo-ready");
    engine = makeEngine();
    request();
  }
})();
