// =================================================================
// Grey camera texture for the Reality view's fitted wall panels.
// Pure (no THREE / DOM) so node can test it; reality-mode.js decodes the
// JPEGs and uploads the result. Only sampled while the robot is parked,
// because GUI frames carry no capture time. Display only.
//
// CAMERAS: pose (R columns = optical axes, p) in base_footprint, from
// config/camera_lidar_extrinsics_2026-11-20.json, the per-camera intrinsics
// files and, for Front, the OAK CAM_B EEPROM transform (the GUI "Front"
// stream is the left mono camera). Rear is left out: its 16:10 stream is not
// the 16:9 crop it was calibrated in. Re-generate after moving a camera.
// =================================================================
(function (root) {
    'use strict';
    const CAMERAS = {
        Front: {"model": "rational", "w": 640, "h": 400, "f": [284.3504943847656, 284.2752685546875], "c": [325.84307861328125, 192.70175170898438], "d": [5.347995758056641, 1.7246882915496826, 6.769465107936412e-05, 1.2934595361002721e-05, 0.03138555958867073, 5.7134575843811035, 3.3711419105529785, 0.24701209366321564], "R": [[-8.9e-05, 0.018785, 0.999824], [-0.998592, -0.053044, 0.000907], [0.053052, -0.998415, 0.018763]], "p": [0.3125, 0.0466, 0.2117]},
        Left: {"model": "fisheye", "w": 1280, "h": 800, "f": [891.1249279820597, 890.8593950569505], "c": [690.6064922327486, 381.4082620894154], "d": [-0.09544822898820629, 0.00027729410106152116, 0.0139560903422586, -0.019877235876084146], "R": [[0.99993, -0.011013, 0.004336], [-0.002349, 0.174465, 0.984661], [-0.0116, -0.984602, 0.174427]], "p": [0.0029, 0.0566, 0.1962]},
        Right: {"model": "fisheye", "w": 1280, "h": 800, "f": [696.259661081453, 696.3477494832784], "c": [672.493051149089, 452.4584132655384], "d": [-0.039448347036245925, -0.025242688834537716, 0.027075143730046637, -0.014533836503079574], "R": [[-0.999678, -0.003021, -0.025191], [0.025352, -0.158003, -0.987113], [-0.000998, -0.987434, 0.158029]], "p": [-0.0018, -0.0401, 0.2042]}
    };
    const TEXEL = 0.04, W = 192, H = 64;          // 7.68 x 2.56 m per wall
    const MAX_RANGE = 4.5, MAX_THETA = 0.96;      // m, rad off the optical axis
    const ZW = 64, ZH = 40, OCCLUDE_M = 0.25;     // coarse depth buffer

    // Base-frame point -> [u, v] in 0..1 image units and depth along the ray, or null.
    function project(cam, x, y, z, out) {
        const dx = x - cam.p[0], dy = y - cam.p[1], dz = z - cam.p[2], R = cam.R;
        const cx = R[0][0]*dx + R[1][0]*dy + R[2][0]*dz;
        const cy = R[0][1]*dx + R[1][1]*dy + R[2][1]*dz;
        const cz = R[0][2]*dx + R[1][2]*dy + R[2][2]*dz;
        if (cz < 0.1) return null;
        const a = cx / cz, b = cy / cz, r = Math.hypot(a, b), th = Math.atan(r);
        if (th > MAX_THETA) return null;
        const d = cam.d;
        let u, v;
        if (cam.model === 'fisheye') {
            const t2 = th*th, s = r > 1e-9 ? th*(1 + t2*(d[0] + t2*(d[1] + t2*(d[2] + t2*d[3])))) / r : 1;
            u = a*s; v = b*s;
        } else {                                  // OpenCV rational k1 k2 p1 p2 k3 k4 k5 k6
            const q = r*r, s = (1 + q*(d[0] + q*(d[1] + q*d[4]))) / (1 + q*(d[5] + q*(d[6] + q*d[7])));
            u = a*s + 2*d[2]*a*b + d[3]*(q + 2*a*a);
            v = b*s + d[2]*(q + 2*b*b) + 2*d[3]*a*b;
        }
        u = (cam.f[0]*u + cam.c[0]) / cam.w; v = (cam.f[1]*v + cam.c[1]) / cam.h;
        if (!(u > .005 && u < .995 && v > .005 && v < .995)) return null;
        out[0] = u; out[1] = v; out[2] = Math.hypot(dx, dy, dz);
        return out;
    }

    function depthBuffer(cam, cells) {
        const z = new Float32Array(ZW * ZH).fill(Infinity), o = [0, 0, 0];
        for (const c of cells) {
            if (!project(cam, c.x, c.y, c.z, o)) continue;
            const iu = Math.floor(o[0]*ZW), iv = Math.floor(o[1]*ZH);
            for (let j = Math.max(0, iv-1); j <= Math.min(ZH-1, iv+1); j++)
                for (let i = Math.max(0, iu-1); i <= Math.min(ZW-1, iu+1); i++)
                    if (o[2] < z[j*ZW+i]) z[j*ZW+i] = o[2];
        }
        return z;
    }

    // One wall's texture, anchored on a line in odom (metres).
    function create(wall, pose) {
        const c = Math.cos(pose.yaw), s = Math.sin(pose.yaw);
        const P = e => [pose.x + c*wall['x'+e] - s*wall['y'+e], pose.y + s*wall['x'+e] + c*wall['y'+e]];
        const a = P(0), b = P(1), n = Math.hypot(b[0]-a[0], b[1]-a[1]);
        const ux = (b[0]-a[0])/n, uy = (b[1]-a[1])/n, half = W*TEXEL/2;
        return {ox: (a[0]+b[0])/2 - ux*half, oy: (a[1]+b[1])/2 - uy*half, ux, uy,
                value: new Float32Array(W*H), score: new Float32Array(W*H), rgba: new Uint8Array(W*H*4), filled: 0, revision: 0};
    }

    // u coordinate (0..1) of a base-frame point on the texture's line.
    function along(tex, x, y, pose) {
        const c = Math.cos(pose.yaw), s = Math.sin(pose.yaw);
        return ((pose.x + c*x - s*y - tex.ox)*tex.ux + (pose.y + s*x + c*y - tex.oy)*tex.uy) / (W*TEXEL);
    }

    // True when the fitted wall still lies on the texture's line.
    function matches(tex, wall, pose) {
        const c = Math.cos(pose.yaw), s = Math.sin(pose.yaw);
        return [0, 1].every(e => {
            const X = pose.x + c*wall['x'+e] - s*wall['y'+e] - tex.ox, Y = pose.y + s*wall['x'+e] + c*wall['y'+e] - tex.oy;
            return Math.abs(X*tex.uy - Y*tex.ux) < .15;
        });
    }

    // frames: {role: {data (grey bytes), w, h}}, cells: base-frame voxels, pose: odom (m, rad).
    function bake(tex, wall, pose, frames, depth) {
        const u0 = along(tex, wall.x0, wall.y0, pose), u1 = along(tex, wall.x1, wall.y1, pose), o = [0, 0, 0];
        if (Math.abs(u1 - u0) < 1e-6) return;
        const lo = Math.max(0, Math.ceil(Math.min(u0, u1)*W)), hi = Math.min(W-1, Math.floor(Math.max(u0, u1)*W));
        const len = Math.hypot(wall.x1-wall.x0, wall.y1-wall.y0);
        const nx = -(wall.y1-wall.y0)/len, ny = (wall.x1-wall.x0)/len;
        for (let i = lo; i <= hi; i++) {
            const f = ((i+.5)/W - u0) / (u1 - u0);
            if (f < 0 || f > 1) continue;
            const x = wall.x0 + f*(wall.x1-wall.x0), y = wall.y0 + f*(wall.y1-wall.y0);
            for (let j = 0; j < H && (j+.5)*TEXEL < wall.top; j++) {
                const z = (j+.5)*TEXEL, k = j*W+i;
                let best = 0, val = 0;
                for (const role in frames) {
                    const cam = CAMERAS[role];
                    if (!project(cam, x, y, z, o) || o[2] > MAX_RANGE) continue;
                    if (depth[role][Math.floor(o[1]*ZH)*ZW + Math.floor(o[0]*ZW)] < o[2] - OCCLUDE_M) continue;
                    const score = Math.abs((x-cam.p[0])*nx + (y-cam.p[1])*ny) / (o[2]*o[2] + .25);
                    if (score <= best) continue;
                    const im = frames[role];
                    best = score;
                    val = im.gain * im.data[Math.floor(o[1]*im.h)*im.w + Math.floor(o[0]*im.w)];
                }
                // Keep the better view; blend similar ones so noise settles.
                if (!best || best < .7*tex.score[k]) continue;
                if (!tex.score[k]) tex.filled++;
                tex.value[k] = tex.score[k] && best < 1.4*tex.score[k] ? tex.value[k] + .3*(val-tex.value[k]) : val;
                tex.score[k] = Math.max(best, tex.score[k]);
                tex.rgba[4*k] = tex.rgba[4*k+1] = tex.rgba[4*k+2] = Math.max(0, Math.min(255, tex.value[k]));
                tex.rgba[4*k+3] = 255;
            }
        }
        tex.revision++;
    }

    // Cameras differ a lot in exposure: bring each frame's median to mid grey.
    function grey(rgba, w, h) {
        const data = new Uint8Array(w*h), hist = new Uint32Array(256);
        for (let k = 0; k < w*h; k++) hist[data[k] = (rgba[4*k]*77 + rgba[4*k+1]*150 + rgba[4*k+2]*29) >> 8]++;
        let m = 0, n = 0;
        while (m < 255 && (n += hist[m]) < w*h/2) m++;
        return {data, w, h, gain: Math.max(.6, Math.min(2.5, 125 / Math.max(1, m)))};
    }

    const api = {CAMERAS, TEXEL, W, H, project, depthBuffer, create, along, matches, bake, grey};
    if (typeof module !== 'undefined' && module.exports) module.exports = api;
    else root.RealityTexture = api;
})(typeof window !== 'undefined' ? window : globalThis);
