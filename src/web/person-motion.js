// Display-only motion smoothing for person avatars (?smoothPeople=1). Tracker
// samples arrive a few times a second and describe a moment already past. Between
// samples the avatar is predicted forward in the odom frame at the track's
// velocity; the jump at each new sample is blended out instead of shown.
// Nothing here feeds robot control or collision checks.
(function (root) {
    'use strict';
    const DEFAULTS = {
        leadMax: 0.35,     // s of a sample's age (at arrival) that is predicted away
        coastMax: 0.45,    // s predicted past arrival before the avatar holds still
        tau: 0.2,          // s, decay of the correction offset
        snapM: 1.0,        // corrections larger than this are shown at once
        stillLo: 0.25, stillHi: 0.50,   // m/s, velocity faded out below this (standing noise)
    };

    function gain(speed, lo, hi) {
        const t = Math.max(0, Math.min(1, (speed - lo) / (hi - lo)));
        return t * t * (3 - 2 * t);
    }

    class Follower {
        constructor(options) {
            this.o = Object.assign({}, DEFAULTS, options);
            this.key = undefined;
            this.shown = null;
            this.ox = 0; this.oy = 0;
            this.speed = 0;
        }
        // sample: {key, x, y, vx, vy, age}. x/y/vx/vy in odom; age = seconds old
        // now. key changes only when the tracker produced a new sample.
        // Returns {x, y, speed}: what to draw, and how fast the drawn point moves.
        step(sample, dt) {
            const o = this.o;
            dt = Number.isFinite(dt) ? Math.max(0, Math.min(dt, 1)) : 0;
            const decay = Math.exp(-dt / o.tau);
            const predict = () => {
                const s = this.sample;
                const horizon = this.lead + Math.min(this.since, o.coastMax);
                const g = gain(Math.hypot(s.vx, s.vy), o.stillLo, o.stillHi);
                return { x: s.x + s.vx * g * horizon, y: s.y + s.vy * g * horizon };
            };
            // Where the old sample would put the avatar on this frame.
            let was = null;
            if (this.sample) { this.since += dt; was = predict(); }
            this.ox *= decay; this.oy *= decay;
            const fresh = sample.key !== this.key;
            if (fresh) {
                this.key = sample.key;
                this.sample = sample;
                this.lead = Math.max(0, Math.min(sample.age || 0, o.leadMax));
                this.since = 0;
            }
            const p = predict();
            if (fresh && was) {
                // Carry on from the old path and converge on the new one.
                this.ox += was.x - p.x; this.oy += was.y - p.y;
                if (Math.hypot(this.ox, this.oy) > o.snapM) { this.ox = this.oy = 0; this.shown = null; }
            }
            const next = { x: p.x + this.ox, y: p.y + this.oy };
            // Stride speed: how fast the drawn point really travels, lightly filtered.
            const v = this.shown && dt > 0 ? Math.hypot(next.x - this.shown.x, next.y - this.shown.y) / dt : 0;
            this.speed += (v - this.speed) * (1 - Math.exp(-dt / 0.15));
            this.shown = next;
            return { x: next.x, y: next.y, speed: this.speed };
        }
    }

    // pose: {x, y, theta} of base in odom (metres, radians).
    function toRobot(pose, x, y) {
        const c = Math.cos(pose.theta), s = Math.sin(pose.theta), dx = x - pose.x, dy = y - pose.y;
        return { fwd: c * dx + s * dy, left: -s * dx + c * dy };
    }

    const api = { Follower, toRobot, DEFAULTS };
    if (typeof module !== 'undefined' && module.exports) module.exports = api;
    else root.X3PersonMotion = api;
})(typeof window !== 'undefined' ? window : this);
