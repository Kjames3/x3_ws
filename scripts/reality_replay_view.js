// Runs inside each replay pane. Feeds recorded frames to scene-view.js and
// rebuilds tracker history after a seek. The parent page owns the timeline.
(() => {
    const host = window.X3ReplayHost;
    // Seconds of recording replayed before a seek target to rebuild tracker history.
    const HISTORY_S = 30;
    let frames = null, scans = null, current = -1, wanted = -1, running = null, poses = [];
    const el = id => document.getElementById(id);
    function reset() {
        sceneApi.reset();
        current = -1; poses = [];
        state.latestData = {};
    }
    function feed(i) {
        const f = frames[i], clock = 10000 + (f.stamp - frames[0].stamp) * 1000, d = state.latestData;
        const cloud = scans.slice(f.offset, f.offset + f.length);
        cloud.stamp = f.stamp;
        poses = [...poses, {stamp: f.stamp, x: f.x, y: f.y, yaw: f.yaw, receivedAt: clock}].slice(-20);
        d.surroundingsCloud = cloud;
        d.surroundingsCloudAt = clock;
        d.surroundingsPoses = poses;
        d.robotPose = {x: f.x * 100, y: f.y * 100, theta: f.yaw};
        d.oakDetections = f.oak ? f.oak.furniture : [];
        d.oakDetectionsAt = f.oak ? clock - (f.received - f.oak.at) : 0;
        host.now = clock;
        host.fit = f.fit;
        sceneApi.step(clock);
        current = i;
    }
    // A seek replays the preceding HISTORY_S first. On the lab drives that draws
    // the same furniture as replaying from the start; voxels differ by a few percent.
    // A newer request replaces the target of one in progress.
    function show(i, progress = () => {}) {
        wanted = i;
        // The await keeps `running` assigned before the body can finish.
        running ??= (async () => {
            try {
                await null;
                let slice = performance.now();
                while (current !== wanted) {
                    let start = wanted;
                    while (start > 0 && frames[wanted].stamp - frames[start].stamp < HISTORY_S) start--;
                    if (wanted < current || start > current + 1) { reset(); current = start - 1; }
                    feed(current + 1);
                    if (performance.now() - slice > 60) {
                        progress(current, wanted);
                        await new Promise(r => setTimeout(r));
                        slice = performance.now();
                    }
                }
            } finally { running = null; }
        })();
        return running;
    }
    function set(id, value) {
        const input = el(id);
        if (input.type === 'checkbox') input.checked = !!value; else input.value = value;
    }
    window.replayView = {
        get ready() { return !!window.sceneApi; },
        get frame() { return current; },
        get busy() { return !!running; },
        open(nextFrames, nextScans, surveyText) {
            frames = nextFrames; scans = nextScans;
            reset(); wanted = -1;
            if (surveyText) sceneApi.liveSurvey.load(surveyText);
        },
        options(o) {
            set('surroundings-reality-toggle', o.reality);
            set('surroundings-reality-structure', o.models);
            set('surroundings-cloud-toggle', o.lidar !== 'off');
            set('surroundings-mode', o.lidar === 'raw' ? 'raw' : 'clean');
            set('surroundings-memory-toggle', o.memory);
            set('surroundings-coverage-toggle', o.coverage);
            set('surroundings-clearance-toggle', o.clearance);
            set('survey-fitted', o.surfaces);
            set('surroundings-reality-clear', o.clear ?? true);
            set('survey-landmarks', o.outlines);
            set('survey-stable', o.match);
            sceneApi.liveSurvey.showPoints(o.points);
            el('person-cloud-toggle').checked = false;
        },
        rebuild(progress) {
            const target = Math.max(0, wanted);
            const pending = running ?? Promise.resolve();
            wanted = current;
            return pending.then(() => { reset(); return show(target, progress); });
        },
        show,
        // Median overlap of a few recorded scans with this survey at their saved
        // poses. Low means the survey is from another room or another frame.
        overlap(surveyText) {
            const index = X3Match.index(X3LiveSurvey.decode(surveyText).map, false);
            const aligned = frames.filter(f => f.fit && f.fit.score >= .9), scores = [];
            for (let k = 0; k < 7 && aligned.length; k++) {
                const f = aligned[Math.floor((k + .5) * aligned.length / 7)];
                const rows = X3Match.sample(scans.subarray(f.offset, f.offset + f.length));
                scores.push(index.score(rows, f.fit.x, f.fit.y, f.fit.yaw));
            }
            return scores.length ? scores.sort((a, b) => a - b)[scores.length >> 1] : null;
        },
        snapshot: () => ({frame: current, voxels: sceneApi.voxelCount(), furniture: sceneApi.reality.drawn()}),
        camera: {
            get: () => [...sceneApi.camera.position.toArray(), ...sceneApi.controls.target.toArray()],
            set(v) {
                sceneApi.camera.position.fromArray(v, 0);
                sceneApi.controls.target.fromArray(v, 3);
            },
            preset: name => document.querySelector(`[data-scene-view="${name}"]`)?.click(),
        },
    };
})();
