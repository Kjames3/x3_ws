/* =================================================================
   Application State
   ================================================================= */
const state = {
    ws: null,
    connected: false,
    detectionEnabled: false,
    depthEnabled: false,
    stereoEnabled: false,
    scan3dEnabled: false,
    // 3D sweep style A/B. Mirrors the server; the server is authoritative and
    // pushes `sweep_config` on connect and on every change.
    sweepMode: 'step',
    sweepSpeed: 40,
    sweepSmearDeg: 0,
    sweepSmearCm3m: 0,
    sweepSettledBypass: false,
    sweepNote: null,
    mapEnabled: false,
    lidarEnabled: false,
    autoDriveEnabled: false, // Local toggle tracking
    motorsEnabled: true,
    isAutoDriving: false, // Server state
    isDemoMode: false, // Demo cycling mode
    gamepadIndex: null,
    lastLeftPower: 0,
    lastRightPower: 0,
    lastVx: 0,
    lastVy: 0,
    lastOmega: 0,
    stopFrameCount: 0,
    lastSendTime: 0,
    sessionStartTime: 0,
    sessionTimerInterval: null,

    // Data Buffer for Render Loop
    latestData: {
        readout: null, // Motor positions, power, image
        slowFields: {}, // last-seen 2Hz fields (active_model_name, nav_phase) merged onto fast readout
        robotPose: null,
        targetPose: null,
        trajectory: null,
        lidarPoints: null,
        detections: [],
        fps: { cam: 0, yolo: 0, oak: 0, render: 0, video: 0,
               _renderFrames: 0, _videoFrames: 0, _lastCalc: 0 },
        battery: null
    },

    // Flags for dirty checking (optional optimization)
    needsLidarUpdate: false,
    needs3DUpdate: false,
    needsUIUpdate: false,

    // Nav Metrics tracking
    trackedModelName: null,
    movingFrameCount: 0,
    movingDetectionCount: 0,

    // Logging
    logThrottle: 0,

    // Rumble throttle timestamps
    lastBatteryRumble: 0,
    lastObstacleRumble: 0,

    // Server mode (from hello message)
    serverMode: 'direct',

    // SLAM state
    slamActive: false,

    // Frontier explorer state
    frontierActive: false,

    // P2P test state
    p2pTestRunning: false,

    // A/B comparison state
    abTestRunning: false,
    abTestMode: null, // "reactive" | "predictive" | null
    velocityEstimationEnabled: true,

    // Web Worker for offscreen lidar rendering (Step 2)
    lidarWorker: null,

    // Foxglove WebSocket bridge connection state
    foxglove: {
        ws: null, // raw WebSocket to foxglove_bridge (:8765)
        channelMap: {}, // subscriptionId (number) topic string
        topicToSubId: {}, // topic string subscriptionId
        topicToChannelId: {}, // topic string channelId (for unsubscribe)
        subIdCounter: 1, // auto-increment subscription ID
        reconnectTimer: null,
        reconnectDelay: 1000, // ms, doubles on each failure up to 10 000
    },

    // Navigation state
    nav: {
        status: 'UNAVAILABLE',
        goal: null, // {x, y, theta} in metres (map frame)
        path: [], // [[x, y], ...] in metres
        distRemaining: null,
        mapMode: 'navigate', // 'navigate' | 'set_pose' | 'add_markers'
        markers: [], // [{x, y, theta}, ...] in metres (map frame)
        patrol: { state: 'IDLE', activeIndex: null, legCount: 0, returnToFirst: false, mode: 'ping_pong', reason: null },
        // View on top of the fitted map: zoom about the canvas centre, then pan (canvas px).
        view: { zoom: 1, panX: 0, panY: 0, follow: false },
        drag: null, // in-progress goal/pose heading drag {wx, wy, sx, sy, ex, ey}
        mapMeta: null, // {resolution, origin:[x,y], originYaw, width, height}
        mapImage: null, // HTMLImageElement of the loaded map PNG (legacy JSON path)
        mapBitmap: null, // ImageBitmap from binary MAPU frame (Step 3)
        _prevBitmap: null, // previous bitmap kept so we can call .close()
        rawPixels: null, // Uint8Array of latest costmap pixels for WebGL re-render
        rawPixelW: 0,
        rawPixelH: 0,
        nav2Running: false,
        // WebGL state for costmap texture (Step 4)
        webgl: {
            gl: null, program: null, texture: null,
            posBuffer: null, texBuffer: null,
            aPosLoc: -1, aTexLoc: -1, uSampLoc: null,
            ready: false,
        },
    },
};

// Exported for dashboard.js. `state` is a const, so unlike the top-level
// function declarations it is NOT already a property of window.
window.state = state;

const DEFAULT_PORT = 8081;

// Debug logging toggle — gates per-frame/hot-path console.log output.
const DEBUG = false;
function dlog(...args) { if (DEBUG) console.log(...args); }

// =================================================================
// DOM Elements
// =================================================================
const elements = {
    // Connection
    connectBtn: document.getElementById('connect-btn'),
    disconnectBtn: document.getElementById('disconnect-btn'),
    statusDot: document.getElementById('status-dot'),
    statusText: document.getElementById('status-text'),
    controlArea: document.getElementById('control-area'),
    robotIp: document.getElementById('robot-ip'),

    // Navigation Metrics
    navMetricsOverlay: document.getElementById('nav-metrics-overlay'),
    metricModel: document.getElementById('metric-model'),
    metricLabel: document.getElementById('metric-label'),
    metricFrames: document.getElementById('metric-frames'),
    metricRatio: document.getElementById('metric-ratio'),
    metricLatency: document.getElementById('metric-latency'),

    // Camera & Detection
    cameraCanvas: document.getElementById('camera-canvas'),
    webrtcCam: document.getElementById('webrtc-cam'),
    cameraPlaceholder: document.getElementById('camera-placeholder'),
    depthFeed: document.getElementById('depth-feed'),
    cameraPanels: document.getElementById('camera-panels'),
    rgbPanel: document.getElementById('rgb-panel'),
    depthPanel: document.getElementById('depth-panel'),
    depthPlaceholder: document.getElementById('depth-placeholder'),
    depthToggle: document.getElementById('depth-toggle'),
    mapToggle: document.getElementById('map-toggle'),
    minimapPanel: document.getElementById('minimap-panel'),
    miniMapCanvas: document.getElementById('mini-map-canvas'),
    // OAK-D stereo + IMU + spatial detections
    stereoToggle: document.getElementById('stereo-toggle'),
    hqStreamToggle: document.getElementById('hq-stream-toggle'),
    scan3dToggle: document.getElementById('scan-3d-toggle'),
    slamScan3dBtn: document.getElementById('slam-scan-3d-btn'),
    sweepModeStepBtn: document.getElementById('sweep-mode-step-btn'),
    sweepModeContinuousBtn: document.getElementById('sweep-mode-continuous-btn'),
    sweepSpeedSlider: document.getElementById('sweep-speed-slider'),
    sweepSpeedValue: document.getElementById('sweep-speed-value'),
    sweepConfigHint: document.getElementById('sweep-config-hint'),
    oakLeftPanel: document.getElementById('oak-left-panel'),
    oakLeftFeed: document.getElementById('oak-left-feed'),
    oakLeftPlaceholder: document.getElementById('oak-left-placeholder'),
    oakRightPanel: document.getElementById('oak-right-panel'),
    oakRightFeed: document.getElementById('oak-right-feed'),
    oakRightPlaceholder: document.getElementById('oak-right-placeholder'),
    oakInfoStrip: document.getElementById('oak-info-strip'),
    oakImuAccel: document.getElementById('oak-imu-accel'),
    oakImuGyro: document.getElementById('oak-imu-gyro'),
    oakDetCount: document.getElementById('oak-det-count'),
    oakDetList: document.getElementById('oak-det-list'),
    frontierBtn: document.getElementById('frontier-btn'),
    frontierStateBadge: document.getElementById('frontier-state-badge'),
    frontierStats: document.getElementById('frontier-stats'),
    frontierVisited: document.getElementById('frontier-visited'),
    frontierFound: document.getElementById('frontier-found'),
    frontierStatusText: document.getElementById('frontier-status-text'),
    detectionToggle: document.getElementById('detection-toggle'),
    detectionPanel: document.getElementById('detection-panel'),
    detectionCount: document.getElementById('detection-count'),
    detectionList: document.getElementById('detection-list'),
    autoDriveBtn: document.getElementById('auto-drive-btn'),
    motorToggleBtn: document.getElementById('motor-toggle-btn'),
    gamepadMotorToggleBtn: document.getElementById('gamepad-motor-toggle-btn'),
    autoDriveWrapper: document.getElementById('auto-drive-wrapper'),
    demoModeBtn: document.getElementById('demo-mode-btn'),
    demoBanner: document.getElementById('demo-banner'),
    demoBannerRole: document.getElementById('demo-banner-role'),
    demoBannerModel: document.getElementById('demo-banner-model'),

    // Session uptime (in the Position power block)
    statUptime: document.getElementById('stat-uptime'),

    // Motor Readouts (Status Section)
    m1Pos: document.getElementById('m1-pos'),
    m1PosLabel: document.getElementById('m1-pos-label'),
    m1Power: document.getElementById('m1-power'),
    m2Pos: document.getElementById('m2-pos'),
    m2PosLabel: document.getElementById('m2-pos-label'),
    m2Power: document.getElementById('m2-power'),
    m3Pos: document.getElementById('m3-pos'),
    m3PosLabel: document.getElementById('m3-pos-label'),
    m3Power: document.getElementById('m3-power'),
    m4Pos: document.getElementById('m4-pos'),
    m4PosLabel: document.getElementById('m4-pos-label'),
    m4Power: document.getElementById('m4-power'),

    servoVoltage: document.getElementById('servo-voltage'),
    servoState: document.getElementById('servo-state'),

    // FPS
    fpsDisplay: document.getElementById('fps-display'),
    fpsCamera: document.getElementById('fps-camera'),
    fpsDetection: document.getElementById('fps-detection'),
    fpsDetectionWrapper: document.getElementById('fps-detection-wrapper'),
    fpsCameraInline: document.getElementById('fps-camera-inline'),
    fpsYoloInline: document.getElementById('fps-yolo-inline'),
    fpsOak: document.getElementById('fps-oak'),
    fpsRender: document.getElementById('fps-render'),
    fpsVideo: document.getElementById('fps-video'),
    fpsVideoWrapper: document.getElementById('fps-video-wrapper'),

    // Position Section

    // Power (Detailed Section)

    // Lidar
    lidarToggle: document.getElementById('lidar-toggle'),
    lidarCanvas: document.getElementById('lidar-canvas'),
    lidarCtx: null, // set by initLidarWorker (must not create context before transferControlToOffscreen)

    // Motors Controls
    leftSlider: document.getElementById('left-slider'),
    leftSliderValue: document.getElementById('left-slider-value'),
    leftFill: document.getElementById('left-fill'),
    leftThumb: document.getElementById('left-thumb'),

    rightSlider: document.getElementById('right-slider'),
    rightSliderValue: document.getElementById('right-slider-value'),
    rightFill: document.getElementById('right-fill'),
    rightThumb: document.getElementById('right-thumb'),

    stopBtn: document.getElementById('stop-btn'),

    // Image Capture
    captureBtn: document.getElementById('capture-btn'),
    captureCount: document.getElementById('capture-count'),
    downloadImagesBtn: document.getElementById('download-images-btn'),
    blurSweepBtn: document.getElementById('blur-sweep-btn'),
    goldenSetBtn: document.getElementById('golden-set-btn'),

    // WSAD / D-Pad
    btnW: document.getElementById('btn-w'),
    btnA: document.getElementById('btn-a'),
    btnS: document.getElementById('btn-s'),
    btnD: document.getElementById('btn-d'),
    keyboardToggle: document.getElementById('keyboard-toggle'),

    // Controller
    controllerName: document.getElementById('controller-name'),
    controllerStatus: document.getElementById('controller-status'),
    gamepadIndicator: document.getElementById('gamepad-indicator'),
    gamepadStatusText: document.getElementById('gamepad-status-text'),

    // 3D Viewport
    viewportContainer: document.getElementById('viewport-3d-container'),
    viewportCanvas: document.getElementById('viewport-3d-canvas'),
    navPhaseDisplay: document.getElementById('nav-phase-display'),

    // Mode badge & Gazebo launcher
    modeBadge: document.getElementById('mode-badge'),
    modeBadgeLabel: document.getElementById('mode-badge-label'),
    launchGazeboBtn: document.getElementById('launch-gazebo-btn'),

    // Navigation panel
    navMapWebGLCanvas: document.getElementById('nav-map-webgl-canvas'),
    navMapCanvas: document.getElementById('nav-map-canvas'),
    navStatusBadge: document.getElementById('nav-status-badge'),
    navHint: document.getElementById('nav-hint'),
    launchNav2Btn: document.getElementById('launch-nav2-btn'),
    stopNav2Btn: document.getElementById('stop-nav2-btn'),
    setPoseBtn: document.getElementById('set-pose-btn'),
    autoPoseBtn: document.getElementById('auto-pose-btn'),
    cancelNavBtn: document.getElementById('cancel-nav-btn'),
    addMarkersBtn: document.getElementById('add-markers-btn'),
    startPatrolBtn: document.getElementById('start-patrol-btn'),
    stopPatrolBtn: document.getElementById('stop-patrol-btn'),
    undoMarkerBtn: document.getElementById('undo-marker-btn'),
    clearMarkersBtn: document.getElementById('clear-markers-btn'),
    patrolModeSelect: document.getElementById('patrol-mode-select'),
    patrolReturnHomeCheck: document.getElementById('patrol-return-home-check'),
    patrolStatusText: document.getElementById('patrol-status-text'),
    mapSelect: document.getElementById('map-select'),
    loadMapBtn: document.getElementById('load-map-btn'),
    slamModeCheck: document.getElementById('slam-mode-check'),
    navDistRemaining: document.getElementById('nav-dist-remaining'),
    navGoalDisplay: document.getElementById('nav-goal-display'),
    // SLAM controls
    startSlamBtn: document.getElementById('start-slam-btn'),
    stopSlamBtn: document.getElementById('stop-slam-btn'),
    startSlam3dBtn: document.getElementById('start-slam-3d-btn'),
    stopSlam3dBtn: document.getElementById('stop-slam-3d-btn'),
    saveMapBtn: document.getElementById('save-map-btn'),
    mapNameInput: document.getElementById('map-name-input'),
    save3dMapBtn: document.getElementById('save-3d-map-btn'),
    map3dNameInput: document.getElementById('map-3d-name-input'),
    saved3dMaps: document.getElementById('saved-3d-maps'),
    slamStatusText: document.getElementById('slam-status-text'),

    // Velocity Estimator (EE244 Project)
    velocityModelSelect: document.getElementById('velocity-model-select'),
    velocityEstimatesContainer: document.getElementById('velocity-estimates-container'),
    p2pTestBtn: document.getElementById('p2p-test-btn'),

    // A/B comparison
    velEstToggleBtn: document.getElementById('vel-est-toggle-btn'),
    abReactiveBtn: document.getElementById('ab-reactive-btn'),
    abPredictiveBtn: document.getElementById('ab-predictive-btn'),
    modeDisplay: document.getElementById('mode-display'),
    abDistanceSlider: document.getElementById('ab-distance-slider'),
    abDistanceVal: document.getElementById('ab-distance-val'),
    abRepeatCheck: document.getElementById('ab-repeat-check'),
    abTestStatusText: document.getElementById('ab-test-status-text'),
};

// =================================================================
// Class Filter Toggle Helper
// =================================================================
function updateClassFilterBtn(btn, allClasses) {
    if (allClasses) {
        btn.textContent = 'All Classes';
        btn.style.color = 'var(--accent)';
        btn.style.borderColor = 'var(--accent)';
    } else {
        btn.textContent = 'Cans Only';
        btn.style.color = 'var(--text-secondary)';
        btn.style.borderColor = 'var(--border-strong)';
    }
}

function updateLabelToggleBtn(btn, labelsOn) {
    if (labelsOn) {
        btn.textContent = 'Labels On';
        btn.style.color = 'var(--accent)';
        btn.style.borderColor = 'var(--accent)';
    } else {
        btn.textContent = 'Labels Off';
        btn.style.color = 'var(--text-muted)';
        btn.style.borderColor = 'var(--text-muted)';
    }
}

// =================================================================
// Lidar Worker (Step 2)
// =================================================================
function initLidarWorker() {
    const canvas = elements.lidarCanvas;
    if (!canvas) return;
    if (state.lidarWorker) return; // already initialised — guard against double DOMContentLoaded

    if (!canvas.transferControlToOffscreen) {
        // Fallback: browser doesn't support OffscreenCanvas — render on main thread
        elements.lidarCtx = canvas.getContext('2d');
        console.warn('[lidar] OffscreenCanvas not supported — using main-thread rendering');
        return;
    }
    try {
        const offscreen = canvas.transferControlToOffscreen();
        const worker = new Worker('lidar-worker.js');
        worker.onerror = (e) => {
            console.error('[lidar-worker] error:', e);
            state.lidarWorker = null;
        };
        worker.postMessage({ type: 'init', canvas: offscreen }, [offscreen]);
        state.lidarWorker = worker;
        // elements.lidarCtx stays null — canvas control is with the worker
    } catch (e) {
        // Fallback: transfer failed (canvas already has a context elsewhere) — use main thread
        elements.lidarCtx = canvas.getContext('2d');
        console.warn('[lidar] Worker init failed, falling back to main-thread:', e);
    }
}

// =================================================================
// WebGL Costmap Texture (Step 4)
// =================================================================
function initNavMapWebGL() {
    const glCanvas = elements.navMapWebGLCanvas;
    if (!glCanvas) return;

    const refCanvas = elements.navMapCanvas;
    if (refCanvas) {
        glCanvas.width = refCanvas.width || 400;
        glCanvas.height = refCanvas.height || 400;
    }

    const gl = glCanvas.getContext('webgl', { alpha: false, antialias: false, preserveDrawingBuffer: true });
    if (!gl) {
        console.warn('[navWebGL] WebGL not supported — falling back to 2D drawImage');
        return;
    }

    const vsSource = `
        attribute vec2 aPos;
        attribute vec2 aTexCoord;
        varying vec2 vTexCoord;
        void main() {
            gl_Position = vec4(aPos, 0.0, 1.0);
            vTexCoord = aTexCoord;
        }`;

    const fsSource = `
        precision mediump float;
        varying vec2 vTexCoord;
        uniform sampler2D uSampler;
        void main() {
            float lum = texture2D(uSampler, vTexCoord).r;
            gl_FragColor = vec4(lum, lum, lum, 1.0);
        }`;

    function compileShader(type, src) {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
            console.error('[navWebGL] Shader error:', gl.getShaderInfoLog(s));
            gl.deleteShader(s);
            return null;
        }
        return s;
    }

    const vs = compileShader(gl.VERTEX_SHADER, vsSource);
    const fs = compileShader(gl.FRAGMENT_SHADER, fsSource);
    if (!vs || !fs) return;

    const program = gl.createProgram();
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        console.error('[navWebGL] Link error:', gl.getProgramInfoLog(program));
        return;
    }

    // Full-screen quad: NDC [-1,1]. UV y is flipped so (0,0) = top-left of texture.
    const posBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
        -1, -1, 1, -1, -1, 1,
        1, -1, 1, 1, -1, 1,
    ]), gl.STATIC_DRAW);

    const texBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, texBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
        0, 1, 1, 1, 0, 0,
        1, 1, 1, 0, 0, 0,
    ]), gl.STATIC_DRAW);

    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    // Cache attribute/uniform locations
    const wgl = state.nav.webgl;
    wgl.gl = gl;
    wgl.program = program;
    wgl.texture = texture;
    wgl.posBuffer = posBuffer;
    wgl.texBuffer = texBuffer;
    wgl.aPosLoc = gl.getAttribLocation(program, 'aPos');
    wgl.aTexLoc = gl.getAttribLocation(program, 'aTexCoord');
    wgl.uSampLoc = gl.getUniformLocation(program, 'uSampler');
    wgl.ready = true;

    // Handle context loss gracefully
    glCanvas.addEventListener('webglcontextlost', (e) => {
        e.preventDefault();
        wgl.ready = false;
        console.warn('[navWebGL] Context lost — falling back to 2D drawImage');
    });
    glCanvas.addEventListener('webglcontextrestored', () => initNavMapWebGL());

    console.log('[navWebGL] WebGL context initialised');
}

function renderCostmapWebGL(pixelData, width, height) {
    const wgl = state.nav.webgl;
    const { gl, program, texture, posBuffer, texBuffer,
        aPosLoc, aTexLoc, uSampLoc } = wgl;
    if (!gl || !program) return;

    const glCanvas = elements.navMapWebGLCanvas;
    const refCanvas = elements.navMapCanvas;
    if (refCanvas && (glCanvas.width !== refCanvas.width || glCanvas.height !== refCanvas.height)) {
        glCanvas.width = refCanvas.width;
        glCanvas.height = refCanvas.height;
    }
    gl.viewport(0, 0, glCanvas.width, glCanvas.height);

    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE, width, height, 0,
        gl.LUMINANCE, gl.UNSIGNED_BYTE, pixelData);

    gl.useProgram(program);

    gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
    gl.enableVertexAttribArray(aPosLoc);
    gl.vertexAttribPointer(aPosLoc, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, texBuffer);
    gl.enableVertexAttribArray(aTexLoc);
    gl.vertexAttribPointer(aTexLoc, 2, gl.FLOAT, false, 0, 0);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.uniform1i(uSampLoc, 0);

    gl.drawArrays(gl.TRIANGLES, 0, 6);
}

// =================================================================
// Navigation Panel
// =================================================================

function initNavPanel() {
    const canvas = elements.navMapCanvas;
    if (!canvas) return;

    // Match internal pixel resolution to display size
    const size = canvas.offsetWidth || 400;
    canvas.width = size;
    canvas.height = size;
    // Keep WebGL canvas in sync
    if (elements.navMapWebGLCanvas) {
        elements.navMapWebGLCanvas.width = size;
        elements.navMapWebGLCanvas.height = size;
    }

    setupNavMapInteraction(canvas);

    if (elements.launchNav2Btn) {
        elements.launchNav2Btn.addEventListener('click', () => {
            const slam = elements.slamModeCheck?.checked || false;
            const mapName = elements.mapSelect?.value || '';
            sendMessage({
                type: 'launch_nav2', use_sim_time: state.serverMode === 'sim',
                map: mapName || null, slam
            });
            elements.launchNav2Btn.textContent = 'Launching…';
            elements.launchNav2Btn.disabled = true;
        });
    }

    if (elements.stopNav2Btn) {
        elements.stopNav2Btn.addEventListener('click', () => sendMessage({ type: 'stop_nav2' }));
    }

    if (elements.setPoseBtn) {
        elements.setPoseBtn.addEventListener('click', () => {
            state.nav.mapMode = state.nav.mapMode === 'set_pose' ? 'navigate' : 'set_pose';
            elements.setPoseBtn.classList.toggle('active', state.nav.mapMode === 'set_pose');
            if (elements.addMarkersBtn) elements.addMarkersBtn.classList.remove('active');
            updateNavHint();
        });
    }

    if (elements.addMarkersBtn) {
        elements.addMarkersBtn.addEventListener('click', () => {
            state.nav.mapMode = state.nav.mapMode === 'add_markers' ? 'navigate' : 'add_markers';
            elements.addMarkersBtn.classList.toggle('active', state.nav.mapMode === 'add_markers');
            if (elements.setPoseBtn) elements.setPoseBtn.classList.remove('active');
            updateNavHint();
        });
    }

    if (elements.startPatrolBtn) {
        elements.startPatrolBtn.addEventListener('click', () => {
            if (state.nav.markers.length < 2) return;
            if (state.nav.mapMode === 'add_markers') {
                state.nav.mapMode = 'navigate';
                if (elements.addMarkersBtn) elements.addMarkersBtn.classList.remove('active');
                updateNavHint();
            }
            sendMessage({
                type: 'start_patrol',
                markers: state.nav.markers,
                return_to_first: !!elements.patrolReturnHomeCheck?.checked,
                mode: elements.patrolModeSelect?.value || 'ping_pong',
            });
        });
    }

    if (elements.stopPatrolBtn) {
        elements.stopPatrolBtn.addEventListener('click', () => {
            sendMessage({
                type: 'stop_patrol',
                return_to_first: !!elements.patrolReturnHomeCheck?.checked,
            });
        });
    }

    if (elements.undoMarkerBtn) {
        elements.undoMarkerBtn.addEventListener('click', () => {
            if (state.nav.patrol.state === 'PATROLLING' || state.nav.patrol.state === 'RETURNING_FIRST') return;
            state.nav.markers.pop();
            updatePatrolUI();
            drawNavMap();
        });
    }

    if (elements.clearMarkersBtn) {
        elements.clearMarkersBtn.addEventListener('click', () => {
            if (state.nav.patrol.state === 'PATROLLING' || state.nav.patrol.state === 'RETURNING_FIRST') return;
            state.nav.markers = [];
            updatePatrolUI();
            drawNavMap();
        });
    }

    if (elements.patrolModeSelect) {
        elements.patrolModeSelect.addEventListener('change', () => {
            const mode = elements.patrolModeSelect.value || 'ping_pong';
            state.nav.patrol.mode = mode;
            if (state.nav.patrol.state === 'PATROLLING' || state.nav.patrol.state === 'RETURNING_FIRST') {
                sendMessage({ type: 'set_patrol_options', mode });
            }
            drawNavMap();
        });
    }

    if (elements.patrolReturnHomeCheck) {
        elements.patrolReturnHomeCheck.addEventListener('change', () => {
            const enabled = !!elements.patrolReturnHomeCheck.checked;
            state.nav.patrol.returnToFirst = enabled;
            if (state.nav.patrol.state === 'PATROLLING' || state.nav.patrol.state === 'RETURNING_FIRST') {
                sendMessage({ type: 'set_patrol_options', return_to_first: enabled });
            }
            drawNavMap();
        });
    }

    if (elements.autoPoseBtn) {
        elements.autoPoseBtn.addEventListener('click', () => {
            elements.autoPoseBtn.disabled = true;
            if (elements.navHint) elements.navHint.textContent = 'Matching the lidar scan to the map...';
            sendMessage({ type: 'auto_initial_pose' });
        });
    }

    if (elements.cancelNavBtn) {
        elements.cancelNavBtn.addEventListener('click', () => sendMessage({ type: 'cancel_nav' }));
    }

    if (elements.loadMapBtn) {
        elements.loadMapBtn.addEventListener('click', () => {
            const name = elements.mapSelect?.value;
            if (name) sendMessage({ type: 'request_map', map: name });
        });
    }

    drawNavMap();
    updateNavHint();
    updatePatrolUI();
}

function updateNavHint() {
    const hint = elements.navHint;
    if (!hint) return;
    if (state.nav.status === 'UNAVAILABLE') {
        hint.textContent = 'Connect in --ros2 or --sim mode to enable navigation';
    } else if (state.nav.mapMode === 'set_pose') {
        hint.textContent = 'Click the robot\'s position (drag to set its heading) for AMCL';
    } else if (state.nav.mapMode === 'add_markers') {
        hint.textContent = 'Click (or drag for heading) on the map to add patrol markers';
    } else if (state.nav.mapImage) {
        hint.textContent = 'Click = goal, drag = goal + heading · scroll = zoom · right-drag = pan';
    } else {
        hint.textContent = 'Load a map, then click to set a navigation goal';
    }
}

/** Convert a canvas pixel (cx, cy) to ROS map-frame world coordinates (metres). */
function baseCanvasPxToWorld(cx, cy) {
    const meta = state.nav.mapMeta;
    const canvas = elements.navMapCanvas;
    if (!meta || !canvas) return null;
    const W = canvas.width, H = canvas.height;
    // Undo canvas rotation: translate to centre, rotate by +yaw, translate back
    const yaw = meta.originYaw || 0;
    const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
    const dx = cx - W / 2, dy = cy - H / 2;
    const rcx = dx * cosY - dy * sinY + W / 2;
    const rcy = dx * sinY + dy * cosY + H / 2;
    const mapPxX = rcx * (meta.width / W);
    const mapPxY = (H - rcy) * (meta.height / H); // flip Y: ROS Y+ = up, canvas Y+ = down
    return {
        x: meta.origin[0] + mapPxX * meta.resolution,
        y: meta.origin[1] + mapPxY * meta.resolution,
    };
}

/** Convert ROS map-frame world coordinates (metres) to canvas pixels. */
function baseWorldToCanvasPx(wx, wy) {
    const meta = state.nav.mapMeta;
    const canvas = elements.navMapCanvas;
    if (!meta || !canvas) return null;
    const W = canvas.width, H = canvas.height;
    const mapPxX = (wx - meta.origin[0]) / meta.resolution;
    const mapPxY = (wy - meta.origin[1]) / meta.resolution;
    // Axis-aligned canvas position before rotation
    const rx = mapPxX * (W / meta.width);
    const ry = H - mapPxY * (H / meta.height);
    // Apply canvas rotation around centre
    const yaw = meta.originYaw || 0;
    const cosY = Math.cos(-yaw), sinY = Math.sin(-yaw);
    const dx = rx - W / 2, dy = ry - H / 2;
    return {
        x: dx * cosY - dy * sinY + W / 2,
        y: dx * sinY + dy * cosY + H / 2,
    };
}

// ── Map view (zoom / pan / follow) ──────────────────────────────────────
// The base transforms fit the whole map to the canvas; the view maps those
// "base" pixels to screen pixels: s = (b - C) * zoom + C + pan.
const NAV_ZOOM_MIN = 1, NAV_ZOOM_MAX = 30;
function navViewMatrix() {
    const canvas = elements.navMapCanvas, v = state.nav.view;
    const cx = canvas.width / 2, cy = canvas.height / 2;
    return { a: v.zoom, e: cx * (1 - v.zoom) + v.panX, f: cy * (1 - v.zoom) + v.panY };
}
function canvasPxToWorld(sx, sy) {
    if (!elements.navMapCanvas) return null;
    const m = navViewMatrix();
    return baseCanvasPxToWorld((sx - m.e) / m.a, (sy - m.f) / m.a);
}
function worldToCanvasPx(wx, wy) {
    const b = baseWorldToCanvasPx(wx, wy);
    if (!b) return null;
    const m = navViewMatrix();
    return { x: b.x * m.a + m.e, y: b.y * m.a + m.f };
}
/** Zoom by `factor` keeping screen point (sx, sy) fixed. */
function navZoomAt(sx, sy, factor) {
    const v = state.nav.view, canvas = elements.navMapCanvas;
    const z = Math.min(NAV_ZOOM_MAX, Math.max(NAV_ZOOM_MIN, v.zoom * factor));
    const k = z / v.zoom;
    if (k === 1) return;
    const cx = canvas.width / 2, cy = canvas.height / 2;
    // keep (s - C - pan) scaled by k around the cursor
    v.panX = (sx - cx) - (sx - cx - v.panX) * k;
    v.panY = (sy - cy) - (sy - cy - v.panY) * k;
    v.zoom = z;
    if (z === 1 && !v.follow) { v.panX = 0; v.panY = 0; }
    drawNavMap();
}
function navFitView() {
    Object.assign(state.nav.view, { zoom: 1, panX: 0, panY: 0, follow: false });
    updateNavViewButtons();
    drawNavMap();
}
function navApplyFollow() {
    const v = state.nav.view, rp = state.latestData.robotPoseMap || state.latestData.robotPose;
    if (!v.follow || !rp || !state.nav.mapMeta) return;
    const b = baseWorldToCanvasPx(rp.x / 100.0, rp.y / 100.0);
    if (!b) return;
    const canvas = elements.navMapCanvas;
    const cx = canvas.width / 2, cy = canvas.height / 2;
    v.panX = (cx - b.x) * v.zoom;
    v.panY = (cy - b.y) * v.zoom;
}
function updateNavViewButtons() {
    const f = document.getElementById('nav-view-follow');
    if (f) f.classList.toggle('active', state.nav.view.follow);
}
function navEventPx(e) {
    const canvas = elements.navMapCanvas;
    const rect = canvas.getBoundingClientRect();
    return { x: (e.clientX - rect.left) * (canvas.width / rect.width),
             y: (e.clientY - rect.top) * (canvas.height / rect.height) };
}
/** Pixels per metre on screen (uniform map scale assumed). */
function navPxPerMetre() {
    const meta = state.nav.mapMeta, canvas = elements.navMapCanvas;
    if (!meta || !canvas) return null;
    return canvas.width / (meta.width * meta.resolution) * state.nav.view.zoom;
}

// Pointer handling: left press+drag on the map = goal (or initial pose) with
// the drag direction as heading (a plain click keeps heading 0, as before);
// right/middle drag or two fingers = pan; wheel or pinch = zoom.
function setupNavMapInteraction(canvas) {
    const ptrs = new Map();   // pointerId -> {x, y}
    let pan = null;           // {x, y} last position while panning
    let pinch = null;         // {d, mx, my} last pinch distance + midpoint
    const DRAG_MIN_PX = 12;

    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    canvas.addEventListener('wheel', (e) => {
        if (!state.nav.mapMeta) return;
        e.preventDefault();
        const p = navEventPx(e);
        navZoomAt(p.x, p.y, Math.exp(-e.deltaY * 0.0015));
    }, { passive: false });

    canvas.addEventListener('pointerdown', (e) => {
        const p = navEventPx(e);
        ptrs.set(e.pointerId, p);
        try { canvas.setPointerCapture(e.pointerId); } catch (_) { /* synthetic/stale pointer */ }
        if (ptrs.size === 2) {           // second finger: switch to pinch/pan
            state.nav.drag = null;
            const [a, b] = [...ptrs.values()];
            pinch = { d: Math.hypot(a.x - b.x, a.y - b.y), mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2 };
            return;
        }
        if (e.button === 1 || e.button === 2) { pan = p; return; }
        if (e.button !== 0) return;
        if (state.nav.status === 'UNAVAILABLE') return;
        if (!state.nav.mapMeta) {
            if (elements.navHint) elements.navHint.textContent = 'Load a map first to set goals';
            return;
        }
        const w = canvasPxToWorld(p.x, p.y);
        if (w) state.nav.drag = { wx: w.x, wy: w.y, sx: p.x, sy: p.y, ex: p.x, ey: p.y };
    });

    canvas.addEventListener('pointermove', (e) => {
        if (!ptrs.has(e.pointerId)) return;
        const p = navEventPx(e);
        ptrs.set(e.pointerId, p);
        const v = state.nav.view;
        if (pinch && ptrs.size === 2) {
            const [a, b] = [...ptrs.values()];
            const d = Math.hypot(a.x - b.x, a.y - b.y), mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
            v.follow = false; updateNavViewButtons();
            v.panX += mx - pinch.mx; v.panY += my - pinch.my;
            if (pinch.d > 0) navZoomAt(mx, my, d / pinch.d); else drawNavMap();
            pinch = { d, mx, my };
            return;
        }
        if (pan) {
            v.follow = false; updateNavViewButtons();
            v.panX += p.x - pan.x; v.panY += p.y - pan.y;
            pan = p;
            drawNavMap();
            return;
        }
        if (state.nav.drag) {
            state.nav.drag.ex = p.x; state.nav.drag.ey = p.y;
            drawNavMap();
        }
    });

    const end = (e) => {
        ptrs.delete(e.pointerId);
        if (ptrs.size < 2) pinch = null;
        if (pan && ptrs.size === 0) pan = null;
        const d = state.nav.drag;
        if (!d || e.type === 'pointercancel') { state.nav.drag = null; drawNavMap(); return; }
        state.nav.drag = null;
        // A patrol marker placed with a plain click has no heading: the server then
        // points the robot along the route.
        let theta = state.nav.mapMode === 'add_markers' ? null : 0;
        if (Math.hypot(d.ex - d.sx, d.ey - d.sy) >= DRAG_MIN_PX) {
            const w2 = canvasPxToWorld(d.ex, d.ey);
            if (w2) theta = Math.atan2(w2.y - d.wy, w2.x - d.wx);
        } else if (state.nav.mapMode === 'navigate' && navKeepYawEnabled()) {
            // Opt-in (?navKeepYaw=1 or localStorage navKeepYaw=1): a plain click keeps
            // the robot's current map heading instead of yaw 0, which forced a final spin.
            const mapYaw = state.latestData.robotPoseMap?.theta;
            if (Number.isFinite(mapYaw)) {
                theta = mapYaw;
                console.log(`navKeepYaw: goal yaw = current map heading ${(mapYaw * 180 / Math.PI).toFixed(0)}°`);
            }
        }
        commitNavMapPoint(d.wx, d.wy, theta);
    };
    canvas.addEventListener('pointerup', end);
    canvas.addEventListener('pointercancel', end);

    const btn = (id, fn) => { const b = document.getElementById(id); if (b) b.addEventListener('click', fn); };
    btn('nav-view-zoom-in', () => navZoomAt(canvas.width / 2, canvas.height / 2, 1.5));
    btn('nav-view-zoom-out', () => navZoomAt(canvas.width / 2, canvas.height / 2, 1 / 1.5));
    btn('nav-view-fit', navFitView);
    btn('nav-view-follow', () => {
        const v = state.nav.view;
        v.follow = !v.follow;
        if (v.follow && v.zoom < 3) v.zoom = 3;
        updateNavViewButtons();
        drawNavMap();
    });
}

// Strafe experiment toggle (2026-11-26), default off.  URL ?navKeepYaw=1|0 wins
// and is remembered in localStorage; otherwise localStorage navKeepYaw === '1'.
function navKeepYawEnabled() {
    try {
        const q = new URLSearchParams(window.location.search).get('navKeepYaw');
        if (q !== null) {
            const on = q === '1' || q === 'true';
            try { localStorage.setItem('navKeepYaw', on ? '1' : '0'); } catch (_) {}
            return on;
        }
    } catch (_) {}
    try { return localStorage.getItem('navKeepYaw') === '1'; } catch (_) { return false; }
}

function commitNavMapPoint(x, y, theta) {
    const deg = theta === null ? 'route ' : (theta * 180 / Math.PI).toFixed(0);
    if (state.nav.mapMode === 'set_pose') {
        sendMessage({ type: 'set_initial_pose', x, y, theta });
        console.log(`Initial pose (${x.toFixed(2)}, ${y.toFixed(2)}, ${deg}°)`);
        state.nav.mapMode = 'navigate';
        if (elements.setPoseBtn) elements.setPoseBtn.classList.remove('active');
        updateNavHint();
    } else if (state.nav.mapMode === 'add_markers') {
        state.nav.markers.push({ x, y, theta });
        console.log(`Patrol marker #${state.nav.markers.length} (${x.toFixed(2)}, ${y.toFixed(2)}, ${deg}°)`);
        updatePatrolUI();
    } else {
        state.nav.goal = { x, y, theta };
        sendMessage({ type: 'set_nav_goal', x, y, theta });
        console.log(`Nav goal (${x.toFixed(2)}, ${y.toFixed(2)}, ${deg}°)`);
    }
    drawNavMap();
}

function drawNavMap() {
    const canvas = elements.navMapCanvas;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;

    ctx.clearRect(0, 0, W, H);
    navApplyFollow();
    const _vm = navViewMatrix();
    ctx.save();
    ctx.setTransform(_vm.a, 0, 0, _vm.a, _vm.e, _vm.f);
    if (_vm.a !== 1) {   // area outside the map when zoomed/panned
        ctx.fillStyle = '#08080a';
        ctx.fillRect(-W, -H, W * 3, H * 3);
    }

    // 1. Map background — WebGL texture (Step 4) > ImageBitmap (Step 3) > legacy img > dark grid
    const _yaw = (state.nav.mapMeta && state.nav.mapMeta.originYaw) || 0;
    if (state.nav.webgl.ready && state.nav.rawPixels) {
        renderCostmapWebGL(state.nav.rawPixels, state.nav.rawPixelW, state.nav.rawPixelH);
        ctx.save();
        ctx.translate(W / 2, H / 2);
        ctx.rotate(-_yaw);
        ctx.drawImage(elements.navMapWebGLCanvas, -W / 2, -H / 2, W, H);
        ctx.restore();
    } else {
        const mapSource = state.nav.mapBitmap || state.nav.mapImage;
        if (mapSource) {
            ctx.save();
            ctx.translate(W / 2, H / 2);
            ctx.rotate(-_yaw);
            ctx.drawImage(mapSource, -W / 2, -H / 2, W, H);
            ctx.restore();
        } else {
            ctx.fillStyle = '#08080a';
            ctx.fillRect(0, 0, W, H);
            ctx.strokeStyle = '#2c2c31';
            ctx.lineWidth = 1;
            const step = W / 10;
            for (let i = 0; i <= 10; i++) {
                ctx.beginPath(); ctx.moveTo(i * step, 0); ctx.lineTo(i * step, H); ctx.stroke();
                ctx.beginPath(); ctx.moveTo(0, i * step); ctx.lineTo(W, i * step); ctx.stroke();
            }
        }
    }

    ctx.restore();   // back to screen pixels: overlays keep a fixed on-screen size

    // 2. Global path (cyan polyline)
    const path = state.nav.path;
    if (path && path.length > 1 && state.nav.mapMeta) {
        ctx.beginPath();
        ctx.strokeStyle = '#22d3ee';
        ctx.lineWidth = 2;
        const p0 = worldToCanvasPx(path[0][0], path[0][1]);
        if (p0) {
            ctx.moveTo(p0.x, p0.y);
            for (let i = 1; i < path.length; i++) {
                const p = worldToCanvasPx(path[i][0], path[i][1]);
                if (p) ctx.lineTo(p.x, p.y);
            }
            ctx.stroke();
        }
    }

    // 3. Goal marker (red X + circle)
    if (state.nav.goal && state.nav.mapMeta) {
        const gp = worldToCanvasPx(state.nav.goal.x, state.nav.goal.y);
        if (gp) {
            const r = 8;
            ctx.strokeStyle = '#ef4444';
            ctx.lineWidth = 2.5;
            ctx.beginPath();
            ctx.moveTo(gp.x - r, gp.y - r); ctx.lineTo(gp.x + r, gp.y + r);
            ctx.moveTo(gp.x + r, gp.y - r); ctx.lineTo(gp.x - r, gp.y + r);
            ctx.stroke();
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.arc(gp.x, gp.y, r + 4, 0, Math.PI * 2);
            ctx.stroke();
        }
    }

    // 3.2 Goal heading arrow (when set by dragging)
    const drawHeading = (x, y, theta, color) => {
        const len = 26;
        // map-frame theta -> screen direction via two transformed points
        const meta = state.nav.mapMeta;
        if (!meta) return;
        const g0 = worldToCanvasPx(x, y);
        const g1 = worldToCanvasPx(x + Math.cos(theta), y + Math.sin(theta));
        if (!g0 || !g1) return;
        const a = Math.atan2(g1.y - g0.y, g1.x - g0.x);
        ctx.save();
        ctx.translate(g0.x, g0.y);
        ctx.rotate(a);
        ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2.5;
        ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(len, 0); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(len + 6, 0); ctx.lineTo(len - 3, -5); ctx.lineTo(len - 3, 5); ctx.closePath(); ctx.fill();
        ctx.restore();
    };
    if (state.nav.goal && state.nav.goal.theta && state.nav.mapMeta) {
        drawHeading(state.nav.goal.x, state.nav.goal.y, state.nav.goal.theta, '#ef4444');
    }

    // 3.3 Patrol markers & path
    const markers = state.nav.markers;
    if (markers && markers.length > 0 && state.nav.mapMeta) {
        const pts = markers.map(m => worldToCanvasPx(m.x, m.y));
        if (pts.length > 1) {
            ctx.save();
            ctx.setLineDash([6, 4]);
            ctx.strokeStyle = 'rgba(168, 85, 247, 0.75)';
            ctx.lineWidth = 2;
            ctx.beginPath();
            let started = false;
            let firstPt = null;
            for (const p of pts) {
                if (!p) continue;
                if (!started) { ctx.moveTo(p.x, p.y); firstPt = p; started = true; }
                else ctx.lineTo(p.x, p.y);
            }
            const patrolMode = elements.patrolModeSelect?.value || state.nav.patrol.mode || 'ping_pong';
            if (started && patrolMode === 'loop' && markers.length >= 3 && firstPt) {
                ctx.lineTo(firstPt.x, firstPt.y);
            }
            if (started) ctx.stroke();
            ctx.restore();
        }
        const activeIdx = state.nav.patrol.activeIndex;
        const returnHome = !!elements.patrolReturnHomeCheck?.checked;
        for (let i = 0; i < markers.length; i++) {
            const p = pts[i];
            if (!p) continue;
            const isActive = activeIdx === i;
            const isFirst = i === 0;
            if (markers[i].theta !== null) {
                drawHeading(markers[i].x, markers[i].y, markers[i].theta, '#a855f7');
            }
            ctx.save();
            if (isActive) {
                ctx.strokeStyle = '#22d3ee';
                ctx.lineWidth = 2.5;
                ctx.beginPath();
                ctx.arc(p.x, p.y, 14, 0, Math.PI * 2);
                ctx.stroke();
            } else if (isFirst && returnHome) {
                ctx.strokeStyle = '#4ade80';
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.arc(p.x, p.y, 13, 0, Math.PI * 2);
                ctx.stroke();
            }
            ctx.fillStyle = isActive ? '#22d3ee' : '#a855f7';
            ctx.beginPath();
            ctx.arc(p.x, p.y, 9, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = '#09090b';
            ctx.lineWidth = 1.5;
            ctx.stroke();
            ctx.fillStyle = '#ffffff';
            ctx.font = 'bold 10px sans-serif';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(String(i + 1), p.x, p.y + 0.5);
            ctx.restore();
        }
    }

    const dr = state.nav.drag;
    if (dr) {
        const col = state.nav.mapMode === 'set_pose' ? '#f59e0b'
            : (state.nav.mapMode === 'add_markers' ? '#a855f7' : '#ef4444');
        ctx.strokeStyle = col; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(dr.sx, dr.sy, 6, 0, Math.PI * 2); ctx.stroke();
        if (Math.hypot(dr.ex - dr.sx, dr.ey - dr.sy) >= 12) {
            const w2 = canvasPxToWorld(dr.ex, dr.ey);
            if (w2) drawHeading(dr.wx, dr.wy, Math.atan2(w2.y - dr.wy, w2.x - dr.wx), col);
        }
    }

    // Robot pose on the map: the map-frame pose (odom through AMCL's / SLAM's
    // map<-odom) when the server has one, else raw odom (drawn hollow: it is
    // NOT corrected to the map). Angles are standard ROS: CCW, radians.
    const rpMap = state.latestData.robotPoseMap;
    const rpUse = rpMap || state.latestData.robotPose;
    const poseIsMap = !!rpMap;

    // 3.5 Live lidar scan overlay (laser frame -> base -> map). Only the
    // Foxglove /scan path has a known frame; laser_link is yawed ~175° on the robot.
    const scanPts = state.latestData.lidarPoints;
    if (state.lidarEnabled && scanPts && scanPts.length >= 2 && rpUse && state.nav.mapMeta
            && state.latestData.lidarFrame === 'laser_link' && state.nav.laserYaw != null) {
        const rx = rpUse.x / 100.0, ry = rpUse.y / 100.0;
        const lyaw = state.nav.laserYaw;
        const cl = Math.cos(lyaw), sl = Math.sin(lyaw);
        const ct = Math.cos(rpUse.theta), st = Math.sin(rpUse.theta);
        ctx.fillStyle = 'rgba(226, 25, 25, 0.9)';
        ctx.beginPath();
        for (let i = 0; i + 1 < scanPts.length; i += 2) {
            const lx = scanPts[i], ly = -scanPts[i + 1];        // undo the y negation
            const bx = cl * lx - sl * ly, by = sl * lx + cl * ly; // laser -> base
            const cp = worldToCanvasPx(rx + ct * bx - st * by, ry + st * bx + ct * by);
            if (cp) {
                ctx.moveTo(cp.x + 2.5, cp.y);
                ctx.arc(cp.x, cp.y, 2.5, 0, Math.PI * 2);
            }
        }
        ctx.fill();
    }

    // 4. Robot pose arrow
    if (rpUse && state.nav.mapMeta) {
        const wx = rpUse.x / 100.0, wy = rpUse.y / 100.0;
        const c0 = worldToCanvasPx(wx, wy);
        const c1 = worldToCanvasPx(wx + Math.cos(rpUse.theta), wy + Math.sin(rpUse.theta));
        if (c0 && c1) {
            const a = Math.atan2(c1.y - c0.y, c1.x - c0.x);
            const len = 14;
            ctx.save();
            ctx.translate(c0.x, c0.y);
            ctx.rotate(a);
            ctx.beginPath();
            ctx.moveTo(len, 0);
            ctx.lineTo(-len * 0.5, -len * 0.5);
            ctx.lineTo(-len * 0.5, len * 0.5);
            ctx.closePath();
            if (poseIsMap) {
                ctx.fillStyle = '#2563eb';
                ctx.fill();
                ctx.strokeStyle = '#e8e8ea'; ctx.lineWidth = 1; ctx.stroke();
            } else {
                ctx.strokeStyle = '#2563eb'; ctx.lineWidth = 2; ctx.stroke();
            }
            ctx.restore();
        }
    }

    // 5. Scale bar (bottom-left)
    const ppm = navPxPerMetre();
    if (ppm && state.nav.mapMeta) {
        const nice = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50];
        const metres = nice.find((m) => m * ppm >= 50) || nice[nice.length - 1];
        const len = metres * ppm, x0 = 12, y0 = H - 14;
        ctx.fillStyle = 'rgba(8,8,10,0.7)';
        ctx.fillRect(x0 - 6, y0 - 18, len + 12, 26);
        ctx.strokeStyle = '#e8e8ea'; ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x0, y0 - 5); ctx.lineTo(x0, y0); ctx.lineTo(x0 + len, y0); ctx.lineTo(x0 + len, y0 - 5);
        ctx.stroke();
        ctx.fillStyle = '#e8e8ea'; ctx.font = '11px system-ui, sans-serif';
        ctx.fillText(metres >= 1 ? `${metres} m` : `${metres * 100} cm`, x0 + 2, y0 - 7);
    }

    if (state.mapEnabled && elements.miniMapCanvas) {
        elements.miniMapCanvas.width = W;
        elements.miniMapCanvas.height = H;
        const miniCtx = elements.miniMapCanvas.getContext('2d');
        miniCtx.drawImage(canvas, 0, 0);
    }
}

function updateNavStatus(nav) {
    if (!nav) return;
    const prevNavStatus = state.nav.status;
    state.nav.roomMap = nav.map || null;
    state.nav.status = nav.state || 'UNAVAILABLE';

    // Rumble once when goal is successfully reached
    if (prevNavStatus !== 'SUCCEEDED' && state.nav.status === 'SUCCEEDED') {
        rumble(0.5, 1.0, 600);
    }
    state.nav.path = nav.path || [];
    state.nav.distRemaining = nav.dist;
    if (nav.nav2_running !== undefined) state.nav.nav2Running = nav.nav2_running;
    if (nav.goal) state.nav.goal = nav.goal;

    // Gate frontier button: needs both SLAM active and Nav2 running
    if (elements.frontierBtn) {
        const nav2Up = !!state.nav.nav2Running;
        elements.frontierBtn.disabled = !state.slamActive || !nav2Up;
        elements.frontierBtn.title = !state.slamActive
            ? 'Start SLAM mapping first'
            : !nav2Up
                ? 'Launch Nav2 first to enable Auto-Explore'
                : 'Autonomously explore unmapped areas using frontier-based navigation';
    }

    // Badge
    const badge = elements.navStatusBadge;
    if (badge) {
        badge.textContent = state.nav.status;
        badge.className = 'nav-badge ' + state.nav.status.toLowerCase();
    }

    // Stats
    if (elements.navDistRemaining) {
        elements.navDistRemaining.textContent =
            state.nav.distRemaining != null ? state.nav.distRemaining.toFixed(2) : '—';
    }
    const fmtS = (t) => t == null ? '—' : (t >= 60 ? `${Math.floor(t / 60)}:${String(Math.round(t % 60)).padStart(2, '0')}` : `${t.toFixed(0)} s`);
    const el = (id) => document.getElementById(id);
    if (el('nav-elapsed')) el('nav-elapsed').textContent = fmtS(nav.elapsed_s);
    if (el('nav-eta')) el('nav-eta').textContent = fmtS(nav.eta_s);
    if (el('nav-recoveries')) el('nav-recoveries').textContent = nav.recoveries != null ? String(nav.recoveries) : '—';
    const fail = el('nav-fail-reason');
    if (fail) {
        const show = state.nav.status === 'FAILED' && nav.fail_reason;
        fail.textContent = show ? `Goal failed: ${nav.fail_reason}` : '';
        fail.style.display = show ? '' : 'none';
    }
    if (elements.navGoalDisplay) {
        elements.navGoalDisplay.textContent = state.nav.goal
            ? `(${state.nav.goal.x.toFixed(2)}, ${state.nav.goal.y.toFixed(2)})`
            : '—';
    }

    // Launch / Stop button visibility
    if (elements.launchNav2Btn) {
        elements.launchNav2Btn.style.display = state.nav.nav2Running ? 'none' : 'inline-block';
        elements.launchNav2Btn.textContent = 'Launch Nav2';
        elements.launchNav2Btn.disabled = false;
    }
    if (elements.stopNav2Btn) {
        elements.stopNav2Btn.style.display = state.nav.nav2Running ? 'inline-block' : 'none';
    }

    // 3D nav phase display
    if (elements.navPhaseDisplay) {
        elements.navPhaseDisplay.textContent = state.nav.status;
    }

    drawNavMap();
    updateNavHint();
}

// -----------------------------------------------------------------
// SLAM Controls
// -----------------------------------------------------------------

function initSlamControls() {
    const { startSlamBtn, stopSlamBtn, startSlam3dBtn, stopSlam3dBtn, saveMapBtn, mapNameInput, slamScan3dBtn } = elements;
    if (!startSlamBtn) return;

    startSlamBtn.addEventListener('click', () => sendMessage({ type: 'start_slam' }));
    stopSlamBtn.addEventListener('click', () => sendMessage({ type: 'stop_slam' }));
    if (startSlam3dBtn) startSlam3dBtn.addEventListener('click', () => sendMessage({ type: 'start_3d_slam' }));
    if (stopSlam3dBtn) stopSlam3dBtn.addEventListener('click', () => sendMessage({ type: 'stop_3d_slam' }));
    saveMapBtn.addEventListener('click', () => {
        const name = (mapNameInput?.value || '').trim() || 'slam_map';
        sendMessage({ type: 'save_map', name });
    });
    if (elements.save3dMapBtn) {
        elements.save3dMapBtn.addEventListener('click', () => {
            const name = (elements.map3dNameInput?.value || '').trim() || 'octomap';
            if (elements.slamStatusText) elements.slamStatusText.textContent = 'Saving 3D map…';
            sendMessage({ type: 'save_3d_map', name });
        });
        // The octree lives only in octomap_server's memory, so show what is
        // already on disk as soon as the panel is usable.
        sendMessage({ type: 'list_3d_maps' });
    }
    if (elements.sweepModeStepBtn) {
        elements.sweepModeStepBtn.addEventListener('click', () => {
            state.sweepMode = 'step';
            updateSweepConfigUI();
            sendSweepConfig({ mode: 'step' });
        });
    }
    if (elements.sweepModeContinuousBtn) {
        elements.sweepModeContinuousBtn.addEventListener('click', () => {
            state.sweepMode = 'continuous';
            updateSweepConfigUI();
            sendSweepConfig({ mode: 'continuous' });
        });
    }
    if (elements.sweepSpeedSlider) {
        // Repaint live while dragging, but only tell the server on release --
        // each change can trigger a `ros2 param set` on the robot.
        elements.sweepSpeedSlider.addEventListener('input', () => {
            state.sweepSpeed = Number(elements.sweepSpeedSlider.value);
            updateSweepConfigUI();
        });
        elements.sweepSpeedSlider.addEventListener('change', () => {
            sendSweepConfig({ speed_deg_s: Number(elements.sweepSpeedSlider.value) });
        });
    }
    updateSweepConfigUI();
    if (slamScan3dBtn) {
        slamScan3dBtn.addEventListener('click', () => {
            if (!state.connected) return;
            state.scan3dEnabled = !state.scan3dEnabled;
            sendMessage({ type: "toggle_3d_scan", enabled: state.scan3dEnabled });
            updateScan3dUI();
        });
    }
}

// One YDLidar X3 revolution (~6.4 Hz). A continuous sweep pitches by
// speed * this within a single scan, which is the error being demonstrated.
const SCAN_PERIOD_S = 0.156;

function sendSweepConfig(patch) {
    if (!state.connected) return;
    sendMessage(Object.assign({ type: 'set_sweep_config' }, patch));
}

function updateSweepConfigUI() {
    const isCont = state.sweepMode === 'continuous';
    if (elements.sweepModeStepBtn) {
        elements.sweepModeStepBtn.classList.toggle('btn-nav-active', !isCont);
    }
    if (elements.sweepModeContinuousBtn) {
        elements.sweepModeContinuousBtn.classList.toggle('btn-nav-active', isCont);
    }
    if (elements.sweepSpeedSlider &&
            document.activeElement !== elements.sweepSpeedSlider) {
        elements.sweepSpeedSlider.value = state.sweepSpeed;
    }
    if (elements.sweepSpeedValue) {
        elements.sweepSpeedValue.textContent = `${state.sweepSpeed} \u00b0/s`;
    }
    if (elements.sweepConfigHint) {
        let hint;
        if (isCont) {
            // State the cost of the mode rather than making the operator
            // remember it: this is the whole point of the A/B.
            // Computed here, not read from the server's echo, so the
            // numbers track the slider live while it is being dragged.
            const smearDeg = state.sweepSpeed * SCAN_PERIOD_S;
            const smearCm = 300 * Math.tan(smearDeg * Math.PI / 180);
            hint = `Smearing each scan over ~${smearDeg.toFixed(1)}\u00b0 ` +
                   `(~${smearCm.toFixed(0)} cm of height error at 3 m).` +
                   `Expect blurred/doubled surfaces in the octree.`;
            if (state.sweepSettledBypass) {
                hint += ' \u26a0 could not clear require_settled on ' +
                        'lidar_3d_processor_node \u2014 reporting the mount ' +
                        'as settled instead so clouds still publish.';
            }
        } else {
            hint = 'Holding still at each station \u2014 every ray in a ' +
                   'dwell shares one transform (no smear). Production path.';
        }
        if (state.sweepNote) hint += `[${state.sweepNote}]`;
        elements.sweepConfigHint.textContent = hint;
    }
}

function updateScan3dUI() {
    if (elements.scan3dToggle) {
        elements.scan3dToggle.classList.toggle('active', state.scan3dEnabled);
    }
    if (elements.slamScan3dBtn) {
        elements.slamScan3dBtn.textContent = state.scan3dEnabled ? "3D Scan: ON" : "3D Scan: OFF";
        elements.slamScan3dBtn.classList.toggle('btn-nav-active', state.scan3dEnabled);
    }
}

// Nav tab health: a SLAM line that says when SLAM is running but getting no
// scans or producing no map, and an AMCL localization badge from the pose
// covariance (good / converging / lost).
const SLAM_FIRST_MAP_GRACE_S = 15;
// Navigate / Map mode for the Navigation tab. Remembered across reloads;
// starting SLAM switches to Map, launching Nav2 or sending a goal to Navigate.
const NAV_MODE_KEY = 'x3.nav.mode';
function setNavMode(mode, remember = true) {
    const tools = document.getElementById('navigation-tools');
    if (!tools || (mode !== 'navigate' && mode !== 'map')) return;
    tools.dataset.mode = mode;
    tools.querySelectorAll('[data-nav-mode-btn]').forEach((b) =>
        b.classList.toggle('active', b.dataset.navModeBtn === mode));
    if (remember) { try { localStorage.setItem(NAV_MODE_KEY, mode); } catch (_) {} }
}
(function setupNavModes() {
    const tools = document.getElementById('navigation-tools');
    if (!tools) return;
    tools.querySelectorAll('[data-nav-mode-btn]').forEach((b) =>
        b.addEventListener('click', () => setNavMode(b.dataset.navModeBtn)));
    let saved = null;
    try { saved = localStorage.getItem(NAV_MODE_KEY); } catch (_) {}
    setNavMode(saved || 'navigate', false);
    const on = (id, mode) => {
        const el = document.getElementById(id);
        if (el) el.addEventListener('click', () => setNavMode(mode));
    };
    on('start-slam-btn', 'map');
    on('launch-nav2-btn', 'navigate');
})();

function updateNavHealth(h, slamActive, navPhase) {
    const line = document.getElementById('slam-health');
    const badge = document.getElementById('nav-loc-badge');
    if (!h) {
        if (line) line.style.display = 'none';
        if (badge) badge.style.display = 'none';
        return;
    }
    if (line) {
        if (!slamActive) {
            state.nav._slamStartT = null;
            line.style.display = 'none';
        } else {
            const now = performance.now() / 1000;
            if (state.nav._slamStartT == null) state.nav._slamStartT = now;
            const running = now - state.nav._slamStartT;
            const hz = h.scan_hz;
            const age = h.map_age_s;
            let cls = 'ok', text;
            if (hz != null && hz < 1) {
                cls = 'bad';
                text = `SLAM running but receiving no lidar scans (/scan ${hz.toFixed(1)} Hz). It is not mapping.`;
            } else if (age == null || age > running + 1) {
                // No /map since this SLAM session started.
                cls = running > SLAM_FIRST_MAP_GRACE_S ? 'bad' : 'warn';
                text = running > SLAM_FIRST_MAP_GRACE_S
                    ? `SLAM running ${running.toFixed(0)} s but has published no map yet.`
                    : 'SLAM starting, waiting for the first map…';
            } else if (age > 10) {
                cls = 'warn';
                text = `SLAM map not updated for ${age.toFixed(0)} s (scans ${hz != null ? hz.toFixed(1) : '?'} Hz). Map updates pause while the robot is still.`;
            } else {
                text = `SLAM mapping: scans ${hz != null ? hz.toFixed(1) : '?'} Hz, map updated ${age.toFixed(0)} s ago.`;
            }
            line.className = 'nav-hint slam-health ' + cls;
            line.textContent = text;
            line.style.display = '';
        }
    }
    if (h.laser_yaw != null) state.nav.laserYaw = h.laser_yaw;
    const sp = document.getElementById('nav-speed');
    if (sp) sp.textContent = h.speed != null ? h.speed.toFixed(2) : '—';
    if (badge) {
        // nav_phase is IDLE even when Nav2 was never launched; use the launch flag.
        const navUp = !!state.nav.nav2Running && navPhase !== 'UNAVAILABLE';
        if (slamActive || !navUp) { badge.style.display = 'none'; return; }
        const a = h.amcl;
        let cls, text, tip;
        if (!a) {
            cls = 'lost'; text = 'NOT LOCALIZED';
            tip = 'No AMCL pose yet. Use Set Initial Pose or Auto Pose.';
        } else {
            const deg = a.syaw * 180 / Math.PI;
            if (a.sxy < 0.15 && deg < 8) cls = 'good', text = 'LOCALIZED';
            else if (a.sxy < 0.5 && deg < 25) cls = 'converging', text = 'CONVERGING';
            else cls = 'lost', text = 'LOST';
            tip = `AMCL ±${a.sxy.toFixed(2)} m, ±${deg.toFixed(0)}°; pose ${a.age_s.toFixed(0)} s old ` +
                  '(AMCL only republishes after the robot moves).';
        }
        badge.className = 'nav-loc-badge ' + cls;
        badge.textContent = text;
        badge.title = tip;
        badge.style.display = '';
    }
}

function updateSlamStatus(active) {
    const wasActive = state.slamActive;
    state.slamActive = active;
    // Opening the tab while SLAM is already running: show the mapping controls.
    if (active && !wasActive && !state.nav._navModeAutoDone) {
        state.nav._navModeAutoDone = true;
        setNavMode('map', false);
    }

    // On SLAM activation, reset the frame counter so the first-frame deferral
    // in handleMapuFrame suppresses the unsettled initial map, and request an
    // immediate map frame. Subsequent frames arrive via map_push_loop server push.
    if (active && !wasActive) {
        state.nav._mapUpdateCount = 0;
        sendMessage({ type: 'request_live_map' });
    }

    const { startSlamBtn, stopSlamBtn, startSlam3dBtn, stopSlam3dBtn, slamStatusText } = elements;
    if (startSlamBtn) startSlamBtn.style.display = active ? 'none' : 'inline-block';
    if (stopSlamBtn) stopSlamBtn.style.display = active ? 'inline-block' : 'none';

    const active3d = !!status.slam_3d_active;
    if (startSlam3dBtn) startSlam3dBtn.style.display = active3d ? 'none' : 'inline-block';
    if (stopSlam3dBtn) stopSlam3dBtn.style.display = active3d ? 'inline-block' : 'none';

    if (slamStatusText) {
        slamStatusText.textContent = active
            ? 'SLAM active — drive to build map, or use Auto-Explore below'
            : '';
    }
    // Frontier button gating is owned by updateNavStatus (requires SLAM + Nav2)
}

const FRONTIER_STATE_COLORS = {
    IDLE: { bg: 'var(--bg-tertiary)', color: 'var(--text-muted)' },
    SELECTING: { bg: 'var(--accent-bg)', color: 'var(--accent)' },
    EXPLORING: { bg: 'var(--ok-bg)', color: 'var(--ok-bright)' },
    COMPLETE: { bg: 'var(--ok-bg)', color: 'var(--ok-bright)' },
    STOPPING: { bg: 'var(--bad-bg)', color: 'var(--bad-bright)' },
    STOPPED: { bg: 'var(--bad-bg)', color: 'var(--bad-bright)' },
    BLOCKED: { bg: 'var(--bad-bg)', color: 'var(--bad-bright)' },
};

function updateFrontierStatus(frontier) {
    const { frontierBtn, frontierStateBadge, frontierStats,
            frontierVisited, frontierFound, frontierStatusText } = elements;
    if (!frontierStateBadge) return;

    const fstate = frontier.frontier_state || 'IDLE';
    const isActive = fstate === 'EXPLORING' || fstate === 'SELECTING';
    state.frontierActive = isActive;

    // Badge color
    const scheme = FRONTIER_STATE_COLORS[fstate] || FRONTIER_STATE_COLORS.IDLE;
    frontierStateBadge.textContent = fstate;
    frontierStateBadge.style.background = scheme.bg;
    frontierStateBadge.style.color = scheme.color;

    // Button label
    if (frontierBtn) {
        if (fstate === 'STOPPING') {
            frontierBtn.textContent = 'Stopping…';
            frontierBtn.disabled = true;
        } else {
            frontierBtn.textContent = isActive ? 'Stop Auto-Explore' : 'Start Auto-Explore';
        }
        frontierBtn.classList.toggle('btn-nav-danger', isActive);
    }

    // Stats
    if (frontierStats) {
        const hasStats = frontier.frontiers_found > 0 || frontier.frontiers_visited > 0;
        frontierStats.style.display = hasStats ? 'inline' : 'none';
        if (frontierVisited) frontierVisited.textContent = frontier.frontiers_visited;
        if (frontierFound) frontierFound.textContent = frontier.frontiers_found;
    }

    // Status hint
    if (frontierStatusText) {
        if (frontier.frontier_reason) {
            frontierStatusText.textContent = frontier.frontier_reason;
        } else if (fstate === 'EXPLORING' && frontier.current_goal) {
            const [gx, gy] = frontier.current_goal;
            frontierStatusText.textContent =
                `Navigating to frontier (${gx.toFixed(2)}, ${gy.toFixed(2)})`;
        } else if (fstate === 'COMPLETE') {
            frontierStatusText.textContent = 'Exploration complete';
        } else if (fstate === 'SELECTING') {
            frontierStatusText.textContent = 'Selecting next frontier…';
        } else {
            frontierStatusText.textContent = '';
        }
    }
}

function updatePatrolUI() {
    const {
        addMarkersBtn, startPatrolBtn, stopPatrolBtn,
        undoMarkerBtn, clearMarkersBtn, patrolStatusText,
    } = elements;
    const p = state.nav.patrol;
    const pstate = p.state || 'IDLE';
    const active = pstate === 'PATROLLING' || pstate === 'RETURNING_FIRST';
    const count = state.nav.markers.length;

    if (addMarkersBtn) {
        addMarkersBtn.disabled = active;
        if (active && state.nav.mapMode === 'add_markers') {
            state.nav.mapMode = 'navigate';
            addMarkersBtn.classList.remove('active');
            updateNavHint();
        }
    }
    if (startPatrolBtn) {
        startPatrolBtn.style.display = active ? 'none' : '';
        startPatrolBtn.disabled = active || count < 2 || state.nav.status === 'UNAVAILABLE';
    }
    if (stopPatrolBtn) {
        stopPatrolBtn.style.display = active ? '' : 'none';
        stopPatrolBtn.textContent = pstate === 'RETURNING_FIRST' ? ' Force Stop' : ' Stop Patrol';
    }
    if (undoMarkerBtn) undoMarkerBtn.disabled = active || count === 0;
    if (clearMarkersBtn) clearMarkersBtn.disabled = active || count === 0;

    if (patrolStatusText) {
        patrolStatusText.style.color = pstate === 'FAILED' ? 'var(--bad-bright)' : 'var(--text-muted)';
        if (pstate === 'PATROLLING') {
            const idx = (p.activeIndex ?? 0) + 1;
            patrolStatusText.textContent = `Patrolling → #${idx}/${p.markerCount || count} (leg ${p.legCount || 1})`;
        } else if (pstate === 'RETURNING_FIRST') {
            patrolStatusText.textContent = 'Returning to marker #1…';
        } else if (pstate === 'FAILED') {
            patrolStatusText.textContent = p.reason || 'Patrol failed';
        } else {
            patrolStatusText.textContent = count === 0
                ? 'No markers'
                : `${count} marker${count === 1 ? '' : 's'} placed`;
        }
    }
}

function updatePatrolStatus(patrol) {
    const prevActive = state.nav.patrol.activeIndex;
    const prevState = state.nav.patrol.state;
    state.nav.patrol = {
        state: patrol.state || 'IDLE',
        activeIndex: patrol.active_index ?? null,
        markerCount: patrol.marker_count ?? 0,
        legCount: patrol.leg_count ?? 0,
        returnToFirst: !!patrol.return_to_first,
        mode: patrol.mode || 'ping_pong',
        reason: patrol.reason || null,
    };
    updatePatrolUI();
    if (prevActive !== state.nav.patrol.activeIndex || prevState !== state.nav.patrol.state) {
        drawNavMap();
    }
}

// =================================================================
// Initialization
// =================================================================
document.addEventListener('DOMContentLoaded', () => {
    // Initialize 3D Viewport with delay to ensure layout
    setTimeout(init3DViewport, 100);

    // Initialize logic
    let savedIP = localStorage.getItem('viam_robot_ip');
    if (!savedIP && window.location.hostname && window.location.hostname !== 'localhost' && window.location.hostname !== '127.0.0.1') {
        savedIP = window.location.hostname;
    }
    if (savedIP && elements.robotIp) {
        elements.robotIp.value = savedIP;
    }

    const modelSelect = document.getElementById('model-select');
    if (modelSelect) {
        modelSelect.addEventListener('change', (e) => {
            const selectedModel = e.target.value;
            sendMessage({
                type: "set_model",
                model: selectedModel
            });
        });
    }

    // Class filter toggle — Cans Only All Classes
    const classFilterBtn = document.getElementById('class-filter-toggle');
    if (classFilterBtn) {
        let allClassesActive = false;
        classFilterBtn.addEventListener('click', () => {
            allClassesActive = !allClassesActive;
            sendMessage({ type: "set_classes", all_classes: allClassesActive });
            updateClassFilterBtn(classFilterBtn, allClassesActive);
        });
    }

    // Label overlay toggle — Labels On Labels Off
    const labelToggleBtn = document.getElementById('label-toggle');
    if (labelToggleBtn) {
        let labelsOn = true;
        labelToggleBtn.addEventListener('click', () => {
            labelsOn = !labelsOn;
            state.showDetectionLabels = labelsOn;   // the GUI draws the boxes now
            sendMessage({ type: "set_labels", show_labels: labelsOn });
            updateLabelToggleBtn(labelToggleBtn, labelsOn);
        });
    }

    // Data capture toolbar expand/collapse
    const dataToolsToggle = document.getElementById('data-tools-toggle');
    const cameraToolbarSecondary = document.getElementById('camera-toolbar-secondary');
    if (dataToolsToggle && cameraToolbarSecondary) {
        dataToolsToggle.addEventListener('click', () => {
            const isVisible = cameraToolbarSecondary.style.display !== 'none';
            cameraToolbarSecondary.style.display = isVisible ? 'none' : 'flex';
            dataToolsToggle.textContent = isVisible ? 'Data' : 'Close';
        });
    }

    // Init Navigation Panel
    initNavPanel();
    initLidarWorker(); // Step 2: transfer lidar canvas to Web Worker
    initNavMapWebGL(); // Step 4: init WebGL context for costmap texture

    // Init SLAM Controls
    initSlamControls();

    // Init Visuals
    updateVisuals(0, elements.leftFill, elements.leftThumb);
    updateVisuals(0, elements.rightFill, elements.rightThumb);

    // Start Render Loop
    requestAnimationFrame(renderLoop);
});

// =================================================================
// Render Loop (Centralized Update)
// =================================================================
function renderLoop(timestamp) {
    // 1. Poll Gamepad (auto-discovers and visualizes sticks even if offline)
    pollGamepad();

    if (state.connected) {

        // 2. Update UI from latest data (only when new readout arrived)
        if (state.needsUIUpdate) {
            updateUI();
            state.needsUIUpdate = false;
        }

        // 3. Draw Lidar (main-thread fallback when worker not available)
        if (state.lidarEnabled && state.needsLidarUpdate) {
            if (!state.lidarWorker) drawLidar(state.latestData.lidarPoints);
            state.needsLidarUpdate = false;
        }

        // 4. Redraw nav map at ~10 FPS (robot pose updates continuously)
        if ((state.nav.mapImage || state.nav.mapBitmap || state.nav.rawPixels || state.slamActive) &&
            timestamp - (state.nav._lastDrawTime || 0) > 100) {
            drawNavMap();
            state.nav._lastDrawTime = timestamp;
        }
    }

    // 4. Update 3D Scene (Always update controls/render if initialized)
    if (renderer3D && scene3D && camera3D) {
        controls3D.update();
        if (state.needs3DUpdate && state.latestData.robotPose) {
            update3DSceneContent();
            state.needs3DUpdate = false;
        }
        renderer3D.render(scene3D, camera3D);
    }

    requestAnimationFrame(renderLoop);
}

// =================================================================
// WebSocket Connection
// =================================================================
function connect() {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) return;

    updateConnectionStatus('connecting');
    const serverUrl = getServerAddress();
    console.log(`Connecting to ${serverUrl}`);
    state.ws = new WebSocket(serverUrl);
    state.ws.binaryType = 'arraybuffer';

    state.ws.onopen = () => {
        state.connected = true;
        state.cameraViewSent = null;   // the server starts each client as "visible"; resync
        state.sessionStartTime = Date.now();
        updateConnectionStatus('connected');
        if (elements.controlArea) elements.controlArea.classList.remove('disabled-overlay');

        if (elements.robotIp && elements.robotIp.value) {
            localStorage.setItem('viam_robot_ip', elements.robotIp.value);
        }

        // Start session timer
        if (state.sessionTimerInterval) clearInterval(state.sessionTimerInterval);
        state.sessionTimerInterval = setInterval(updateSessionTimer, 1000);

        // Connect Foxglove bridge for /map and /scan (non-fatal if bridge not running)
        connectFoxglove();
    };

    state.ws.onclose = () => {
        resetCameraFeeds();
        state.connected = false;
        updateConnectionStatus('disconnected');
        if (elements.controlArea) elements.controlArea.classList.add('disabled-overlay');
        state.ws = null;
        disconnectFoxglove();
        // The video must not outlive the control channel: it would keep loading
        // the very link whose congestion may have dropped the socket.
        stopWebRTCCamera('WebSocket closed');
    };

    state.ws.onerror = () => {
        state.connected = false;
        updateConnectionStatus('error');
        if (elements.controlArea) elements.controlArea.classList.add('disabled-overlay');
        state.ws = null;
        disconnectFoxglove();
        stopWebRTCCamera('WebSocket error');
    };

    state.ws.onmessage = (event) => {
        if (event.data instanceof ArrayBuffer) {
            handleBinaryFrame(event.data);
            return;
        }
        try {
            const data = JSON.parse(event.data);
            handleMessage(data);
        } catch (e) {
            console.error("Message parse error:", e);
        }
    };
}

function getServerAddress() {
    const hostInput = elements.robotIp;
    if (hostInput && hostInput.value && hostInput.value !== '192.168.1.X') {
        return `ws://${hostInput.value}:${DEFAULT_PORT}`;
    }
    const pageHost = window.location.hostname;
    if (pageHost && pageHost !== 'localhost' && pageHost !== '127.0.0.1') {
        return `ws://${pageHost}:${DEFAULT_PORT}`;
    }
    return `ws://besto.local:${DEFAULT_PORT}`;
}

function getFoxgloveAddress() {
    const hostInput = elements.robotIp;
    let host = (hostInput && hostInput.value && hostInput.value !== '192.168.1.X')
        ? hostInput.value
        : '';
    if (!host) {
        const pageHost = window.location.hostname;
        if (pageHost && pageHost !== 'localhost' && pageHost !== '127.0.0.1') {
            host = pageHost;
        } else {
            host = 'besto.local';
        }
    }
    return `ws://${host}:8765`;
}

// =================================================================
// Foxglove Bridge Utilities
// =================================================================

/**
 * Convert a sensor_msgs/LaserScan JSON object (from Foxglove JSON encoding)
 * into a Float32Array([x0,y0,x1,y1,...]) in metres, robot frame.
 * Mirrors ROS2Bridge._scan_cb but runs entirely client-side.
 */
function foxgloveScanToXY(scan) {
    const { angle_min, angle_increment, range_min, range_max, ranges } = scan;
    const MIN_RANGE = Math.max(range_min, 0.15);
    const pts = [];
    for (let i = 0; i < ranges.length; i++) {
        const r = ranges[i];
        if (!isFinite(r) || r < MIN_RANGE || r > range_max) continue;
        const angle = angle_min + i * angle_increment;
        pts.push(r * Math.cos(angle), -(r * Math.sin(angle)));
    }
    return new Float32Array(pts);
}

/**
 * Convert a nav_msgs/OccupancyGrid JSON object into the pixel buffer and
 * metadata used by the nav map renderer. Mirrors pop_map_update() pixel logic.
 * Returns { pixels:Uint8Array, width, height, resolution, origin_x, origin_y, origin_yaw }
 */
function foxgloveGridToPixels(grid) {
    const { width, height, resolution } = grid.info;
    const origin_x = grid.info.origin.position.x;
    const origin_y = grid.info.origin.position.y;
    const q = grid.info.origin.orientation;
    const origin_yaw = Math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                                   1.0 - 2.0 * (q.y * q.y + q.z * q.z));
    const data = grid.data; // Int8Array or plain Array: -1=unknown, 0=free, 100=occupied

    // Map occupancy values greyscale: unknown128, free255, occupied0
    const flat = new Uint8Array(width * height);
    for (let i = 0; i < data.length; i++) {
        const v = data[i];
        flat[i] = v < 0 ? 128 : v === 0 ? 255 : 0;
    }

    // flipud: ROS maps have row 0 at the bottom; canvas has row 0 at the top
    const pixels = new Uint8Array(width * height);
    for (let row = 0; row < height; row++) {
        const srcRow = height - 1 - row;
        pixels.set(flat.subarray(srcRow * width, (srcRow + 1) * width), row * width);
    }

    return { pixels, width, height, resolution, origin_x, origin_y, origin_yaw };
}

// =================================================================
// Foxglove WebSocket Client
// =================================================================

function connectFoxglove() {
    const fg = state.foxglove;

    // Don't open a second connection while one is live or pending
    if (fg.ws && (fg.ws.readyState === WebSocket.OPEN ||
                  fg.ws.readyState === WebSocket.CONNECTING)) return;

    const url = getFoxgloveAddress();
    console.log(`[foxglove] Connecting to ${url}`);
    const ws = new WebSocket(url, ['foxglove.sdk.v1']);
    ws.binaryType = 'arraybuffer';
    fg.ws = ws;

    ws.onopen = () => {
        console.log('[foxglove] Bridge connected');
        fg.reconnectDelay = 1000; // reset backoff on success
        // Reset map frame counter so first-frame suppression re-applies on reconnect
        state.nav._mapUpdateCount = 0;
    };

    ws.onmessage = (event) => {
        if (event.data instanceof ArrayBuffer) {
            handleFoxgloveBinaryFrame(event.data);
        } else {
            try {
                handleFoxgloveTextMessage(JSON.parse(event.data));
            } catch (e) {
                console.error('[foxglove] Text parse error:', e);
            }
        }
    };

    ws.onclose = () => {
        console.warn(`[foxglove] Connection closed — retrying in ${fg.reconnectDelay}ms`);
        fg.ws = null;
        _resetFoxgloveSubscriptions();
        // Only reconnect if the main server is still connected
        if (state.connected) {
            fg.reconnectTimer = setTimeout(() => {
                fg.reconnectDelay = Math.min(fg.reconnectDelay * 2, 10000);
                connectFoxglove();
            }, fg.reconnectDelay);
        }
    };

    ws.onerror = () => {
        // onclose will fire immediately after onerror, which handles retry
        console.warn('[foxglove] WebSocket error — bridge may not be running');
    };
}

function disconnectFoxglove() {
    const fg = state.foxglove;
    if (fg.reconnectTimer) {
        clearTimeout(fg.reconnectTimer);
        fg.reconnectTimer = null;
    }
    if (fg.ws) {
        fg.ws.onclose = null; // suppress auto-reconnect
        fg.ws.close();
        fg.ws = null;
    }
    _resetFoxgloveSubscriptions();
    console.log('[foxglove] Disconnected');
}

function _resetFoxgloveSubscriptions() {
    const fg = state.foxglove;
    fg.channelMap = {};
    fg.topicToSubId = {};
    fg.topicToChannelId = {};
    fg.subIdCounter = 1;
}

/**
 * Send an unsubscribe message for a specific topic (e.g. when lidar is toggled off).
 */
function foxgloveUnsubscribe(topic) {
    const fg = state.foxglove;
    const subId = fg.topicToSubId[topic];
    if (subId === undefined) return;
    if (fg.ws && fg.ws.readyState === WebSocket.OPEN) {
        fg.ws.send(JSON.stringify({ op: 'unsubscribe', subscriptionIds: [subId] }));
    }
    delete fg.channelMap[subId];
    delete fg.topicToSubId[topic];
    // Keep topicToChannelId so foxgloveResubscribe can find the channel again
}

/**
 * Re-subscribe to a topic that was previously unsubscribed (e.g. when lidar re-enabled).
 * No-op if already subscribed or channel not yet advertised.
 */
function foxgloveResubscribe(topic) {
    const fg = state.foxglove;
    if (fg.topicToSubId[topic] !== undefined) return; // already subscribed
    const channelId = fg.topicToChannelId[topic];
    if (channelId === undefined) return; // channel not yet seen from server
    const subId = fg.subIdCounter++;
    fg.channelMap[subId] = topic;
    fg.topicToSubId[topic] = subId;
    if (fg.ws && fg.ws.readyState === WebSocket.OPEN) {
        fg.ws.send(JSON.stringify({
            op: 'subscribe',
            subscriptions: [{ id: subId, channelId, encoding: 'json' }],
        }));
        console.log(`[foxglove] Re-subscribed to ${topic}`);
    }
}

function updateConnectionStatus(status) {
    if (!elements.statusDot) return;
    elements.statusDot.className = 'status-dot';

    switch (status) {
        case 'connected':
            elements.statusDot.classList.add('connected');
            if (elements.statusText) elements.statusText.textContent = 'Connected';
            if (elements.connectBtn) {
                elements.connectBtn.textContent = 'Connected';
                elements.connectBtn.disabled = true;
            }
            if (elements.disconnectBtn) elements.disconnectBtn.style.display = 'inline-flex';
            break;
        case 'connecting':
            elements.statusDot.classList.add('connecting');
            if (elements.statusText) elements.statusText.textContent = 'Connecting...';
            if (elements.connectBtn) {
                elements.connectBtn.textContent = 'Connecting...';
                elements.connectBtn.disabled = true;
            }
            break;
        case 'error':
            if (elements.statusText) elements.statusText.textContent = 'Connection failed';
            if (elements.connectBtn) {
                elements.connectBtn.textContent = 'Retry';
                elements.connectBtn.disabled = false;
            }
            break;
        default:
            if (elements.statusText) elements.statusText.textContent = 'Disconnected';
            if (elements.connectBtn) {
                elements.connectBtn.textContent = 'Connect';
                elements.connectBtn.disabled = false;
            }
            if (elements.disconnectBtn) elements.disconnectBtn.style.display = 'none';
    }
}

function sendMessage(data) {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify(data));
    }
}

// =================================================================
// Binary Frame Handling (Steps 1, 3)
// =================================================================
function handleBinaryFrame(buf) {
    if (buf.byteLength < 4) return;
    const tag = String.fromCharCode(...new Uint8Array(buf, 0, 4));

    if (tag === 'LIDR') {
        const pts = new Float32Array(buf, 4);
        state.latestData.lidarPoints = pts;
        state.latestData.lidarFrame = 'server';
        state.needsLidarUpdate = true;

        // Obstacle proximity rumble disabled
        // if (pts.length >= 2) {
        // const OBSTACLE_THRESHOLD = 0.35;
        // let minDist = Infinity;
        // for (let i = 0; i < pts.length; i += 2) {
        // const d = Math.sqrt(pts[i] * pts[i] + pts[i + 1] * pts[i + 1]);
        // if (d < minDist) minDist = d;
        // }
        // const now = Date.now();
        // if (minDist < OBSTACLE_THRESHOLD && now - state.lastObstacleRumble > 1000) {
        // state.lastObstacleRumble = now;
        // const intensity = Math.max(0.2, 1 - (minDist / OBSTACLE_THRESHOLD));
        // rumble(intensity * 0.7, intensity * 0.4, 200);
        // }
        // }

        // Dispatch to lidar worker if active (Step 2); keep pts in state for nav map overlay
        if (state.lidarWorker) {
            const copy = pts.buffer.slice(0);
            state.lidarWorker.postMessage({ type: 'draw', buffer: copy }, [copy]);
        }
        return;
    }

    if (tag === 'MAPU') {
        handleMapuFrame(buf);
        return;
    }

    const bytes = new Uint8Array(buf);
    if (tag === 'CAM1') {
        const role = ['Front', 'Rear', 'Left', 'Right'][bytes[4]];
        if (role && bytes[6] === 0xff && bytes[7] === 0xd8) {
            receiveCameraJpeg(role, bytes.subarray(6), Boolean(bytes[5] & 1));
        }
    } else if (bytes[0] === 0xff && bytes[1] === 0xd8) {
        receiveCameraJpeg('Primary', bytes, true);
    }
}

// Decode off the main thread via createImageBitmap and blit to a reused canvas —
// avoids the per-frame createObjectURL/revokeObjectURL churn of the old <img> path.
// One decode in flight, newest frame wins: a frame that arrives mid-decode replaces
// any older waiting one, so a slow decode drops stale frames instead of queueing them
// (and frames can no longer paint out of order). Nothing is decoded while the Drive
// tab is hidden.
let _camDecoding = false, _camPending = null;
const cameraFeeds = new Map();
const cameraSelect = document.getElementById('camera-role');
const cameraRoleControl = document.getElementById('camera-role-control');
let cameraGeneration = 0;
let cameraChosenByUser = false;
const cameraStatus = document.getElementById('camera-feed-status');
setInterval(() => {
    const now = performance.now();
    if (cameraSelect.value === 'All') {
        // Offline cameras show as chips under the grid; no status text needed.
        cameraStatus.textContent = '';
        return;
    }
    const frame = cameraFeeds.get(cameraSelect.value);
    cameraStatus.textContent = frame && now - frame.received > 2000
        ? 'Feed paused' : '';
}, 500);

function resetCameraFeeds() {
    cameraGeneration++;
    cameraChosenByUser = false;
    cameraStatus.textContent = "";
    _camPending = null;
    cameraFeeds.clear();
    cameraSelect.replaceChildren();
    syncCameraSegments();
    cameraRoleControl.hidden = true;
    cameraGrid.replaceChildren();
    cameraGridTiles.clear();
    setCameraGridMode(false);
}

// "All" view: every role in its own tile, each with its own one-in-flight decode.
// The grid is laid out to FIT the panel (no scrolling): rows x cols are chosen
// from the number of live cameras and the space available, so each tile is as
// large as it can be while keeping its camera's aspect ratio (letterboxed).
// A camera whose last frame is older than CAMERA_STALE_MS drops out of the grid
// and shows as a small grey chip instead (or is hidden, with the toggle).
const CAMERA_ALL = 'All';
const CAMERA_STALE_MS = 2000;
const CAMERA_ORDER = ['Front', 'Left', 'Right', 'Rear', 'Primary'];
const cameraGrid = document.getElementById('camera-grid');
const cameraOfflineStrip = document.getElementById('camera-offline-strip');
const cameraHideOffline = document.getElementById('camera-hide-offline');
const cameraHideOfflineControl = document.getElementById('camera-hide-offline-control');
const cameraGridTiles = new Map();
try { cameraHideOffline.checked = localStorage.getItem('x3.cam.hideOffline') === '1'; } catch (e) {}
cameraHideOffline.addEventListener('change', () => {
    try { localStorage.setItem('x3.cam.hideOffline', cameraHideOffline.checked ? '1' : '0'); } catch (e) {}
    layoutCameraGrid();
});

function setCameraGridMode(on) {
    cameraGrid.style.display = on ? 'grid' : 'none';
    cameraHideOfflineControl.hidden = !on;
    if (!on) cameraOfflineStrip.hidden = true;
    if (on) {
        elements.cameraCanvas.style.display = 'none';
        if (elements.cameraPlaceholder) elements.cameraPlaceholder.style.display = 'none';
        layoutCameraGrid();
    }
}

function cameraGridTile(role) {
    let tile = cameraGridTiles.get(role);
    if (tile) return tile;
    const box = document.createElement('div');
    box.className = 'camera-tile';
    const cvs = document.createElement('canvas');
    cvs.className = 'camera-tile-feed';
    const chip = document.createElement('div');
    chip.className = 'overlay-chip';
    chip.textContent = role.toUpperCase();
    box.append(cvs, chip);
    const before = [...cameraGridTiles.entries()]
        .find(([r]) => CAMERA_ORDER.indexOf(r) > CAMERA_ORDER.indexOf(role));
    cameraGrid.insertBefore(box, before ? before[1].box : null);
    tile = {role, box, cvs, decoding: false, pending: null, aspect: 4 / 3, live: true};
    cameraGridTiles.set(role, tile);
    layoutCameraGrid();
    return tile;
}

// Height the grid may use: the cap the single-camera view gets in this layout
// (the feed's computed max-height, set per breakpoint in dashboard/mobile.css,
// already sized so the card fits the window in each layout). Not the space
// below the grid's current position: in the stacked phone layout the card sits
// below the fold and that would shrink the grid to nothing.
function cameraGridHeight() {
    const cap = parseFloat(getComputedStyle(elements.cameraCanvas).maxHeight);
    const h = Number.isFinite(cap) ? cap : window.innerHeight * 0.6;
    return Math.max(160, Math.min(h, window.innerHeight * 0.9));
}

// Best rows x cols for n tiles of aspect `aspect` in a W x H box: maximise tile size.
function bestCameraGrid(n, W, H, gap, aspect) {
    let best = {cols: 1, rows: n, w: 0};
    for (let cols = 1; cols <= n; cols++) {
        const rows = Math.ceil(n / cols);
        const w = Math.min((W - gap * (cols - 1)) / cols, ((H - gap * (rows - 1)) / rows) * aspect);
        if (w > best.w + 0.5) best = {cols, rows, w};
    }
    return best;
}

function layoutCameraGrid() {
    if (cameraGrid.style.display === 'none') return;
    const now = performance.now();
    const live = [], offline = [];
    cameraGridTiles.forEach(tile => {
        const f = cameraFeeds.get(tile.role);
        tile.live = !!f && now - f.received <= CAMERA_STALE_MS;
        (tile.live ? live : offline).push(tile);
    });
    const hide = cameraHideOffline.checked;
    offline.forEach(t => { t.box.style.display = 'none'; });
    const chips = offline.map(t => {
        const c = document.createElement('span');
        c.className = 'camera-offline-chip';
        c.textContent = `${t.role} \u00b7 offline`;
        return c;
    });
    cameraOfflineStrip.replaceChildren(...chips);
    cameraOfflineStrip.hidden = hide || !chips.length;
    const n = live.length;
    if (!n) { cameraGrid.style.gridTemplateColumns = ''; return; }
    const gap = 8;
    const W = cameraGrid.clientWidth || cameraGrid.parentElement.clientWidth;
    const H = cameraGridHeight() - (cameraOfflineStrip.hidden ? 0 : 34);
    const aspect = live.reduce((a, t) => a + t.aspect, 0) / n;
    const g = bestCameraGrid(n, W, H, gap, aspect);
    const tw = Math.floor(g.w), th = Math.floor(g.w / aspect);
    cameraGrid.style.gridTemplateColumns = `repeat(${g.cols}, ${tw}px)`;
    cameraGrid.style.gap = `${gap}px`;
    live.forEach(t => {
        t.box.style.display = '';
        t.box.style.width = `${tw}px`;
        t.box.style.height = `${th}px`;
    });
}

window.addEventListener('resize', layoutCameraGrid);
if (window.ResizeObserver) new ResizeObserver(layoutCameraGrid).observe(cameraGrid.parentElement);
setInterval(() => {
    // Re-layout only when some camera crossed the stale line.
    const now = performance.now();
    for (const t of cameraGridTiles.values()) {
        const f = cameraFeeds.get(t.role);
        if ((!!f && now - f.received <= CAMERA_STALE_MS) !== t.live) { layoutCameraGrid(); break; }
    }
}, 500);

function showCameraGridJpeg(frame) {
    if (frame.generation !== cameraGeneration || cameraSelect.value !== CAMERA_ALL) return;
    const tile = cameraGridTile(frame.role);
    if (!cameraGrid.offsetParent) return;
    if (tile.decoding) { tile.pending = frame; return; }
    tile.decoding = true;
    createImageBitmap(new Blob([frame.buf], { type: 'image/jpeg' })).then(bitmap => {
        if (frame.generation !== cameraGeneration || cameraSelect.value !== CAMERA_ALL) {
            bitmap.close();
            return;
        }
        const cvs = tile.cvs;
        const aspect = bitmap.width / bitmap.height;
        if (Math.abs(aspect - tile.aspect) > 0.01) { tile.aspect = aspect; layoutCameraGrid(); }
        if (!tile.live) layoutCameraGrid();
        const shown = Math.min(tile.box.clientWidth, tile.box.clientHeight * aspect) || bitmap.width;
        const w = Math.max(bitmap.width, Math.min(1280, Math.round(shown * (window.devicePixelRatio || 1))));
        const h = Math.round(w * bitmap.height / bitmap.width);
        if (cvs.width !== w || cvs.height !== h) { cvs.width = w; cvs.height = h; cvs._ctx = null; }
        const ctx = cvs._ctx || (cvs._ctx = cvs.getContext('2d'));
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(bitmap, 0, 0, w, h);
        bitmap.close();
        if (frame.detections) drawDetectionBoxes(ctx, w, h);
        state.latestData.fps._renderFrames++;
    }).catch(() => {}).finally(() => {
        tile.decoding = false;
        const next = tile.pending;
        tile.pending = null;
        if (next) showCameraGridJpeg(next);
    });
}

function receiveCameraJpeg(role, buf, detections) {
    if (!cameraFeeds.has(role)) {
        const allOpt = [...cameraSelect.options].find(o => o.value === CAMERA_ALL);
        cameraSelect.insertBefore(new Option(role, role), allOpt || null);
    }
    const frame = {role, buf, detections, generation: cameraGeneration, received: performance.now()};
    cameraFeeds.set(role, frame);
    if (cameraFeeds.size >= 2 && ![...cameraSelect.options].some(o => o.value === CAMERA_ALL)) {
        cameraSelect.add(new Option('All (grid)', CAMERA_ALL));
    }
    cameraRoleControl.hidden = cameraFeeds.size === 1 && role === 'Primary';
    // Until the user picks a view: the grid once there are two cameras (not
    // over the WebRTC video), Front while it is the only one.
    if (!cameraChosenByUser) {
        if (cameraFeeds.size >= 2 && !state.webrtcCamStarted) {
            if (cameraSelect.value !== CAMERA_ALL) {
                cameraSelect.value = CAMERA_ALL;
                setCameraGridMode(true);
                syncCameraSegments();
                cameraFeeds.forEach(showCameraGridJpeg);
                return;
            }
        } else if (role === 'Front') {
            cameraSelect.value = role;
        }
    }
    syncCameraSegments();
    if (cameraSelect.value === CAMERA_ALL) showCameraGridJpeg(frame);
    else if (cameraSelect.value === role) showCameraJpeg(frame);
}

// Segmented buttons mirroring the hidden <select>. Called on every frame, so it
// only rebuilds when the set of cameras changes.
function syncCameraSegments() {
    const box = document.getElementById('camera-role-segments');
    const rank = v => v === CAMERA_ALL ? -1
        : (CAMERA_ORDER.indexOf(v) + 1 || CAMERA_ORDER.length + 1);
    const values = [...cameraSelect.options].map(o => o.value).sort((a, b) => rank(a) - rank(b));
    if (box.dataset.values !== values.join()) {
        box.dataset.values = values.join();
        box.replaceChildren(...values.map(value => {
            const b = document.createElement('button');
            b.type = 'button';
            b.dataset.camera = value;
            b.textContent = value;
            b.addEventListener('click', () => {
                cameraSelect.value = value;
                cameraSelect.dispatchEvent(new Event('change'));
            });
            return b;
        }));
    }
    for (const b of box.children) {
        const pressed = String(b.dataset.camera === cameraSelect.value);
        if (b.getAttribute('aria-pressed') !== pressed) b.setAttribute('aria-pressed', pressed);
    }
}

cameraSelect.addEventListener('change', () => {
    cameraChosenByUser = true;
    syncCameraSegments();
    const all = cameraSelect.value === CAMERA_ALL;
    setCameraGridMode(all);
    if (all) {
        cameraFeeds.forEach(showCameraGridJpeg);
        return;
    }
    const frame = cameraFeeds.get(cameraSelect.value);
    if (frame) showCameraJpeg(frame);
});

function showCameraJpeg(frame) {
    if (frame.generation !== cameraGeneration || frame.role !== cameraSelect.value) return;
    const cvs = elements.cameraCanvas;
    if (!cvs || !cvs.parentElement || !cvs.parentElement.offsetParent) return;
    // WebRTC video already on screen: don't stack a second picture under it.
    if (elements.webrtcCam && elements.webrtcCam.style.display === 'block') return;
    if (_camDecoding) { _camPending = frame; return; }
    _camDecoding = true;
    createImageBitmap(new Blob([frame.buf], { type: 'image/jpeg' })).then(bitmap => {
        if (frame.generation !== cameraGeneration || frame.role !== cameraSelect.value) {
            bitmap.close();
            return;
        }
        // Draw at the size it is displayed (capped), not the 320x240 it was sent
        // at, so the detection boxes and labels drawn on top are sharp.
        const shown = cvs.clientWidth || cvs.parentElement.clientWidth || bitmap.width;
        const w = Math.max(bitmap.width, Math.min(1280, Math.round(shown * (window.devicePixelRatio || 1))));
        const h = Math.round(w * bitmap.height / bitmap.width);
        if (cvs.width !== w || cvs.height !== h) {
            cvs.width = w;
            cvs.height = h;
            cvs._ctx = null;
        }
        const ctx = cvs._ctx || (cvs._ctx = cvs.getContext('2d'));
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(bitmap, 0, 0, w, h);
        bitmap.close();
        if (frame.detections) drawDetectionBoxes(ctx, w, h);
        state.latestData.fps._renderFrames++; // client-side render-rate counter
        if (cvs.style.display === 'none') cvs.style.display = 'block';
        if (elements.cameraPlaceholder && elements.cameraPlaceholder.style.display !== 'none') {
            elements.cameraPlaceholder.style.display = 'none';
        }
    }).catch(() => { /* drop the frame on decode error */ }).finally(() => {
        _camDecoding = false;
        const next = _camPending;
        _camPending = null;
        if (next) showCameraJpeg(next);
    });
}

// YOLO boxes from telemetry, in the coordinates of the server's full-size frame
// (detections_frame). Older servers burn the boxes into the JPEG and send no
// frame size; nothing is drawn for them.
const DETECTION_MAX_AGE_MS = 500;
function drawDetectionBoxes(ctx, w, h) {
    const d = state.latestData;
    const size = d.detectionsFrame;
    if (!d.detectionEnabled || !size || !d.detections || !d.detections.length) return;
    if (d.readoutAt && performance.now() - d.readoutAt > DETECTION_MAX_AGE_MS) return;
    const sx = w / size[0], sy = h / size[1];
    const px = Math.max(1, Math.round(w / 320));
    ctx.lineWidth = 2 * px;
    ctx.font = `600 ${11 * px}px system-ui, sans-serif`;
    ctx.textBaseline = 'top';
    for (const det of d.detections) {
        const [x1, y1, x2, y2] = det.bbox;
        ctx.strokeStyle = '#22c55e';
        ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
        if (state.showDetectionLabels === false) continue;
        const text = `${det.label} ${Math.round(det.conf * 100)}%`;
        const tw = ctx.measureText(text).width + 6 * px;
        const ty = Math.max(0, y1 * sy - 15 * px);
        ctx.fillStyle = 'rgba(21, 128, 61, 0.85)';
        ctx.fillRect(x1 * sx, ty, tw, 15 * px);
        ctx.fillStyle = '#fff';
        ctx.fillText(text, x1 * sx + 3 * px, ty + 2 * px);
    }
}

function handleMapuFrame(buf) {
    const dv = new DataView(buf);
    const width = dv.getUint32(4, false);
    const height = dv.getUint32(8, false);
    const resolution = dv.getFloat32(12, false);
    const origin_x = dv.getFloat32(16, false);
    const origin_y = dv.getFloat32(20, false);
    const origin_yaw = dv.getFloat32(24, false); // map frame Z-rotation (radians)
    const pixels = new Uint8Array(buf, 28); // pixel data starts at byte 28

    // Suppress the first map frame — SLAM Toolbox's initial publish often has an
    // unsettled origin that snaps to the corrected value on the second frame (~500 ms later).
    state.nav._mapUpdateCount = (state.nav._mapUpdateCount || 0) + 1;
    if (state.nav._mapUpdateCount < 2) return;

    // Store raw pixels and meta immediately so WebGL + render loop can draw without
    // waiting for the async createImageBitmap call below.
    state.nav.rawPixels = pixels;
    state.nav.rawPixelW = width;
    state.nav.rawPixelH = height;
    state.nav.mapMeta = { resolution, origin: [origin_x, origin_y], originYaw: origin_yaw, width, height };
    state.nav.mapImage = null; // MAPU binary path is now the sole source of truth

    // Draw immediately via WebGL if ready — don't wait for ImageBitmap
    if (state.nav.webgl.ready) {
        renderCostmapWebGL(pixels, width, height);
        drawNavMap();
    }

    // Grayscale RGBA for ImageBitmap fallback (used when WebGL not available)
    const rgba = new Uint8ClampedArray(width * height * 4);
    for (let i = 0; i < pixels.length; i++) {
        rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = pixels[i];
        rgba[i * 4 + 3] = 255;
    }

    createImageBitmap(new ImageData(rgba, width, height)).then(bitmap => {
        if (state.nav._prevBitmap) state.nav._prevBitmap.close();
        state.nav.mapBitmap = bitmap;
        state.nav._prevBitmap = bitmap;
        drawNavMap();
        updateNavHint();
        console.log(`[nav] Map (binary) loaded: ${width}×${height}px, res=${resolution}m, yaw=${origin_yaw.toFixed(3)}rad`);
    }).catch(e => console.error('[nav] createImageBitmap failed:', e));
}

// =================================================================
// Foxglove Bridge Handlers
// =================================================================

/**
 * Process a decoded LaserScan message from the Foxglove bridge.
 * Updates lidar state and dispatches to the worker — same downstream path
 * as the LIDR binary frame handler, so the rest of the UI is unchanged.
 */
function handleFoxgloveScan(msg) {
    const pts = foxgloveScanToXY(msg);
    state.latestData.lidarPoints = pts;
    state.latestData.lidarFrame = 'laser_link';  // x fwd, y NEGATED (see foxgloveScanToXY)
    state.needsLidarUpdate = true;

    // Obstacle proximity rumble disabled
    // if (pts.length >= 2) {
    // const OBSTACLE_THRESHOLD = 0.35;
    // let minDist = Infinity;
    // for (let i = 0; i < pts.length; i += 2) {
    // const d = Math.sqrt(pts[i] * pts[i] + pts[i + 1] * pts[i + 1]);
    // if (d < minDist) minDist = d;
    // }
    // const now = Date.now();
    // if (minDist < OBSTACLE_THRESHOLD && now - state.lastObstacleRumble > 1000) {
    // state.lastObstacleRumble = now;
    // const intensity = Math.max(0.2, 1 - (minDist / OBSTACLE_THRESHOLD));
    // rumble(intensity * 0.7, intensity * 0.4, 200);
    // }
    // }

    if (state.lidarWorker) {
        // pts is a freshly allocated Float32Array (byteOffset=0), safe to transfer
        const copy = pts.buffer.slice(0);
        state.lidarWorker.postMessage({ type: 'draw', buffer: copy }, [copy]);
    }
}

/**
 * Process a decoded OccupancyGrid message from the Foxglove bridge.
 * Replaces the MAPU binary push path — identical downstream rendering.
 */
function handleFoxgloveMap(msg) {
    // Suppress the first frame — SLAM Toolbox's initial publish has an unsettled
    // origin that snaps to the corrected value on the second frame (~500 ms later).
    state.nav._mapUpdateCount = (state.nav._mapUpdateCount || 0) + 1;
    if (state.nav._mapUpdateCount < 2) return;

    const { pixels, width, height, resolution, origin_x, origin_y, origin_yaw }
        = foxgloveGridToPixels(msg);

    state.nav.rawPixels = pixels;
    state.nav.rawPixelW = width;
    state.nav.rawPixelH = height;
    state.nav.mapMeta = { resolution, origin: [origin_x, origin_y], originYaw: origin_yaw, width, height };
    state.nav.mapImage = null;

    if (state.nav.webgl.ready) {
        renderCostmapWebGL(pixels, width, height);
        drawNavMap();
    }

    const rgba = new Uint8ClampedArray(width * height * 4);
    for (let i = 0; i < pixels.length; i++) {
        rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = pixels[i];
        rgba[i * 4 + 3] = 255;
    }
    createImageBitmap(new ImageData(rgba, width, height)).then(bitmap => {
        if (state.nav._prevBitmap) state.nav._prevBitmap.close();
        state.nav.mapBitmap = bitmap;
        state.nav._prevBitmap = bitmap;
        drawNavMap();
        updateNavHint();
        console.log(`[foxglove] Map: ${width}×${height}px, res=${resolution}m, yaw=${origin_yaw.toFixed(3)}rad`);
    }).catch(e => console.error('[foxglove] createImageBitmap failed:', e));
}

// ── CDR decoder ──────────────────────────────────────────────────────────────
// foxglove_bridge 3.x (Foxglove SDK) always sends ROS2 native CDR serialisation.
// CDR stream: 4-byte encapsulation header [0x00, 0x01, 0x00, 0x00] (LE), then payload.
// All alignment is relative to the start of the CDR stream (including the header bytes).

class CDRReader {
    constructor(buf, streamStart) {
        this.view = new DataView(buf);
        // ROS2/FastDDS aligns from CDR DATA start (after the 4-byte encapsulation header),
        // not from the CDR stream start. Using streamStart+4 as the alignment base ensures
        // float64 fields (e.g. Pose origin) get correct 8-byte padding.
        this.base = streamStart + 4;
        this.offset = streamStart + 4; // skip CDR encapsulation header
        this.le = true;
    }
    _align(n) {
        const rem = (this.offset - this.base) % n;
        if (rem) this.offset += n - rem;
    }
    readInt8() { return this.view.getInt8(this.offset++); }
    readInt32() { this._align(4); const v = this.view.getInt32 (this.offset, this.le); this.offset += 4; return v; }
    readUint32() { this._align(4); const v = this.view.getUint32(this.offset, this.le); this.offset += 4; return v; }
    readFloat32(){ this._align(4); const v = this.view.getFloat32(this.offset, this.le); this.offset += 4; return v; }
    readFloat64(){ this._align(8); const v = this.view.getFloat64(this.offset, this.le); this.offset += 8; return v; }
    readString() {
        const len = this.readUint32();
        const s = new TextDecoder().decode(new Uint8Array(this.view.buffer, this.offset, len > 0 ? len - 1 : 0));
        this.offset += len;
        return s;
    }
    readFloat32Array(n) {
        this._align(4);
        const arr = new Float32Array(n);
        for (let i = 0; i < n; i++) { arr[i] = this.view.getFloat32(this.offset, this.le); this.offset += 4; }
        return arr;
    }
    readInt8Array(n) {
        const arr = new Int8Array(n);
        for (let i = 0; i < n; i++) arr[i] = this.view.getInt8(this.offset++);
        return arr;
    }
}

function parseLaserScanCDR(buf, payloadOffset) {
    const r = new CDRReader(buf, payloadOffset);
    const sec = r.readInt32(), nanosec = r.readUint32(), frame_id = r.readString();
    const angle_min = r.readFloat32(), angle_max = r.readFloat32();
    const angle_increment = r.readFloat32(), time_increment = r.readFloat32();
    const scan_time = r.readFloat32(), range_min = r.readFloat32(), range_max = r.readFloat32();
    const ranges = r.readFloat32Array(r.readUint32());
    const intensities = r.readFloat32Array(r.readUint32());
    return { header: { stamp: { sec, nanosec }, frame_id },
             angle_min, angle_max, angle_increment, time_increment,
             scan_time, range_min, range_max,
             ranges, intensities };
}

function parseOccupancyGridCDR(buf, payloadOffset) {
    const r = new CDRReader(buf, payloadOffset);
    const sec = r.readInt32(), nanosec = r.readUint32(), frame_id = r.readString();
    dlog(`[cdr] after header: frame_id="${frame_id}" offset=${r.offset} (CDR pos ${r.offset-r.base})`);
    const lt_sec = r.readInt32(), lt_nanosec = r.readUint32();
    const resolution = r.readFloat32(), width = r.readUint32(), height = r.readUint32();
    dlog(`[cdr] after meta: ${width}×${height} res=${resolution} offset=${r.offset} (CDR pos ${r.offset-r.base})`);
    const px = r.readFloat64(), py = r.readFloat64(), pz = r.readFloat64();
    const qx = r.readFloat64(), qy = r.readFloat64(), qz = r.readFloat64(), qw = r.readFloat64();
    dlog(`[cdr] after origin: origin=(${px.toFixed(2)},${py.toFixed(2)}) offset=${r.offset} (CDR pos ${r.offset-r.base})`);
    const dataCount = r.readUint32();
    dlog(`[cdr] dataCount=${dataCount} expected=${width*height} offset=${r.offset} bufLen=${buf.byteLength} remaining=${buf.byteLength-r.offset}`);
    const data = r.readInt8Array(dataCount);
    return { header: { stamp: { sec, nanosec }, frame_id },
             info: { map_load_time: { sec: lt_sec, nanosec: lt_nanosec },
                     resolution, width, height,
                     origin: { position: { x: px, y: py, z: pz },
                               orientation: { x: qx, y: qy, z: qz, w: qw } } },
             data };
}

// Dedicated bounded XYZ display topic, published in base_footprint.
function parseSurroundingsCDR(buf, payloadOffset, colored = false) {
    const r = new CDRReader(buf, payloadOffset);
    const sec = r.readInt32(), nanosec = r.readUint32();
    const frame = r.readString();
    const height = r.readUint32(), width = r.readUint32();
    const fields = [];
    const fieldCount = r.readUint32();
    if (fieldCount > 32) throw new Error('Too many cloud fields');
    for (let i = 0; i < fieldCount; i++) {
        fields.push({name: r.readString(), offset: r.readUint32(), type: r.readInt8(), count: r.readUint32()});
    }
    const bigEndian = r.readInt8() !== 0;
    const step = r.readUint32(), rowStep = r.readUint32(), size = r.readUint32();
    if (frame !== (colored ? 'odom' : 'base_footprint') || height !== 1 || width > (colored ? 12000 : 26000) || step !== (colored ? 16 : 12) ||
        (colored && !fields.some(f => f.name === 'rgb' && f.offset === 12 && f.type === 6 && f.count === 1)) ||
        rowStep !== width * step || size !== rowStep || r.offset + size > buf.byteLength ||
        !['x', 'y', 'z'].every((name, i) => fields.some(f => f.name === name && f.offset === i * 4 && f.type === 7 && f.count === 1))) {
        throw new Error('Unsupported surroundings cloud layout/frame');
    }
    const xyz = new Float32Array(width * 3);
    const colors = colored ? new Float32Array(width * 3) : null;
    for (let i = 0; i < width; i++) {
        for (let j = 0; j < 3; j++) xyz[i*3+j] = r.view.getFloat32(r.offset + i*step+j*4, !bigEndian);
        if (colored) {
            const rgb = r.view.getUint32(r.offset+i*step+12, !bigEndian);
            colors[i*3] = ((rgb >> 16)&255)/255; colors[i*3+1] = ((rgb >> 8)&255)/255; colors[i*3+2] = (rgb&255)/255;
        }
    }
    if (colored) xyz.colors = colors;
    xyz.stamp = sec + nanosec * 1e-9;
    return xyz;
}

function parseSurroundingsPoseCDR(buf, offset) {
    const r = new CDRReader(buf, offset);
    const sec = r.readInt32(), ns = r.readUint32(), frame = r.readString();
    const x = r.readFloat64(), y = r.readFloat64(); r.readFloat64();
    const qx = r.readFloat64(), qy = r.readFloat64(), qz = r.readFloat64(), qw = r.readFloat64();
    if (frame !== 'odom') throw new Error('Expected odom surroundings pose');
    return { stamp: sec + ns * 1e-9, x, y, yaw: Math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)) };
}

/**
 * Parse a Foxglove binary MessageData frame (opcode 0x01) and dispatch.
 * Frame: [1B opcode][4B subId uint32 LE][8B timestamp uint64 LE][CDR payload]
 * foxglove_bridge 3.x always uses CDR serialisation regardless of subscription encoding.
 */
function handleFoxgloveBinaryFrame(buf) {
    const view = new DataView(buf);
    if (view.getUint8(0) !== 0x01) return; // only MessageData frames
    const subId = view.getUint32(1, true);
    const topic = state.foxglove.channelMap[subId];
    if (!topic) return;
    const payloadOffset = 13; // CDR stream starts at byte 13
    try {
        if (topic === '/scan') handleFoxgloveScan(parseLaserScanCDR(buf, payloadOffset));
        else if (topic === '/surroundings/pose') {
            const pose = parseSurroundingsPoseCDR(buf, payloadOffset);
            pose.receivedAt = performance.now();
            state.latestData.surroundingsPoses = [...(state.latestData.surroundingsPoses || []), pose].slice(-20);
        }
        else if (topic === '/surroundings/points') {
            state.latestData.surroundingsCloud = parseSurroundingsCDR(buf, payloadOffset);
            state.latestData.surroundingsCloudAt = performance.now();
        }
        else if (topic === '/surroundings/oak/points') {
            state.latestData.oakCloud = parseSurroundingsCDR(buf, payloadOffset, true);
            state.latestData.oakCloudAt = performance.now();
        }
        else if (topic === '/surroundings/oak/pose') {
            state.latestData.oakPose = parseSurroundingsPoseCDR(buf, payloadOffset);
            state.latestData.oakPose.receivedAt = performance.now();
        }
        else if (topic === '/map') handleFoxgloveMap(parseOccupancyGridCDR(buf, payloadOffset));
    } catch (e) {
        console.error('[foxglove] CDR parse error for', topic, ':', e);
    }
}

/**
 * Handle Foxglove text-frame control messages (serverInfo, advertise, unadvertise).
 * On advertise, subscribe to /map and /scan with JSON encoding.
 */
function handleFoxgloveTextMessage(obj) {
    if (obj.op !== 'advertise') return;

    const fg = state.foxglove;
    const TOPICS = ['/map', '/scan', '/surroundings/points', '/surroundings/pose', '/surroundings/oak/points', '/surroundings/oak/pose'];

    const subs = [];
    for (const ch of obj.channels) {
        if (!TOPICS.includes(ch.topic)) continue;
        fg.topicToChannelId[ch.topic] = ch.id;
        if (ch.topic.startsWith('/surroundings/')) continue; // Surroundings subscribes only while visible
        if (fg.topicToSubId[ch.topic] !== undefined) continue; // already subscribed

        const subId = fg.subIdCounter++;
        fg.channelMap[subId] = ch.topic;
        fg.topicToSubId[ch.topic] = subId;
        fg.topicToChannelId[ch.topic] = ch.id;
        subs.push({ id: subId, channelId: ch.id }); // bridge 3.x always sends CDR; encoding field is ignored
    }

    if (subs.length > 0 && fg.ws && fg.ws.readyState === WebSocket.OPEN) {
        fg.ws.send(JSON.stringify({ op: 'subscribe', subscriptions: subs }));
        console.log('[foxglove] Subscribed:', subs.map(s => fg.channelMap[s.id]));
    }
}

// =================================================================
// Data Handling
// =================================================================
function handleMessage(data) {
    if (data.type === "reality_landmarks") {
        window.dispatchEvent(new CustomEvent('x3-reality-landmarks', { detail: data }));
        return;
    }
    if (data.type === "movement_state") {
        state.motorsEnabled = data.enabled;
        updateMotorToggleButton();
        if (data.success === false) {
            window.alert(data.message);
        }
        return;
    }

    if (data.type === "hello") {
        if (typeof data.motors_enabled === 'boolean') {
            state.motorsEnabled = data.motors_enabled;
            updateMotorToggleButton();
        }
        // Older servers don't send tilt_available; keep the 3D controls for them.
        document.body.classList.toggle('no-tilt', data.tilt_available === false);
        const mode = data.mode; // "sim" | "ros2" | "direct"
        const label = elements.modeBadgeLabel;
        const badge = elements.modeBadge;
        const gazeboBtn = elements.launchGazeboBtn;
        if (!badge || !label) return;

        state.serverMode = mode;

        // WebRTC color camera: if the server released the Astra to mediamtx, show
        // the low-latency <video> feed instead of the base64 canvas.
        // cameraLifecycleTick() starts it, and stops it while the feed is off screen.
        state.webrtcCamStarted = !!data.webrtc_camera;
        state.webrtcCamConfig = data.webrtc_camera
            ? (typeof data.webrtc_camera === 'object' ? data.webrtc_camera : {}) : null;
        state.webrtcCamFailures = 0;
        state.webrtcCamRetryAt = 0;
        cameraLifecycleTick();

        // Request map list when connected in a nav-capable mode
        if (mode === 'ros2' || mode === 'sim') {
            sendMessage({ type: 'get_maps' });
        }

        const styles = {
            sim: { text: 'SIM', bg: 'var(--warn-dim)', color: 'var(--warn-bright)', border: 'var(--warn)' },
            ros2: { text: 'ROS2', bg: 'var(--accent-bg)', color: 'var(--text-secondary)', border: 'var(--accent)' },
            direct: { text: 'DIRECT', bg: 'var(--ok-bg)', color: 'var(--ok-bright)', border: 'var(--ok)' },
        };
        const s = styles[mode] || styles.direct;
        label.textContent = s.text;
        label.style.background = s.bg;
        label.style.color = s.color;
        label.style.border = `1px solid ${s.border}`;
        badge.style.display = 'flex';

        if (gazeboBtn) {
            gazeboBtn.style.display = mode === 'sim' ? 'inline-block' : 'none';
        }

        if (data.active_velocity_model && elements.velocityModelSelect) {
            elements.velocityModelSelect.value = data.active_velocity_model;
        }
        return;
    }

    if (data.type === "shutdown_result") {
        const btn = document.getElementById('shutdown-btn');
        if (!data.success && btn) { btn.disabled = false; btn.textContent = '⏻ Shut down'; }
        alert(data.msg);
        return;
    }
    if (data.type === "launch_gazebo_result") {
        const btn = elements.launchGazeboBtn;
        if (data.success) {
            if (btn) { btn.textContent = 'Launching…'; btn.disabled = true; }
            setTimeout(() => {
                if (btn) { btn.textContent = 'Gazebo'; btn.disabled = false; }
            }, 15000);
        } else {
            alert(`Gazebo: ${data.msg}`);
        }
        return;
    }

    if (data.type === "nav2_launch_result") {
        if (!data.success) {
            alert(`Nav2: ${data.msg}`);
            // Restore button on failure
            if (elements.launchNav2Btn) {
                elements.launchNav2Btn.textContent = 'Launch Nav2';
                elements.launchNav2Btn.disabled = false;
            }
        }
        return;
    }

    if (data.type === "auto_pose_result") {
        if (elements.autoPoseBtn) elements.autoPoseBtn.disabled = false;
        if (elements.navHint) elements.navHint.textContent = data.success
            ? `Auto pose: ${data.message}`
            : `Auto pose failed: ${data.message}`;
        return;
    }

    if (data.type === "save_map_result") {
        const { slamStatusText } = elements;
        if (data.success) {
            if (slamStatusText) slamStatusText.textContent = `Map "${data.name}" saved `;
        } else {
            if (slamStatusText) slamStatusText.textContent = `Save failed: ${data.message}`;
            console.warn(`[slam] Save map failed: ${data.message}`);
        }
        return;
    }

    if (data.type === "save_3d_map_result") {
        const { slamStatusText } = elements;
        if (slamStatusText) {
            slamStatusText.textContent = data.success
                ? `3D map: ${data.message}`
                : `3D save failed: ${data.message}`;
        }
        if (!data.success) console.warn(`[slam3d] Save failed: ${data.message}`);
        return;
    }

    if (data.type === "octomap_list") {
        const el = elements.saved3dMaps;
        if (el) {
            el.textContent = (data.maps && data.maps.length)
                ? 'Saved 3D:' + data.maps
                    .map(m => `${m.name} (${m.size_kb} kB)`).join(',')
                : 'No 3D maps saved yet';
        }
        return;
    }

    if (data.type === "map_list") {
        const sel = elements.mapSelect;
        if (sel && data.maps) {
            sel.innerHTML = '<option value="">-- select map --</option>';
            data.maps.forEach(name => {
                const opt = document.createElement('option');
                opt.value = name;
                opt.textContent = name;
                sel.appendChild(opt);
            });
        }
        return;
    }

    if (data.type === "slam_started") {
        const { slamStatusText } = elements;
        if (slamStatusText && data.msg) slamStatusText.textContent = data.msg;
        return;
    }

    if (data.type === "nav_goal_refused") {
        window.alert(data.reason);
        return;
    }

    if (data.type === "frontier_explore_result") {
        const { frontierStatusText } = elements;
        if (frontierStatusText) {
            frontierStatusText.textContent = data.msg || '';
            frontierStatusText.style.color = data.success ? 'var(--text-secondary)' : 'var(--bad-bright)';
        }
        return;
    }

    if (data.type === "patrol_result") {
        const { patrolStatusText } = elements;
        if (patrolStatusText) {
            patrolStatusText.textContent = data.msg || '';
            patrolStatusText.style.color = data.success ? 'var(--text-secondary)' : 'var(--bad-bright)';
        }
        return;
    }

    if (data.type === "map_data") {
        if (data.error) {
            console.warn(`[nav] Map load error: ${data.error}`);
            return;
        }
        // Capture meta in closure so this image always draws with its own metadata.
        const captureMeta = data.meta;
        const img = new Image();
        const src = 'data:image/png;base64,' + data.png_b64;
        // Track the latest pending src; discard any earlier frame that arrives late.
        state.nav._pendingImgSrc = src;
        img.onload = () => {
            if (img.src !== state.nav._pendingImgSrc) return; // stale load — discard
            state.nav.mapMeta = captureMeta;
            state.nav.mapImage = img;
            drawNavMap();
            updateNavHint();
            console.log(`[nav] Map loaded: ${captureMeta.width}×${captureMeta.height}px,` +
                `res=${captureMeta.resolution}m, origin=${captureMeta.origin}`);
        };
        img.src = src;
        return;
    }

    if (data.type === "readout") {
        // Fast lane (20 Hz). Merge in the most-recent slow-lane fields (active_model_name,
        // nav_phase) so updateUI — which reads them off `data` — keeps working between the
        // 2 Hz "readout_slow" messages.
        Object.assign(data, state.latestData.slowFields);
        state.latestData.readout = data;
        state.latestData.readoutAt = performance.now();
        state.needsUIUpdate = true;
        state.latestData.robotPose = data.robot_pose;
        if ('robot_pose_map' in data) state.latestData.robotPoseMap = data.robot_pose_map;
        state.latestData.targetPose = data.target_pose;
        state.latestData.trajectory = data.trajectory; // 3D Trajectory

        if (data.detections !== undefined) {
            state.latestData.detections = data.detections;
            state.latestData.detectionsFrame = data.detections_frame || null;
            state.latestData.detectionEnabled = !!data.detection_enabled;
        }

        if (data.velocity_estimates !== undefined) {
            state.latestData.velocityEstimates = data.velocity_estimates;
        }
        if (data.oak_detections !== undefined) {
            state.latestData.oakDetections = data.oak_detections;
            state.latestData.oakDetectionsAt = performance.now();
        }
        if (data.foot_diagnostic !== undefined) {
            state.latestData.footDiagnostic = data.foot_diagnostic;
            state.latestData.footDiagnosticAt = performance.now();
        }
        if (data.lidar_persons !== undefined) {
            state.latestData.lidarPersons = data.lidar_persons;
            state.latestData.lidarPersonStats = data.lidar_person_stats;
            state.latestData.lidarPersonsAt = performance.now();
        }
        if (data.c3_tracks !== undefined) {
            state.latestData.c3Tracks = data.c3_tracks;
            state.latestData.c3Stats = data.c3_stats;
            state.latestData.c3TracksAt = performance.now();
        }

        if (data.battery) state.latestData.battery = data.battery;

        // Sync flags
        state.detectionEnabled = data.detection_enabled;
        state.isAutoDriving = data.is_auto_driving;
        if (typeof data.motors_enabled === 'boolean' && state.motorsEnabled !== data.motors_enabled) {
            state.motorsEnabled = data.motors_enabled;
            updateMotorToggleButton();
        }
        if (data.is_demo_mode !== undefined) {
            state.isDemoMode = data.is_demo_mode;
            updateDemoBannerFromReadout(data);
        }
        state.latestData.autoDriveStart = data.auto_drive_start;
        state.latestData.power = data.power; // Power stats from INA219

        state.needs3DUpdate = true;

        // Telemetry Logging (Throttled ~1Hz at 20fps)
        state.logThrottle++;
        if (DEBUG && state.logThrottle % 20 === 0) {
            const rp = data.robot_pose;
            const tp = data.target_pose;
            const thetaDeg = (rp.theta * 180 / Math.PI).toFixed(1);

            console.groupCollapsed(` State: ${data.nav_phase || 'IDLE'}`);
            console.log(`Pose: X=${rp.x.toFixed(1)}, Y=${rp.y.toFixed(1)}, θ=${thetaDeg}°`);
            if (tp && tp.x !== null) {
                console.log(`Target: X=${tp.x.toFixed(1)}, Y=${tp.y.toFixed(1)}, Dist=${tp.distance_cm.toFixed(0)}cm`);
            } else {
                console.log(`Target: None`);
            }
            console.log(`Motors: L=${data.left_power.toFixed(2)}, R=${data.right_power.toFixed(2)}`);
            console.log(` Power: ${data.power ? data.power.voltage.toFixed(2) + 'V' : '--'}`);
            console.log(`Motors: L=${data.left_power.toFixed(2)}, R=${data.right_power.toFixed(2)}`);
            console.groupEnd();
        }

        // Piped Server Logging
        if (data.latest_log && data.latest_log.time > (state.lastLogTime || 0)) {
            console.log(`%c SERVER: ${data.latest_log.msg}`, "color: #4ade80; font-weight: bold;");

            // Auto-reset Golden Set button if complete
            if (data.latest_log.msg.includes("Golden collection COMPLETE") || data.latest_log.msg.includes("STOPPED")) {
                if (elements.goldenSetBtn) {
                    elements.goldenSetBtn.textContent = 'Golden Set: Start';
                    window.goldenSetActive = false;
                }
            }

            state.lastLogTime = data.latest_log.time;
        }

    } else if (data.type === "readout_slow") {
        // Low-rate lane (~2 Hz): nav / SLAM / frontier / model / fps / test status.
        // Persist the fields updateUI reads off the fast readout object so they survive
        // between slow messages (the fast handler replaces state.latestData.readout each frame).
        state.latestData.slowFields = {
            active_model_name: data.active_model_name,
            nav_phase: data.nav_phase,
            servo_stats: data.servo_stats,
        };
        state.latestData.navPhase = data.nav_phase;

        if (data.fps_camera !== undefined) state.latestData.fps.cam = data.fps_camera;
        if (data.stream_profile !== undefined && elements.hqStreamToggle) {
            state.streamProfile = data.stream_profile;
            elements.hqStreamToggle.classList.toggle('active', data.stream_profile === 'high');
        }
        if (data.fps_detection !== undefined) state.latestData.fps.yolo = data.fps_detection;
        if (data.fps_oak_depth !== undefined) state.latestData.fps.oak = data.fps_oak_depth;

        if (data.p2p_test_running !== undefined) {
            state.p2pTestRunning = data.p2p_test_running;
            updateP2pButtonUI();
        }

        if (data.ab_test_running !== undefined) {
            const wasRunning = state.abTestRunning;
            state.abTestRunning = data.ab_test_running;
            state.abTestMode = data.ab_test_mode || null;
            if (wasRunning !== state.abTestRunning) {
                updateAbTestButtonsUI();
            }
        }

        if (data.nav) updateNavStatus(data.nav);
        if (data.slam_active !== undefined) updateSlamStatus(data.slam_active);
        if ('nav_health' in data) updateNavHealth(data.nav_health, !!data.slam_active, data.nav_phase);
        if (data.frontier) updateFrontierStatus(data.frontier);
        if (data.patrol) updatePatrolStatus(data.patrol);

        state.needsUIUpdate = true; // refresh nav-metrics / fps text

    } else if (data.type === "capture_response") {
        const category = data.category || "saved";
        const dist = data.distance_cm ? `(${Math.round(data.distance_cm)}cm)` : "";
        if (elements.captureCount) elements.captureCount.textContent = `${data.count} total • ${category}${dist}`;

    } else if (data.type === "model_changed") {
        const modelSelect = document.getElementById('model-select');
        const label = modelSelect ? modelSelect.options[modelSelect.selectedIndex].text : data.model;
        if (data.success) {
            console.log(`%c Model loaded: ${label}`, "color: #4ade80; font-weight: bold;");
        } else {
            const reason = data.error || 'Unknown error';
            console.warn(` Model FAILED to load: ${label}\n Reason: ${reason}\n Path tried: ${data.path}`);
        }
        // Flash the dropdown border green/red so there's a visible cue
        if (modelSelect) {
            modelSelect.style.transition = 'border-color 0.3s';
            modelSelect.style.borderColor = data.success ? 'var(--ok-bright)' : 'var(--bad-bright)';
            setTimeout(() => { modelSelect.style.borderColor = ''; }, 2000);
        }
        // Sync the class-filter button to whatever the server now has active
        if (data.success && data.all_classes !== undefined) {
            const btn = document.getElementById('class-filter-toggle');
            if (btn) updateClassFilterBtn(btn, data.all_classes);
        }

    } else if (data.type === "velocity_model_changed") {
        if (data.success) {
            console.log(`%c Velocity Model loaded: ${data.model}`, "color: #a855f7; font-weight: bold;");
        } else {
            console.warn(` Velocity Model FAILED to load: ${data.model}\n Reason: ${data.error}`);
        }
        if (elements.velocityModelSelect) {
            elements.velocityModelSelect.style.transition = 'border-color 0.3s';
            elements.velocityModelSelect.style.borderColor = data.success ? 'var(--accent)' : 'var(--bad-bright)';
            setTimeout(() => { elements.velocityModelSelect.style.borderColor = ''; }, 2000);
        }

    } else if (data.type === "p2p_test_status") {
        // "localizing" counts as running: the button cancels it.
        state.p2pTestRunning = (data.status === "running" || data.status === "localizing");
        updateP2pButtonUI();
        setTestStatusText('P2P', data);

    } else if (data.type === "velocity_estimation_status") {
        state.velocityEstimationEnabled = data.enabled;
        updateModeDisplay(data.enabled);
        updateAbTestButtonsUI();

    } else if (data.type === "ab_test_status") {
        state.abTestRunning = (data.status === "running" || data.status === "localizing");
        state.abTestMode = data.mode || null;
        updateAbTestButtonsUI();
        setTestStatusText('A/B', data);

    } else if (data.type === "demo_model_changed") {
        updateDemoBannerFromEvent(data);

    } else if (data.type === "sweep_config") {
        state.sweepMode = data.mode || 'step';
        state.sweepSpeed = Math.round(data.speed_deg_s ?? 40);
        state.sweepSmearDeg = data.smear_deg ?? 0;
        state.sweepSmearCm3m = data.smear_cm_at_3m ?? 0;
        state.sweepSettledBypass = !!data.settled_bypass;
        state.sweepNote = data.note || null;
        if (elements.sweepSpeedSlider) {
            if (data.speed_min != null) elements.sweepSpeedSlider.min = data.speed_min;
            if (data.speed_max != null) elements.sweepSpeedSlider.max = data.speed_max;
        }
        updateSweepConfigUI();
        console.log(`[3D sweep] mode=${state.sweepMode} speed=${state.sweepSpeed} deg/s`);

    } else if (data.type === "3d_scan_status") {
        state.scan3dEnabled = data.enabled;
        if (typeof updateScan3dUI === 'function') updateScan3dUI();

    } else if (data.type === "demo_status") {
        console.log(`[DEMO] ${data.msg}`);


    } else if (data.type === "classes_updated") {
        // Server confirmed the class filter changed
        const btn = document.getElementById('class-filter-toggle');
        if (btn) updateClassFilterBtn(btn, data.all_classes);
        console.log(`%c Class filter: ${data.all_classes ? 'All COCO classes' : 'Cans only'}`, 'color: #60a5fa;');

    } else if (data.type === "labels_updated") {
        const btn = document.getElementById('label-toggle');
        if (btn) updateLabelToggleBtn(btn, data.show_labels);
        console.log(`%c Labels: ${data.show_labels ? 'ON' : 'OFF'}`, 'color: #60a5fa;');

    } else if (data.type === "download_images_response") {
        handleDownloadResponse(data);

    } else if (data.type === "blur_dataset_response") {
        handleBlurResponse(data);
    }
}

// ── VL53L5CX 8x8 ToF array ────────────────────────────────────────────────
// Same colour ramp as src/tools/viewers/tof_viewer.py on purpose: near = warm, far = cool,
// and monotonic in luminance so a screenshot still reads correctly in grey.
const TOF_STOPS = [[255,236,179],[252,176,64],[233,105,44],[186,53,90],
                   [104,52,139],[38,54,120],[14,26,48]];
// Per-panel state: suffix '' is the upper sensor (original element ids),
// '-lower' the lower one.
const tofPanels = {};

function tofColour(mm, maxMm) {
    const t = Math.max(0, Math.min(1, mm / (maxMm || 2500)));
    const x = t * (TOF_STOPS.length - 1);
    const i = Math.min(TOF_STOPS.length - 2, Math.floor(x));
    const f = x - i, a = TOF_STOPS[i], b = TOF_STOPS[i + 1];
    return `rgb(${Math.round(a[0]+(b[0]-a[0])*f)},${Math.round(a[1]+(b[1]-a[1])*f)},${Math.round(a[2]+(b[2]-a[2])*f)})`;
}

function updateTofPanel(tof, suffix) {
    const grid = document.getElementById('tof-grid' + suffix);
    if (!grid) return;
    const stats = document.getElementById('tof-stats' + suffix);
    const p = tofPanels[suffix] || (tofPanels[suffix] = { cells: null, seq: -1, stale: null });
    if (!tof) {
        // No frames yet (Teensy unplugged, sensor inactive, or --no-tof). Say so
        // rather than leaving a dead grid that looks like a stalled feed.
        if (stats && stats.textContent === '--') stats.textContent = 'not present';
        return;
    }
    const n = tof.n || 8;
    if (!p.cells || p.cells.length !== n * n) {
        grid.innerHTML = '';
        grid.style.gridTemplateColumns = `repeat(${n}, 1fr)`;
        p.cells = [];
        for (let i = 0; i < n * n; i++) {
            const d = document.createElement('div');
            d.className = 'tof-cell';
            grid.appendChild(d);
            p.cells.push(d);
        }
    }
    // The readout lane is faster than the 15 Hz sensor, so frames repeat.
    // Skip the redundant repaint instead of thrashing 64 nodes.
    if (tof.seq === p.seq && tof.stale === p.stale) return;
    p.seq = tof.seq;
    p.stale = tof.stale;
    grid.style.opacity = tof.stale ? '0.35' : '';
    for (let i = 0; i < n * n; i++) {
        const cell = p.cells[i], ok = tof.keep[i];
        if (ok) {
            cell.className = 'tof-cell';
            cell.style.backgroundColor = tofColour(tof.dist[i], tof.max_range_mm);
            cell.textContent = tof.dist[i];
            // The cells are ~20px in the drive column, so the label is tight.
            // The tooltip carries the zone index and status for when it matters.
            cell.title = `zone ${Math.floor(i / n)},${i % n}: ${tof.dist[i]} mm (status ${tof.status[i]})`;
        } else {
            cell.className = 'tof-cell tof-bad';
            cell.style.backgroundColor = '';
            cell.textContent = '—';
            cell.title = `zone ${Math.floor(i / n)},${i % n}: rejected (status ${tof.status[i]})`;
        }
    }
    if (stats) {
        stats.textContent = tof.stale ? 'stale (no frames)'
            : tof.valid ? `${tof.valid}/${n * n} valid · ${tof.min}–${tof.max} mm`
            : `0/${n * n} valid`;
    }
    const far = document.getElementById('tof-far');
    if (far) far.textContent = `${((tof.max_range_mm || 2500) / 1000).toFixed(1)} m`;
}

function updateTof(tof) {
    updateTofPanel(tof && tof.upper, '');
    updateTofPanel(tof && tof.lower, '-lower');
}

function updateUI() {
    const data = state.latestData.readout;
    if (!data) return;

    updateTof(data.tof);

    // 1. Motor Readouts
    // In ROS2/sim mode the server sends per-wheel velocity (m/s); in direct mode it sends encoder ticks.
    const rosMode = (state.serverMode === 'ros2' || state.serverMode === 'sim');
    const fmtPos = (v) => rosMode ? (v ?? 0).toFixed(2) : (v ?? 0);
    const posLabel = rosMode ? 'm/s' : 'ticks';
    if (elements.m1Pos) elements.m1Pos.textContent = fmtPos(data.m1_pos);
    if (elements.m1PosLabel) elements.m1PosLabel.textContent = posLabel;
    if (elements.m1Power) elements.m1Power.textContent = `${Math.round((data.m1_power ?? 0) * 100)}%`;
    if (elements.m2Pos) elements.m2Pos.textContent = fmtPos(data.m2_pos);
    if (elements.m2PosLabel) elements.m2PosLabel.textContent = posLabel;
    if (elements.m2Power) elements.m2Power.textContent = `${Math.round((data.m2_power ?? 0) * 100)}%`;
    if (elements.m3Pos) elements.m3Pos.textContent = fmtPos(data.m3_pos);
    if (elements.m3PosLabel) elements.m3PosLabel.textContent = posLabel;
    if (elements.m3Power) elements.m3Power.textContent = `${Math.round((data.m3_power ?? 0) * 100)}%`;
    if (elements.m4Pos) elements.m4Pos.textContent = fmtPos(data.m4_pos);
    if (elements.m4PosLabel) elements.m4PosLabel.textContent = posLabel;
    if (elements.m4Power) elements.m4Power.textContent = `${Math.round((data.m4_power ?? 0) * 100)}%`;

    // Servo Stats
    const servoStats = data.servo_stats;
    if (servoStats) {
        if (elements.servoVoltage) elements.servoVoltage.textContent = servoStats.voltage;
        if (elements.servoState) elements.servoState.textContent = servoStats.state;
    }

    // 2. Camera image is now sent as a binary WebSocket frame (P3) — handled in onmessage

    // 2b. Depth Image
    if (data.depth_image && elements.depthFeed) {
        elements.depthFeed.src = "data:image/jpeg;base64," + data.depth_image;
        elements.depthFeed.style.display = 'block';
        if (elements.depthPlaceholder) elements.depthPlaceholder.style.display = 'none';
    }

    // 2b. OAK-D stereo frames (base64 JPEG, only sent while Stereo is toggled on)
    if (data.oak_left && elements.oakLeftFeed) {
        elements.oakLeftFeed.src = "data:image/jpeg;base64," + data.oak_left;
        elements.oakLeftFeed.style.display = 'block';
        if (elements.oakLeftPlaceholder) elements.oakLeftPlaceholder.style.display = 'none';
    }
    if (data.oak_right && elements.oakRightFeed) {
        elements.oakRightFeed.src = "data:image/jpeg;base64," + data.oak_right;
        elements.oakRightFeed.style.display = 'block';
        if (elements.oakRightPlaceholder) elements.oakRightPlaceholder.style.display = 'none';
    }

    // 2c. OAK-D IMU (6-axis BMI270)
    if (data.oak_imu && elements.oakImuAccel) {
        const a = data.oak_imu.accel, g = data.oak_imu.gyro;
        elements.oakImuAccel.textContent =
            `${a.x.toFixed(2)}, ${a.y.toFixed(2)}, ${a.z.toFixed(2)}`;
        elements.oakImuGyro.textContent =
            `${g.x.toFixed(2)}, ${g.y.toFixed(2)}, ${g.z.toFixed(2)}`;
    }

    // 2d. OAK-D on-device 3D spatial detections (base_link frame: x fwd, y left, z up)
    if (data.oak_detections !== undefined && elements.oakDetList) {
        const dets = data.oak_detections || [];
        if (elements.oakDetCount) elements.oakDetCount.textContent = `(${dets.length})`;
        if (dets.length === 0) {
            elements.oakDetList.innerHTML = '<span style="color: var(--text-secondary);">none</span>';
        } else {
            elements.oakDetList.innerHTML = dets.slice(0, 8).map(d => {
                if (!d.xyz_base_m) {
                    return `${d.label} ${(d.conf * 100).toFixed(0)}% <span style="color:#f87171;">range unknown</span>`;
                }
                const b = d.xyz_base_m;
                return `${d.label} ${(d.conf * 100).toFixed(0)}%` +
                    `<span style="color:#86efac;">` +
                    `fwd ${b.x.toFixed(2)} · left ${b.y.toFixed(2)} · up ${b.z.toFixed(2)} m</span>`;
            }).join('<br>');
        }
    }

    // 3. FPS
    if (elements.fpsDisplay) {
        elements.fpsDisplay.style.display = 'block';
        if (elements.fpsCamera) elements.fpsCamera.textContent = state.latestData.fps.cam.toFixed(1);
        if (elements.fpsCameraInline) elements.fpsCameraInline.textContent = state.latestData.fps.cam.toFixed(0);
        if (elements.fpsOak) elements.fpsOak.textContent = state.latestData.fps.oak.toFixed(1);
        if (elements.fpsRender) elements.fpsRender.textContent = state.latestData.fps.render.toFixed(1);
        // WebRTC video FPS only meaningful in --webrtc-camera mode; hide otherwise.
        if (elements.fpsVideoWrapper)
            elements.fpsVideoWrapper.style.display = state.webrtcCamStarted ? 'inline' : 'none';
        if (elements.fpsVideo) elements.fpsVideo.textContent = state.latestData.fps.video.toFixed(1);

        if (state.detectionEnabled) {
            if (elements.fpsDetectionWrapper) elements.fpsDetectionWrapper.style.display = 'inline';
            if (elements.fpsDetection) elements.fpsDetection.textContent = state.latestData.fps.yolo.toFixed(1);
            if (elements.fpsYoloInline) elements.fpsYoloInline.textContent = state.latestData.fps.yolo.toFixed(0);
        } else {
            if (elements.fpsDetectionWrapper) elements.fpsDetectionWrapper.style.display = 'none';
            if (elements.fpsYoloInline) elements.fpsYoloInline.textContent = '--';
        }
    }

    // 4. Nav Metrics Update
    if (state.detectionEnabled && data.active_model_name !== undefined) {
        if (elements.navMetricsOverlay) elements.navMetricsOverlay.style.display = 'flex';

        // Reset tracking if model changes
        if (state.trackedModelName !== data.active_model_name) {
            state.trackedModelName = data.active_model_name;
            state.movingFrameCount = 0;
            state.movingDetectionCount = 0;
        }

        // Track moving frames
        const isMoving = Math.abs(data.left_power) > 0.05 || Math.abs(data.right_power) > 0.05;
        if (isMoving) {
            state.movingFrameCount++;
            if (data.detections && data.detections.length > 0) {
                state.movingDetectionCount++;
            }
        }

        const ratio = state.movingFrameCount > 0 ? (state.movingDetectionCount / state.movingFrameCount) * 100 : 0;
        const detectingLabel = data.detections && data.detections.length > 0 ? data.detections[0].label : "--";
        const latency = data.inference_latency_ms !== undefined ? data.inference_latency_ms.toFixed(1) : "--";

        if (elements.metricModel) elements.metricModel.textContent = data.active_model_name;
        if (elements.metricLabel) elements.metricLabel.textContent = detectingLabel;
        if (elements.metricFrames) elements.metricFrames.textContent = state.movingFrameCount;
        if (elements.metricRatio) elements.metricRatio.textContent = ratio.toFixed(1) + "%";
        if (elements.metricLatency) elements.metricLatency.textContent = latency + "ms";
    } else {
        if (elements.navMetricsOverlay) elements.navMetricsOverlay.style.display = 'none';
    }

    // 5. Detections UI
    if (data.detections !== undefined) {
        updateDetectionsList(state.latestData.detections);
    }

    // 5. Buttons State
    if (state.detectionEnabled !== undefined && elements.detectionToggle) {
        elements.detectionToggle.classList.toggle('active', state.detectionEnabled);
        if (elements.detectionPanel) elements.detectionPanel.style.display = state.detectionEnabled ? 'block' : 'none';

        // Auto Drive Wrapper visibility
        if (elements.autoDriveWrapper) {
            state.detectionEnabled ? elements.autoDriveWrapper.classList.add('visible') : elements.autoDriveWrapper.classList.remove('visible');
        }
    }

    if (state.isAutoDriving !== undefined) {
        updateAutoDriveButton();
    }

    // 6. Power
    updatePowerUI();

    // 7. Velocity Estimates (EE244 Project)
    if (state.latestData.velocityEstimates !== undefined) {
        updateVelocityEstimatesList(state.latestData.velocityEstimates);
    }
}

function updateDetectionsList(detections) {
    if (!elements.detectionCount || !elements.detectionList) return;
    elements.detectionCount.textContent = detections.length;

    if (detections.length === 0) {
        elements.detectionList.innerHTML = '<div class="no-detections">No objects detected</div>';
        return;
    }

    const html = detections.map(d => {
        // server_x3 sends {label, bbox, conf}; distance_cm/confidence come from
        // older payloads. Missing fields used to throw here and abort updateUI.
        const conf = d.confidence ?? d.conf ?? 0;
        const dist = Number.isFinite(d.distance_cm)
            ? `${d.distance_cm.toFixed(0)}cm / ${(d.distance_cm / 2.54).toFixed(1)}in / ${(d.distance_cm / 30.48).toFixed(2)}ft`
            : '';
        return `
        <div class="detection-item">
            <div class="detection-item-label">
                <span class="detection-badge">${d.label}</span>
            </div>
            <div class="detection-item-stats">
                <span title="Distance">${dist}</span>
                <span title="Confidence">${(conf * 100).toFixed(0)}%</span>
                <div class="confidence-bar" title="Confidence">
                    <div class="confidence-fill" style="width: ${conf * 100}%"></div>
                </div>
            </div>
        </div>
    `;
    }).join('');

    elements.detectionList.innerHTML = html;
}

function updateVelocityEstimatesList(estimates) {
    if (!elements.velocityEstimatesContainer) return;

    if (!estimates || estimates.length === 0) {
        elements.velocityEstimatesContainer.innerHTML = '<div class="no-detections">Awaiting obstacles and velocity reports...</div>';
        return;
    }

    const html = `<div class="velocity-list">` + estimates.map(est => {
        const speed = est.speed || 0.0;
        // Map 2.0 m/s as maximum expected human speed for visualizer scaling
        const fillPct = Math.min(100, Math.max(0, (speed / 2.0) * 100)).toFixed(0);
        return `
        <div class="velocity-item">
            <div class="velocity-item-header">
                <span class="velocity-badge">Obstacle #${est.id}</span>
                <span class="velocity-speed">Speed: ${speed.toFixed(2)} m/s</span>
            </div>
            <div class="velocity-item-stats">
                <span><span>Pos X (Lateral):</span> <strong>${est.x.toFixed(2)} m</strong></span>
                <span><span>Pos Y (Vertical):</span> <strong>${est.y.toFixed(2)} m</strong></span>
                <span><span>Velocity Vx:</span> <strong>${est.vx.toFixed(2)} m/s</strong></span>
                <span><span>Velocity Vy:</span> <strong>${est.vy.toFixed(2)} m/s</strong></span>
            </div>
            <div class="velocity-bar">
                <div class="velocity-fill" style="width: ${fillPct}%"></div>
            </div>
        </div>
        `;
    }).join('') + `</div>`;

    elements.velocityEstimatesContainer.innerHTML = html;
}

function updateP2pButtonUI() {
    if (!elements.p2pTestBtn) return;
    if (state.p2pTestRunning) {
        elements.p2pTestBtn.textContent = 'Cancel P2P Test';
        elements.p2pTestBtn.style.background = 'var(--bad)'; // Red
    } else {
        elements.p2pTestBtn.textContent = 'Start P2P Test';
        elements.p2pTestBtn.style.background = 'var(--accent)'; // Blue
    }
}

function updateModeDisplay(enabled) {
    const el = elements.modeDisplay;
    if (!el) return;
    el.style.display = 'block';
    if (enabled) {
        el.textContent = 'PREDICTIVE MODE';
        el.style.color = 'var(--ok-bright)';
    } else {
        el.textContent = 'REACTIVE MODE';
        el.style.color = 'var(--bad)';
    }
}

// One line under the A/B controls: what the localize-then-drive sequence is
// doing, or why it refused to start. The full story is in the log console.
function setTestStatusText(label, data) {
    const el = elements.abTestStatusText;
    if (!el) return;
    const text = data.message ? `${label}: ${data.message}` : '';
    if (data.status === 'idle') {
        el.textContent = '';
    } else if (text) {
        el.textContent = text;
    }
    el.classList.toggle('failed', data.status === 'failed');
    el.classList.toggle('busy', data.status === 'localizing');
}

function updateAbTestButtonsUI() {
    const running = state.abTestRunning;
    const mode = state.abTestMode;

    if (elements.velEstToggleBtn) {
        elements.velEstToggleBtn.textContent = state.velocityEstimationEnabled ? 'Est: ON' : 'Est: OFF';
        elements.velEstToggleBtn.style.background = state.velocityEstimationEnabled ? 'var(--ok)' : 'var(--text-muted)';
    }
    if (elements.abDistanceSlider) {
        elements.abDistanceSlider.disabled = running;
    }
    if (elements.abRepeatCheck) {
        elements.abRepeatCheck.disabled = running;
    }
    if (elements.abReactiveBtn) {
        if (running && mode === 'reactive') {
            elements.abReactiveBtn.textContent = 'Cancel Reactive';
            elements.abReactiveBtn.style.background = 'var(--accent-strong)';
        } else {
            elements.abReactiveBtn.textContent = 'Run Reactive';
            elements.abReactiveBtn.style.background = 'var(--bg-tertiary)';
            elements.abReactiveBtn.disabled = running;
            elements.abReactiveBtn.style.opacity = (running && mode !== 'reactive') ? '0.45' : '1';
        }
    }
    if (elements.abPredictiveBtn) {
        if (running && mode === 'predictive') {
            elements.abPredictiveBtn.textContent = 'Cancel Predictive';
            elements.abPredictiveBtn.style.background = 'var(--accent-strong)';
            elements.abPredictiveBtn.style.color = 'var(--text-on-accent)';
        } else {
            elements.abPredictiveBtn.textContent = 'Run Predictive';
            elements.abPredictiveBtn.style.background = 'var(--accent)';
            elements.abPredictiveBtn.style.color = 'var(--text-on-accent)';
            elements.abPredictiveBtn.disabled = running;
            elements.abPredictiveBtn.style.opacity = (running && mode !== 'predictive') ? '0.45' : '1';
        }
    }
}

function updatePowerUI() {
    // The Controls panel's power tiles were removed (the header shows power);
    // only the low-battery controller rumble remains here.
    const pwr = state.latestData.power;
    if (!pwr || pwr.battery_pct > 20) return;
    const now = Date.now();
    if (now - state.lastBatteryRumble > 30000) {
        state.lastBatteryRumble = now;
        rumble(0.8, 0.5, 400);
    }
}


function updateSessionTimer() {
    if (!state.connected || !elements.statUptime) return;
    const elapsed = Math.floor((Date.now() - state.sessionStartTime) / 1000);
    const mins = Math.floor(elapsed / 60);
    const secs = elapsed % 60;
    elements.statUptime.textContent = `${mins}:${secs.toString().padStart(2, '0')}`;
}

// =================================================================
// Three.js 3D Visualization (Optimized)
// =================================================================
let scene3D, camera3D, renderer3D, controls3D;
let robotMesh, targetMarker, startMarker, trajectoryLine;
// Reusable buffers
const MAX_TRAJECTORY_POINTS = 500;
let trajectoryGeometry;

function init3DViewport() {
    const container = elements.viewportContainer;
    const canvas = elements.viewportCanvas;

    if (!container || !canvas || typeof THREE === 'undefined') {
        console.warn('Three.js not loaded or container not found');
        return;
    }

    // Scene
    scene3D = new THREE.Scene();
    scene3D.background = new THREE.Color(0x1e293b);

    // Camera
    camera3D = new THREE.PerspectiveCamera(60, container.clientWidth / container.clientHeight, 0.1, 1000);
    camera3D.position.set(0, 2, 2);
    camera3D.lookAt(0, 0, 0);

    // Renderer — wrap in try/catch: WebGL may be unavailable in some
    // environments (software renderer, remote desktop, headless browser).
    try {
        renderer3D = new THREE.WebGLRenderer({ canvas: canvas, antialias: true });
    } catch (e) {
        console.warn('WebGL context creation failed — hiding 3D viewport.', e);
        const card = document.getElementById('viewport-3d-card');
        if (card) card.style.display = 'none';
        return;
    }
    renderer3D.setSize(container.clientWidth, container.clientHeight);
    renderer3D.setPixelRatio(window.devicePixelRatio);

    // Controls
    controls3D = new THREE.OrbitControls(camera3D, renderer3D.domElement);
    controls3D.enableDamping = true;
    controls3D.dampingFactor = 0.1;
    controls3D.maxPolarAngle = Math.PI / 2.1;

    // Grid
    const gridHelper = new THREE.GridHelper(5, 50, 0x475569, 0x334155);
    scene3D.add(gridHelper);

    // Lighting
    scene3D.add(new THREE.AmbientLight(0xffffff, 0.6));
    const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
    dirLight.position.set(2, 4, 2);
    scene3D.add(dirLight);

    // Robot (Box)
    const boxGeometry = new THREE.BoxGeometry(0.25, 0.08, 0.15);
    const robotMaterial = new THREE.MeshStandardMaterial({ color: 0x06b6d4, metalness: 0.3, roughness: 0.7 });
    robotMesh = new THREE.Mesh(boxGeometry, robotMaterial);
    robotMesh.position.set(0, 0.04, 0);
    scene3D.add(robotMesh);

    // Robot Arrow
    const arrowGeom = new THREE.ConeGeometry(0.03, 0.08, 8);
    const arrowMat = new THREE.MeshStandardMaterial({ color: 0xffffff });
    const arrow = new THREE.Mesh(arrowGeom, arrowMat);
    arrow.rotation.x = -Math.PI / 2;
    arrow.position.set(0, 0.04, 0.11);
    robotMesh.add(arrow);

    // Start Marker
    const startGeom = new THREE.CylinderGeometry(0.05, 0.05, 0.01, 16);
    const startMat = new THREE.MeshStandardMaterial({ color: 0x22c55e });
    startMarker = new THREE.Mesh(startGeom, startMat);
    startMarker.position.set(0, 0.005, 0);
    scene3D.add(startMarker);

    // Target Marker
    const targetGeom = new THREE.CylinderGeometry(0.08, 0.08, 0.2, 16);
    const targetMat = new THREE.MeshStandardMaterial({ color: 0xef4444, transparent: true, opacity: 0.7 });
    targetMarker = new THREE.Mesh(targetGeom, targetMat);
    targetMarker.visible = false;
    scene3D.add(targetMarker);

    // Trajectory Line (Pre-allocated BufferGeometry)
    trajectoryGeometry = new THREE.BufferGeometry();
    const positions = new Float32Array(MAX_TRAJECTORY_POINTS * 3); // 3 vertices per point
    trajectoryGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    trajectoryGeometry.setDrawRange(0, 0);
    const trajMat = new THREE.LineBasicMaterial({ color: 0x00ff88, linewidth: 2 });
    trajectoryLine = new THREE.Line(trajectoryGeometry, trajMat);
    scene3D.add(trajectoryLine);

    // Resize Handler
    window.addEventListener('resize', () => {
        if (container && camera3D && renderer3D) {
            camera3D.aspect = container.clientWidth / container.clientHeight;
            camera3D.updateProjectionMatrix();
            renderer3D.setSize(container.clientWidth, container.clientHeight);
        }
    });

    console.log('3D Viewport initialized');
}

function update3DSceneContent() {
    const robotPose = state.latestData.robotPose;
    const targetPose = state.latestData.targetPose;
    const trajectory = state.latestData.trajectory;
    const navPhase = state.latestData.navPhase;

    if (!robotMesh) return;

    // Update Robot
    robotMesh.position.x = robotPose.x / 100;
    robotMesh.position.z = robotPose.y / 100;
    robotMesh.rotation.y = -robotPose.theta;

    // Update Target
    if (targetPose && targetPose.x !== null) {
        targetMarker.position.x = targetPose.x / 100;
        targetMarker.position.z = targetPose.y / 100;
        targetMarker.visible = true;
    } else {
        targetMarker.visible = false;
    }

    // Update Trajectory (Zero Allocations)
    if (trajectory && trajectory.length > 0 && trajectoryGeometry) {
        const positions = trajectoryGeometry.attributes.position.array;
        let count = 0;
        const max = Math.min(trajectory.length, MAX_TRAJECTORY_POINTS);

        for (let i = 0; i < max; i++) {
            positions[count * 3] = trajectory[i].x / 100; // x
            positions[count * 3 + 1] = 0.02; // y (height)
            positions[count * 3 + 2] = trajectory[i].y / 100; // z
            count++;
        }

        trajectoryGeometry.setDrawRange(0, count);
        trajectoryGeometry.attributes.position.needsUpdate = true;
    } else {
        trajectoryGeometry.setDrawRange(0, 0);
    }

    // Update Phase UI
    if (elements.navPhaseDisplay && navPhase) {
        elements.navPhaseDisplay.textContent = navPhase;
    }
}


// =================================================================
// Lidar Rendering
// =================================================================
function drawLidar(points) {
    if (!elements.lidarCtx) return;
    const canvas = elements.lidarCanvas;
    const ctx = elements.lidarCtx;
    const width = canvas.width;
    const height = canvas.height;
    const cx = width / 2;
    const cy = height / 2;
    const scale = 75; // pixels per meter

    // Clear
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, width, height);

    // Grid
    ctx.strokeStyle = '#26262a';
    ctx.lineWidth = 1;
    [1, 2].forEach(r => {
        ctx.beginPath();
        ctx.arc(cx, cy, r * scale, 0, Math.PI * 2);
        ctx.stroke();
    });

    ctx.beginPath();
    ctx.moveTo(0, cy);
    ctx.lineTo(width, cy);
    ctx.moveTo(cx, 0);
    ctx.lineTo(cx, height);
    ctx.stroke();

    // Points — flat [x0,y0,x1,y1,…] format (P4)
    ctx.fillStyle = '#22c55e';
    for (let i = 0; i < points.length; i += 2) {
        const x = cx - (points[i + 1] * scale);
        const y = cy - (points[i] * scale);
        ctx.fillRect(x - 1, y - 1, 2, 2);
    }

    // Robot Center
    ctx.fillStyle = '#ef4444';
    ctx.beginPath();
    ctx.arc(cx, cy, 4, 0, Math.PI * 2);
    ctx.fill();
}


// =================================================================
// Controls (Sliders, Buttons)
// =================================================================
function updateVisuals(value, fill, thumb) {
    // Normalize -100 to 100 -> 0% to 100%
    const pct = (parseInt(value) + 100) / 200;
    const pctString = (pct * 100) + "%";

    if (thumb) thumb.style.bottom = pctString;

    if (value >= 0) {
        fill.style.bottom = "50%";
        fill.style.height = (value / 2) + "%";
        fill.style.backgroundColor = "var(--accent-green)";
    } else {
        const absVal = Math.abs(value);
        fill.style.bottom = pctString;
        fill.style.height = (absVal / 2) + "%";
        fill.style.backgroundColor = "var(--accent-cyan)";
    }
}

function updateMotor(motor, value) {
    if (!state.connected || state.isAutoDriving) return;
    sendMessage({
        type: "set_power",
        motor: motor,
        power: value / 100.0
    });
}

function autoDriveToggle() {
    if (!state.connected) return;
    const msgType = state.isAutoDriving ? "stop_auto_drive" : "start_auto_drive";
    sendMessage({ type: msgType });
}

function updateAutoDriveButton() {
    if (state.isAutoDriving) {
        elements.autoDriveBtn.textContent = "Stop Auto-Drive";
        elements.autoDriveBtn.classList.add("btn-danger");
        elements.autoDriveBtn.classList.remove("btn-primary");
    } else {
        elements.autoDriveBtn.textContent = "Start Auto-Drive";
        elements.autoDriveBtn.classList.remove("btn-danger");
        elements.autoDriveBtn.classList.add("btn-primary");
    }
}

function motorToggle() {
    if (!state.connected) return;
    sendMessage({ type: "toggle_motors", enabled: !state.motorsEnabled });
}

function updateMotorToggleButton() {
    [elements.motorToggleBtn, elements.gamepadMotorToggleBtn].forEach((button) => {
        if (!button) return;
        if (state.motorsEnabled) {
            button.textContent = 'Disable Movement';
            button.style.color = 'var(--accent-red)';
            button.style.borderColor = 'var(--accent-red)';
        } else {
            button.textContent = 'Enable Movement';
            button.style.color = 'var(--accent-green)';
            button.style.borderColor = 'var(--accent-green)';
        }
    });
}

function demoModeToggle() {
    if (!state.connected) return;
    if (state.isDemoMode) {
        sendMessage({ type: "stop_demo" });
        state.isDemoMode = false;
        updateDemoModeButton(false);
        hideDemoBanner();
    } else {
        sendMessage({ type: "start_demo", interval: 30 });
        state.isDemoMode = true;
        updateDemoModeButton(true);
    }
}

function updateDemoModeButton(active) {
    const btn = elements.demoModeBtn;
    if (!btn) return;
    if (active) {
        btn.textContent = "Stop Demo";
        btn.style.background = "var(--accent-strong)";
        btn.style.color = "var(--text-on-status)";
        btn.style.borderColor = "var(--accent-strong)";
    } else {
        btn.textContent = "Demo Mode";
        btn.style.background = "var(--bg-tertiary)";
        btn.style.color = "var(--accent)";
        btn.style.borderColor = "var(--accent)";
    }
}

function updateDemoBannerFromEvent(data) {
    const banner = elements.demoBanner;
    if (!banner) return;
    if (data.success) {
        banner.style.display = "flex";
        if (elements.demoBannerRole) {
            elements.demoBannerRole.textContent = data.role === "teacher" ? "TEACHER" : "STUDENT (KD)";
            elements.demoBannerRole.style.color = "var(--text-on-status)";
        }
        if (elements.demoBannerModel) elements.demoBannerModel.textContent = data.display_name;
    }
}

function updateDemoBannerFromReadout(data) {
    if (data.is_demo_mode && data.demo_current_model) {
        if (elements.demoBanner) elements.demoBanner.style.display = "flex";
        updateDemoModeButton(true);
    } else if (!data.is_demo_mode) {
        hideDemoBanner();
        updateDemoModeButton(false);
    }
}

function hideDemoBanner() {
    if (elements.demoBanner) elements.demoBanner.style.display = "none";
}

// Event Listeners (Setup)
if (elements.connectBtn) elements.connectBtn.addEventListener('click', () => state.connected ? (state.ws.close()) : connect());
if (elements.launchGazeboBtn) elements.launchGazeboBtn.addEventListener('click', () => {
    if (state.ws && state.connected) state.ws.send(JSON.stringify({ type: 'launch_gazebo' }));
});
if (elements.disconnectBtn) elements.disconnectBtn.addEventListener('click', () => { if (state.ws) { state.ws.send(JSON.stringify({ type: "disconnect" })); state.ws.close(); } });

if (elements.velocityModelSelect) {
    elements.velocityModelSelect.addEventListener('change', (e) => {
        if (state.ws && state.connected) {
            sendMessage({ type: 'set_velocity_model', model: e.target.value });
        }
    });
}

if (elements.p2pTestBtn) {
    elements.p2pTestBtn.addEventListener('click', () => {
        if (state.ws && state.connected) {
            if (state.p2pTestRunning) {
                sendMessage({ type: 'cancel_p2p_test' });
            } else {
                sendMessage({ type: 'start_p2p_test' });
            }
        }
    });
}

if (elements.velEstToggleBtn) {
    elements.velEstToggleBtn.addEventListener('click', () => {
        if (state.ws && state.connected) {
            const next = !state.velocityEstimationEnabled;
            sendMessage({ type: 'set_velocity_estimation', enabled: next });
        }
    });
}

if (elements.abDistanceSlider) {
    elements.abDistanceSlider.addEventListener('input', (e) => {
        if (elements.abDistanceVal) {
            elements.abDistanceVal.textContent = parseFloat(e.target.value).toFixed(1) + 'm';
        }
    });
}

if (elements.abReactiveBtn) {
    elements.abReactiveBtn.addEventListener('click', () => {
        if (!state.ws || !state.connected) return;
        if (state.abTestRunning && state.abTestMode === 'reactive') {
            sendMessage({ type: 'cancel_ab_test' });
        } else if (!state.abTestRunning) {
            const distVal = elements.abDistanceSlider ? parseFloat(elements.abDistanceSlider.value) : 4.0;
            const repeatVal = elements.abRepeatCheck ? elements.abRepeatCheck.checked : false;
            sendMessage({ type: 'start_ab_test', mode: 'reactive', distance: distVal, repeat: repeatVal });
        }
    });
}

if (elements.abPredictiveBtn) {
    elements.abPredictiveBtn.addEventListener('click', () => {
        if (!state.ws || !state.connected) return;
        if (state.abTestRunning && state.abTestMode === 'predictive') {
            sendMessage({ type: 'cancel_ab_test' });
        } else if (!state.abTestRunning) {
            const distVal = elements.abDistanceSlider ? parseFloat(elements.abDistanceSlider.value) : 4.0;
            const repeatVal = elements.abRepeatCheck ? elements.abRepeatCheck.checked : false;
            sendMessage({ type: 'start_ab_test', mode: 'predictive', distance: distVal, repeat: repeatVal });
        }
    });
}

if (elements.leftSlider) {
    elements.leftSlider.addEventListener('input', (e) => {
        const val = e.target.value;
        elements.leftSliderValue.textContent = val;
        updateVisuals(val, elements.leftFill, elements.leftThumb);
        updateMotor('left', parseInt(val));
    });
}

if (elements.rightSlider) {
    elements.rightSlider.addEventListener('input', (e) => {
        const val = e.target.value;
        elements.rightSliderValue.textContent = val;
        updateVisuals(val, elements.rightFill, elements.rightThumb);
        updateMotor('right', parseInt(val));
    });
}

if (elements.autoDriveBtn) elements.autoDriveBtn.addEventListener('click', autoDriveToggle);
if (elements.motorToggleBtn) elements.motorToggleBtn.addEventListener('click', motorToggle);
if (elements.gamepadMotorToggleBtn) elements.gamepadMotorToggleBtn.addEventListener('click', motorToggle);
if (elements.demoModeBtn) elements.demoModeBtn.addEventListener('click', demoModeToggle);

// Shut down: confirm in a popup, then ask the server to power the Orin off.
(function setupShutdown() {
    const btn = document.getElementById('shutdown-btn');
    const dlg = document.getElementById('shutdown-dialog');
    if (!btn || !dlg) return;
    btn.addEventListener('click', () => {
        if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
            alert('Not connected to the robot.');
            return;
        }
        dlg.returnValue = '';
        dlg.showModal();
    });
    dlg.addEventListener('close', () => {
        if (dlg.returnValue !== 'confirm') return;
        btn.disabled = true;
        btn.textContent = 'Shutting down…';
        sendMessage({ type: 'shutdown_robot' });
    });
})();

if (elements.stopBtn) elements.stopBtn.addEventListener('click', () => {
    if (!state.connected) return;
    sendMessage({ type: "stop" });
    if (state.isDemoMode) {
        sendMessage({ type: "stop_demo" });
        state.isDemoMode = false;
        updateDemoModeButton(false);
        hideDemoBanner();
    }

    // Reset UI
    if (elements.leftSlider) { elements.leftSlider.value = 0; elements.leftSliderValue.textContent = "0"; updateVisuals(0, elements.leftFill, elements.leftThumb); }
    if (elements.rightSlider) { elements.rightSlider.value = 0; elements.rightSliderValue.textContent = "0"; updateVisuals(0, elements.rightFill, elements.rightThumb); }
});

// WebRTC (WHEP) color camera — connects to mediamtx's /astra stream and shows it
// in the <video> element with the jitter buffer minimized for low latency.
// Count presented WebRTC video frames via requestVideoFrameCallback (fires once
// per painted frame — accurate playback rate, no polling). Registered once.
function trackWebRTCVideoFps() {
    const v = elements.webrtcCam;
    if (!v || typeof v.requestVideoFrameCallback !== 'function' || v._fpsTracked) return;
    v._fpsTracked = true;
    const cb = () => {
        state.latestData.fps._videoFrames++;
        v.requestVideoFrameCallback(cb);
    };
    v.requestVideoFrameCallback(cb);
}

// Convert the render/video frame counters into per-second rates (1 Hz, one
// division each — negligible). Client-side only; no robot/network impact.
setInterval(() => {
    const now = performance.now();
    const f = state.latestData.fps;
    const dt = f._lastCalc ? (now - f._lastCalc) / 1000 : 1;
    if (dt > 0) {
        f.render = f._renderFrames / dt;
        f.video = f._videoFrames / dt;
    }
    f._renderFrames = 0;
    f._videoFrames = 0;
    f._lastCalc = now;
}, 1000);

// ---- Camera feed lifecycle --------------------------------------------------
// The feed is wanted while the Drive tab's camera is on screen in a visible
// browser tab. When it is not: the server is told to skip this client's JPEG
// frames, and the WebRTC session is closed so mediamtx stops the Astra encoder
// (runOnDemandCloseAfter 10 s), freeing about half a core on the robot and the
// stream's share of the WiFi link.
//
// Stall recovery follows the lessons of the August black-camera fix
// (worktree-server-perf-fixes 58d5bff): one stop/start path that nothing
// bypasses, exponential backoff, a retry cap, and no video without the
// control socket.
const CAMERA_HIDE_DELAY_MS = 5000;  // a quick tab flip doesn't tear the session down
const WEBRTC_START_GRACE_S = 12;    // the on-demand encoder can take ~10 s to publish
const WEBRTC_STALL_LIMIT_S = 6;     // seconds of zero presented frames = stalled
const WEBRTC_MAX_RETRIES = 8;

function cameraOnScreen() {
    const panel = elements.rgbPanel;
    return !document.hidden && !!(panel && panel.offsetParent);
}

function showCameraMessage(text) {
    const ph = elements.cameraPlaceholder;
    if (!ph) return;
    const label = ph.querySelector('span:last-child');
    if (label) label.textContent = text;
    ph.style.display = '';
}

function stopWebRTCCamera(reason) {
    const pc = state.webrtcCamPc;
    state.webrtcCamPc = null;   // drop the reference first so 'closed' can't re-enter
    state.webrtcCamStall = 0;
    if (!pc) return;
    try { pc.close(); } catch (_) {}
    const v = elements.webrtcCam;
    if (v) { v.srcObject = null; v.style.display = 'none'; }
    console.log(`[webrtc-cam] stopped (${reason})`);
}

function webrtcCamFailed(reason) {
    stopWebRTCCamera(reason);
    state.webrtcCamFailures = (state.webrtcCamFailures || 0) + 1;
    if (state.webrtcCamFailures >= WEBRTC_MAX_RETRIES) {
        console.warn(`[webrtc-cam] giving up after ${state.webrtcCamFailures} attempts`);
        showCameraMessage('Camera unavailable — switch tabs or reconnect to retry');
        return;
    }
    const backoffS = Math.min(30, 2 ** state.webrtcCamFailures);
    state.webrtcCamRetryAt = performance.now() + backoffS * 1000;
    showCameraMessage(`Camera lost — retrying in ${backoffS} s`);
    console.warn(`[webrtc-cam] ${reason}; retry ${state.webrtcCamFailures} in ${backoffS} s`);
}

function cameraLifecycleTick() {
    const now = performance.now();
    const onScreen = cameraOnScreen();
    if (onScreen) state.cameraHiddenSince = null;
    else if (state.cameraHiddenSince == null) state.cameraHiddenSince = now;
    const wanted = onScreen || now - state.cameraHiddenSince < CAMERA_HIDE_DELAY_MS;
    const videoPlaying = !!state.webrtcCamPc && state.latestData.fps.video > 0.5;

    // JPEG frames: only while the feed is wanted and WebRTC isn't already showing it.
    const wantJpeg = wanted && !videoPlaying;
    if (state.connected && state.cameraViewSent !== wantJpeg) {
        sendMessage({ type: 'camera_view', visible: wantJpeg });
        state.cameraViewSent = wantJpeg;
    }

    if (!state.webrtcCamConfig) return;   // server not in --webrtc-camera mode
    if (!wanted || !state.connected) {
        if (state.webrtcCamPc) stopWebRTCCamera(state.connected ? 'feed off screen' : 'disconnected');
        if (!wanted) { state.webrtcCamFailures = 0; state.webrtcCamRetryAt = 0; }
        return;
    }
    if (!state.webrtcCamPc) {
        if ((state.webrtcCamFailures || 0) >= WEBRTC_MAX_RETRIES) return;
        if (now < (state.webrtcCamRetryAt || 0)) return;
        startWebRTCCamera(state.webrtcCamConfig);
        return;
    }
    if ((now - state.webrtcCamStartAt) / 1000 < WEBRTC_START_GRACE_S) return;
    if (videoPlaying) {
        state.webrtcCamStall = 0;
        state.webrtcCamFailures = 0;
        return;
    }
    state.webrtcCamStall = (state.webrtcCamStall || 0) + 1;
    if (state.webrtcCamStall === 3) showCameraMessage('Camera stalled — recovering…');
    if (state.webrtcCamStall >= WEBRTC_STALL_LIMIT_S) webrtcCamFailed(`no frames for ${state.webrtcCamStall} s`);
}
setInterval(cameraLifecycleTick, 1000);
document.addEventListener('visibilitychange', cameraLifecycleTick);

async function startWebRTCCamera(webrtcCamConfig) {
    const v = elements.webrtcCam;
    if (!v) return;
    trackWebRTCVideoFps();
    stopWebRTCCamera('restart');
    showCameraMessage('Connecting camera…');

    const proto = window.location.protocol === 'https:' ? 'https' : 'http';
    const host = window.location.hostname || 'jetson-desktop.local';
    const port = (webrtcCamConfig && webrtcCamConfig.port) || 8889;
    const streamPath = (webrtcCamConfig && webrtcCamConfig.stream) || 'astra';
    const WHEP = (webrtcCamConfig && webrtcCamConfig.url) || `${proto}://${host}:${port}/${streamPath}/whep`;

    const lowLatency = (pc) => pc.getReceivers().forEach(r => {
        try { r.jitterBufferTarget = 0; } catch (_) {}
        try { r.playoutDelayHint = 0; } catch (_) {}
    });

    const pc = new RTCPeerConnection();
    state.webrtcCamPc = pc;
    state.webrtcCamStartAt = performance.now();
    state.webrtcCamStall = 0;
    const current = () => state.webrtcCamPc === pc;   // false once stopped/replaced
    try {
        pc.onconnectionstatechange = () => {
            if (current() && ['failed', 'disconnected'].includes(pc.connectionState)) {
                webrtcCamFailed(`connection ${pc.connectionState}`);
            }
        };

        pc.addTransceiver('video', { direction: 'recvonly' });
        pc.ontrack = e => {
            if (!current()) return;
            v.srcObject = e.streams[0];
            v.style.display = 'block';
            if (elements.cameraCanvas) elements.cameraCanvas.style.display = 'none';
            if (elements.cameraPlaceholder) elements.cameraPlaceholder.style.display = 'none';
            lowLatency(pc);
        };
        await pc.setLocalDescription(await pc.createOffer());
        await new Promise(res => {
            if (pc.iceGatheringState === 'complete') return res();
            pc.addEventListener('icegatheringstatechange',
                () => pc.iceGatheringState === 'complete' && res());
            setTimeout(res, 2000);
        });
        if (!current()) return;
        const r = await fetch(WHEP, { method: 'POST',
            headers: { 'Content-Type': 'application/sdp' }, body: pc.localDescription.sdp });
        if (!current()) return;
        if (!r.ok) {
            webrtcCamFailed(`WHEP HTTP ${r.status}`);
            return;
        }
        await pc.setRemoteDescription({ type: 'answer', sdp: await r.text() });
        lowLatency(pc);
        console.log('[webrtc-cam] connected to', WHEP);
    } catch (err) {
        if (current()) webrtcCamFailed(`start failed: ${err}`);
    }
}

function updateCameraLayout() {
    if (!elements.cameraPanels) return;
    if (state.mapEnabled) {
        elements.cameraPanels.style.display = 'grid';
        elements.cameraPanels.style.gridTemplateColumns = '1fr 1fr';
        elements.cameraPanels.style.gridAutoRows = '1fr';
        if (elements.rgbPanel) {
            elements.rgbPanel.style.gridColumn = '1';
            elements.rgbPanel.style.gridRow = '1';
        }
        if (elements.depthPanel) {
            elements.depthPanel.style.display = state.depthEnabled ? 'block' : 'none';
            elements.depthPanel.style.gridColumn = '1';
            elements.depthPanel.style.gridRow = '2';
        }
        if (elements.minimapPanel) {
            elements.minimapPanel.style.display = 'block';
            elements.minimapPanel.style.gridColumn = '2';
            elements.minimapPanel.style.gridRow = '1 / span 2';
        }
        // Stereo panels don't fit the 2-col map grid — hide them while the map is up.
        if (elements.oakLeftPanel) elements.oakLeftPanel.style.display = 'none';
        if (elements.oakRightPanel) elements.oakRightPanel.style.display = 'none';
    } else {
        elements.cameraPanels.style.display = 'flex';
        if (elements.rgbPanel) elements.rgbPanel.style.flex = '1';
        if (elements.depthPanel) {
            elements.depthPanel.style.display = state.depthEnabled ? 'block' : 'none';
            elements.depthPanel.style.flex = '1';
        }
        if (elements.minimapPanel) elements.minimapPanel.style.display = 'none';
        if (elements.oakLeftPanel) {
            elements.oakLeftPanel.style.display = state.stereoEnabled ? 'block' : 'none';
            elements.oakLeftPanel.style.flex = '1';
        }
        if (elements.oakRightPanel) {
            elements.oakRightPanel.style.display = state.stereoEnabled ? 'block' : 'none';
            elements.oakRightPanel.style.flex = '1';
        }
    }
    // IMU + 3D-detection strip follows the stereo toggle.
    if (elements.oakInfoStrip) elements.oakInfoStrip.style.display = state.stereoEnabled ? 'flex' : 'none';
}

if (elements.depthToggle) elements.depthToggle.addEventListener('click', () => {
    if (!state.connected) return;
    state.depthEnabled = !state.depthEnabled;
    elements.depthToggle.classList.toggle('active', state.depthEnabled);
    updateCameraLayout();
    sendMessage({ type: "toggle_depth", enabled: state.depthEnabled });
});

if (elements.stereoToggle) elements.stereoToggle.addEventListener('click', () => {
    if (!state.connected) return;
    state.stereoEnabled = !state.stereoEnabled;
    elements.stereoToggle.classList.toggle('active', state.stereoEnabled);
    updateCameraLayout();
    sendMessage({ type: "toggle_stereo", enabled: state.stereoEnabled });
});

// Stream profile is server-global; the readout's stream_profile keeps the toggle in sync.
if (elements.hqStreamToggle) elements.hqStreamToggle.addEventListener('click', () => {
    if (!state.connected) return;
    const high = !elements.hqStreamToggle.classList.contains('active');
    elements.hqStreamToggle.classList.toggle('active', high);
    sendMessage({ type: "set_stream_profile", profile: high ? 'high' : 'low' });
});

if (elements.scan3dToggle) elements.scan3dToggle.addEventListener('click', () => {
    if (!state.connected) return;
    state.scan3dEnabled = !state.scan3dEnabled;
    if (typeof updateScan3dUI === 'function') updateScan3dUI();
    sendMessage({ type: "toggle_3d_scan", enabled: state.scan3dEnabled });
});

if (elements.mapToggle) elements.mapToggle.addEventListener('click', () => {
    state.mapEnabled = !state.mapEnabled;
    elements.mapToggle.classList.toggle('active', state.mapEnabled);
    updateCameraLayout();
    if (state.mapEnabled) {
        drawNavMap();
        if (state.connected && (state.serverMode === 'ros2' || state.serverMode === 'sim')) {
            if (!state.slamActive) sendMessage({ type: 'start_slam' });
            sendMessage({ type: 'request_live_map' });
        }
    }
});

if (elements.frontierBtn) elements.frontierBtn.addEventListener('click', () => {
    if (!state.connected) return;
    const enabling = !state.frontierActive;
    sendMessage({ type: 'toggle_frontier', enabled: enabling });
});

if (elements.detectionToggle) elements.detectionToggle.addEventListener('click', () => {
    if (!state.connected) return;
    const newState = !state.detectionEnabled;
    state.detectionEnabled = newState; // Optimistic
    sendMessage({ type: "toggle_detection", enabled: newState });
});

if (elements.lidarToggle) elements.lidarToggle.addEventListener('click', () => {
    state.lidarEnabled = !state.lidarEnabled;
    elements.lidarToggle.classList.toggle('active', state.lidarEnabled);
    if (state.connected) sendMessage({ type: "toggle_lidar", enabled: state.lidarEnabled });
    // Gate Foxglove /scan subscription to match lidar enabled state
    if (state.lidarEnabled) foxgloveResubscribe('/scan');
    else foxgloveUnsubscribe('/scan');
    if (!state.lidarEnabled && elements.lidarCtx) {
        elements.lidarCtx.fillStyle = '#000';
        elements.lidarCtx.fillRect(0, 0, elements.lidarCanvas.width, elements.lidarCanvas.height);
    }
});

// Camera Actions
if (elements.captureBtn) elements.captureBtn.addEventListener('click', () => {
    if (!state.connected) return;
    sendMessage({ type: "capture_image" });
    elements.captureBtn.disabled = true;
    elements.captureBtn.textContent = '';
    setTimeout(() => { elements.captureBtn.disabled = false; elements.captureBtn.textContent = 'Capture'; }, 500);
});

if (elements.downloadImagesBtn) elements.downloadImagesBtn.addEventListener('click', () => {
    if (!state.connected) return;
    const shouldClear = confirm("Do you want to DELETE these images from the robot after downloading?\n\nOK = Download & Delete\nCancel = Download Only");
    elements.downloadImagesBtn.disabled = true;
    elements.downloadImagesBtn.textContent = 'Preparing...';
    sendMessage({ type: "download_images", clear: shouldClear });
});

if (elements.blurSweepBtn) elements.blurSweepBtn.addEventListener('click', () => {
    if (!state.connected) return;
    if (confirm("Ensure can is fixed distance. Robot will capture ~25 images. Start?")) {
        sendMessage({ type: "collect_blur_dataset" });
    }
});

window.goldenSetActive = false;
if (elements.goldenSetBtn) {
    elements.goldenSetBtn.addEventListener('click', () => {
        if (!state.connected) return;
        window.goldenSetActive = !window.goldenSetActive;
        if (window.goldenSetActive) {
            elements.goldenSetBtn.textContent = 'Golden Set: Stop';
            sendMessage({ type: "start_golden_collection" });
        } else {
            elements.goldenSetBtn.textContent = 'Golden Set: Start';
            sendMessage({ type: "stop_golden_collection" });
        }
    });
}

function handleDownloadResponse(data) {
    elements.downloadImagesBtn.disabled = false;
    elements.downloadImagesBtn.textContent = 'Download All';

    if (data.success && data.zip_data) {
        const byteCharacters = atob(data.zip_data);
        const byteNumbers = new Array(byteCharacters.length);
        for (let i = 0; i < byteCharacters.length; i++) byteNumbers[i] = byteCharacters.charCodeAt(i);
        const byteArray = new Uint8Array(byteNumbers);
        const blob = new Blob([byteArray], { type: 'application/zip' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = data.filename || 'training_images.zip';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    } else {
        alert(data.error || 'No images to download');
    }
}

function handleBlurResponse(data) {
    if (data.status === "started") {
        elements.blurSweepBtn.disabled = true;
        elements.blurSweepBtn.textContent = "Sweeping...";
    } else if (data.status === "complete") {
        elements.blurSweepBtn.disabled = false;
        elements.blurSweepBtn.textContent = "Blur Sweep";
    } else if (data.status === "error") {
        elements.blurSweepBtn.disabled = false;
        elements.blurSweepBtn.textContent = "Blur Sweep";
        alert("Sweep failed:" + data.message);
    }
}

// =================================================================
// Gamepad & Input
// =================================================================
// =================================================================
// Gamepad Widget
// =================================================================
function showGamepadWidget(show) {
    const widget = document.getElementById('gamepad-widget');
    const sliders = document.querySelector('.sliders-container');
    if (!widget) return;
    if (show) {
        widget.style.display = 'flex';
        if (sliders) sliders.style.display = 'none';
    } else {
        widget.style.display = 'none';
        if (sliders) sliders.style.display = '';
    }
}

function drawGamepadWidget(axes, buttons) {
    // Analog sticks — update SVG circle cx/cy
    const maxTravel = 9;
    const leftStick = document.getElementById('LeftStick');
    if (leftStick && axes.length >= 2) {
        leftStick.setAttribute('cx', 166 + (axes[0] || 0) * maxTravel);
        leftStick.setAttribute('cy', 238 + (axes[1] || 0) * maxTravel);
    }
    const rightStick = document.getElementById('RightStick');
    if (rightStick && axes.length >= 4) {
        rightStick.setAttribute('cx', 278 + (axes[2] || 0) * maxTravel);
        rightStick.setAttribute('cy', 238 + (axes[3] || 0) * maxTravel);
    }

    // D-pad arrows
    const dpadMap = { 12: 'dpad-up', 13: 'dpad-down', 14: 'dpad-left', 15: 'dpad-right' };
    for (const [idx, id] of Object.entries(dpadMap)) {
        const el = document.getElementById(id);
        if (el) el.setAttribute('fill', buttons[idx] && buttons[idx].pressed ? 'hsl(210,80%,60%)' : 'hsl(218,25%,30%)');
    }

    // Face buttons
    const faceMap = [
        { idx: 0, id: 'face-a', on: 'hsl(220,80%,60%)', off: 'hsl(220,45%,22%)' },
        { idx: 1, id: 'face-b', on: 'hsl(0,80%,60%)', off: 'hsl(0,45%,22%)' },
        { idx: 2, id: 'face-x', on: 'hsl(270,80%,60%)', off: 'hsl(270,45%,22%)' },
        { idx: 3, id: 'face-y', on: 'hsl(120,80%,45%)', off: 'hsl(120,45%,22%)' },
    ];
    faceMap.forEach(({ idx, id, on, off }) => {
        const el = document.getElementById(id);
        if (el) el.setAttribute('fill', buttons[idx] && buttons[idx].pressed ? on : off);
    });

    // R2 trigger bar
    const r2Bar = document.getElementById('r2-bar');
    if (r2Bar && buttons[7]) r2Bar.setAttribute('width', (buttons[7].value || 0) * 40);

    // Button pills
    const pillDefs = [
        { idx: 0, label: 'Stop', color: 'var(--bad-bright)' },
        { idx: 2, label: 'Detect', color: 'var(--accent)' },
        { idx: 3, label: 'Auto', color: 'var(--accent)' },
    ];
    const pillContainer = document.getElementById('gamepad-btns');
    if (pillContainer) {
        if (!pillContainer.children.length) {
            pillDefs.forEach(({ label }, i) => {
                const pill = document.createElement('span');
                pill.id = `gp-pill-${i}`;
                pill.style.cssText = 'padding: 0.15rem 0.5rem; border-radius: 999px; border: 1px solid var(--border-color); background: var(--bg-secondary); color: var(--text-muted); transition: all 0.1s;';
                pill.textContent = label;
                pillContainer.appendChild(pill);
            });
        }
        pillDefs.forEach(({ idx, color }, i) => {
            const pill = document.getElementById(`gp-pill-${i}`);
            if (!pill) return;
            const pressed = buttons[idx] && buttons[idx].pressed;
            pill.style.background = pressed ? color : 'var(--bg-secondary)';
            pill.style.color = pressed ? 'var(--bg-primary)' : 'var(--text-muted)';
            pill.style.borderColor = pressed ? color : 'var(--border-color)';
        });
    }
}

window.addEventListener("gamepadconnected", (e) => {
    state.gamepadIndex = e.gamepad.index;
    if (elements.controllerName) elements.controllerName.textContent = e.gamepad.id.substring(0, 30);
    if (elements.gamepadIndicator) elements.gamepadIndicator.classList.add('connected');
    if (elements.gamepadStatusText) elements.gamepadStatusText.textContent = 'Connected';
    showGamepadWidget(true);
});

window.addEventListener("gamepaddisconnected", (e) => {
    if (state.gamepadIndex === e.gamepad.index) {
        state.gamepadIndex = null;
        if (elements.controllerName) elements.controllerName.textContent = "No controller";
        if (elements.gamepadIndicator) elements.gamepadIndicator.classList.remove('connected');
        if (elements.gamepadStatusText) elements.gamepadStatusText.textContent = 'No Controller';
        showGamepadWidget(false);
    }
});

const buttonDebounce = { stop: false, square: false, triangle: false, dUp: false, dDown: false, dLeft: false };

// Trigger rumble on the connected gamepad if it supports vibration.
// weakMagnitude = high-frequency motor, strongMagnitude = low-frequency motor (both 0–1).
function rumble(weakMagnitude, strongMagnitude, duration = 200) {
    if (state.gamepadIndex === null) return;
    const gp = navigator.getGamepads()[state.gamepadIndex];
    if (gp && gp.vibrationActuator) {
        gp.vibrationActuator.playEffect('dual-rumble', {
            startDelay: 0,
            duration,
            weakMagnitude,
            strongMagnitude,
        });
    }
}

function pollGamepad() {
    let gamepad = null;
    if (state.gamepadIndex !== null) {
        gamepad = navigator.getGamepads()[state.gamepadIndex];
    }

    // Robust Auto-Discovery Fallback: Scan navigator.getGamepads() if none registered
    if (!gamepad) {
        const gps = navigator.getGamepads();
        for (let i = 0; i < gps.length; i++) {
            if (gps[i]) {
                state.gamepadIndex = i;
                gamepad = gps[i];
                if (elements.controllerName) elements.controllerName.textContent = gamepad.id.substring(0, 30);
                if (elements.gamepadIndicator) elements.gamepadIndicator.classList.add('connected');
                if (elements.gamepadStatusText) elements.gamepadStatusText.textContent = 'Connected';
                showGamepadWidget(true);
                break;
            }
        }
    }

    if (!gamepad) return;

    // Draw live stick + button visualization regardless of WebSocket connection status
    drawGamepadWidget(gamepad.axes, gamepad.buttons);

    // Only process robot control commands if we are actually connected to the WebSocket server
    if (!state.connected) return;

    // 1. E-Stop (X / Cross / Button 0)
    if (gamepad.buttons[0].pressed) {
        if (!buttonDebounce.stop) {
            buttonDebounce.stop = true;
            sendMessage({ type: "stop" });
            rumble(1.0, 1.0, 500);
        }
        return;
    }
    buttonDebounce.stop = false;

    // 2. Square (Toggle Detection)
    if (gamepad.buttons[2].pressed && !buttonDebounce.square) {
        buttonDebounce.square = true;
        const newState = !state.detectionEnabled;
        state.detectionEnabled = newState;
        sendMessage({ type: "toggle_detection", enabled: newState });
    } else if (!gamepad.buttons[2].pressed) {
        buttonDebounce.square = false;
    }

    // 3. Triangle (Toggle Auto-Drive)
    if (gamepad.buttons[3].pressed && !buttonDebounce.triangle) {
        buttonDebounce.triangle = true;
        if (state.detectionEnabled) {
            autoDriveToggle();
        }
    } else if (!gamepad.buttons[3].pressed) {
        buttonDebounce.triangle = false;
    }

    // D-pad toggles (buttons 12–14)
    // Up (12) Lidar
    // Down(13) Depth Camera
    // Left(14) Map
    const dUp = gamepad.buttons[12];
    if (dUp && dUp.pressed && !buttonDebounce.dUp) {
        buttonDebounce.dUp = true;
        state.lidarEnabled = !state.lidarEnabled;
        if (elements.lidarToggle) elements.lidarToggle.classList.toggle('active', state.lidarEnabled);
        if (state.connected) sendMessage({ type: 'toggle_lidar', enabled: state.lidarEnabled });
        if (state.lidarEnabled) foxgloveResubscribe('/scan');
        else foxgloveUnsubscribe('/scan');
        if (!state.lidarEnabled && elements.lidarCtx)
            elements.lidarCtx.fillRect(0, 0, elements.lidarCanvas.width, elements.lidarCanvas.height);
        rumble(0.4, 0.0, 120);
    } else if (!dUp || !dUp.pressed) {
        buttonDebounce.dUp = false;
    }

    const dDown = gamepad.buttons[13];
    if (dDown && dDown.pressed && !buttonDebounce.dDown) {
        buttonDebounce.dDown = true;
        if (state.connected) {
            state.depthEnabled = !state.depthEnabled;
            if (elements.depthToggle) elements.depthToggle.classList.toggle('active', state.depthEnabled);
            updateCameraLayout();
            sendMessage({ type: 'toggle_depth', enabled: state.depthEnabled });
        }
        rumble(0.4, 0.0, 120);
    } else if (!dDown || !dDown.pressed) {
        buttonDebounce.dDown = false;
    }

    const dLeft = gamepad.buttons[14];
    if (dLeft && dLeft.pressed && !buttonDebounce.dLeft) {
        buttonDebounce.dLeft = true;
        state.mapEnabled = !state.mapEnabled;
        if (elements.mapToggle) elements.mapToggle.classList.toggle('active', state.mapEnabled);
        updateCameraLayout();
        if (state.mapEnabled) {
            drawNavMap();
            if (state.connected && (state.serverMode === 'ros2' || state.serverMode === 'sim')) {
                if (!state.slamActive) sendMessage({ type: 'start_slam' });
                sendMessage({ type: 'request_live_map' });
            }
        }
        rumble(0.4, 0.0, 120);
    } else if (!dLeft || !dLeft.pressed) {
        buttonDebounce.dLeft = false;
    }

    // 4. Joystick Drive (Holonomic Mecanum)
    // Right stick: forward/backward (vx) + strafe left/right (vy)
    // Left stick: rotate in place (omega)
    // Both sticks can be used simultaneously.
    // Only if NOT auto-driving
    if (!state.isAutoDriving) {
        const deadzone = 0.1;

        // Right stick
        let rx = gamepad.axes[2]; // Strafe X
        let ry = gamepad.axes[3]; // Forward/Back Y

        // Left stick
        let lx = gamepad.axes[0]; // Rotation X

        if (Math.abs(rx) < deadzone) rx = 0;
        if (Math.abs(ry) < deadzone) ry = 0;
        if (Math.abs(lx) < deadzone) lx = 0;

        // R2 (right trigger) boosts move speed; low base for slow/accurate SLAM driving
        const BASE_SCALE = 0.20; // no R2: ~40 PWM
        const FAST_SCALE = 0.45; // full R2: ~90 PWM
        const r2 = gamepad.buttons[7] ? gamepad.buttons[7].value : 0;
        const MOVE_SCALE = BASE_SCALE + r2 * (FAST_SCALE - BASE_SCALE);
        const ROT_SCALE = 0.5 + r2 * (1.0 - 0.5);

        // Quadratic expo: fine control at low deflections, full speed at max stick
        const expo = v => Math.sign(v) * Math.pow(Math.abs(v), 1.5);

        const vx = -expo(ry) * MOVE_SCALE; // Right stick Y up forward (positive vx)
        const vy = -expo(rx) * MOVE_SCALE; // Right stick X right strafe right
        const omega = -expo(lx) * ROT_SCALE; // Left stick X right rotate CW

        const vxR = Math.round(vx * 100) / 100;
        const vyR = Math.round(vy * 100) / 100;
        const omegaR = Math.round(omega * 100) / 100;

        // Send while sticks are active; on release, keep sending zeros for ~333 ms
        // (20 frames at 60 fps) so controller Bluetooth drift or a dropped message
        // doesn't leave the server with a stale non-zero target.
        const anyActive = vxR !== 0 || vyR !== 0 || omegaR !== 0;
        let shouldSend = false;
        if (anyActive) {
            state.stopFrameCount = 3; // arm continuous stop on release (~50 ms)
            shouldSend = true;
        } else if (state.stopFrameCount > 0) {
            state.stopFrameCount--;
            shouldSend = true; // keep sending zeros until counter expires
        }

        if (shouldSend) {
            const now = Date.now();
            const timeSinceLastSend = now - (state.lastSendTime || 0);

            // Throttle to 20 Hz (50 ms) to avoid TCP queueing lag, but always send stops instantly.
            if (timeSinceLastSend >= 50 || !anyActive) {
                sendMessage({ type: "set_move", vx: vxR, vy: vyR, omega: omegaR });
                state.lastSendTime = now;
                state.lastVx = vxR;
                state.lastVy = vyR;
                state.lastOmega = omegaR;

                // Mirror approximate forward power to UI sliders
                const approxPower = Math.max(-1, Math.min(1, vxR));
                if (elements.leftSlider) {
                    elements.leftSlider.value = Math.round(approxPower * 100);
                    updateVisuals(elements.leftSlider.value, elements.leftFill, elements.leftThumb);
                }
                if (elements.rightSlider) {
                    elements.rightSlider.value = Math.round(approxPower * 100);
                    updateVisuals(elements.rightSlider.value, elements.rightFill, elements.rightThumb);
                }
            }
        }
    }
}

// Keyboard Support
const keysPressed = {};
window.addEventListener('keydown', (e) => {
    if (!state.connected) return;
    const key = e.key.toLowerCase();

    // Space = Capture
    if (key === ' ' && elements.captureBtn && !elements.captureBtn.disabled) {
        e.preventDefault();
        elements.captureBtn.click();
        return;
    }

    // WASD requires keyboard toggle
    if (!elements.keyboardToggle || !elements.keyboardToggle.checked) return;
    if (state.isAutoDriving) return;

    if (keysPressed[key]) return;
    keysPressed[key] = true;

    if (['w', 'a', 's', 'd', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright'].includes(key)) {
        updateKeyboardDrive();
    }
});

window.addEventListener('keyup', (e) => {
    const key = e.key.toLowerCase();
    keysPressed[key] = false;

    if (['w', 'a', 's', 'd', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright'].includes(key)) {
        updateKeyboardDrive();
    }
});

function updateKeyboardDrive() {
    if (state.isAutoDriving) return;

    const w = keysPressed['w'] || keysPressed['arrowup'];
    const s = keysPressed['s'] || keysPressed['arrowdown'];
    const a = keysPressed['a'] || keysPressed['arrowleft'];
    const d = keysPressed['d'] || keysPressed['arrowright'];

    if (elements.btnW) w ? elements.btnW.classList.add('active') : elements.btnW.classList.remove('active');
    if (elements.btnS) s ? elements.btnS.classList.add('active') : elements.btnS.classList.remove('active');
    if (elements.btnA) a ? elements.btnA.classList.add('active') : elements.btnA.classList.remove('active');
    if (elements.btnD) d ? elements.btnD.classList.add('active') : elements.btnD.classList.remove('active');

    let lp = 0, rp = 0;
    const pwr = (elements.keyPower && elements.keyPower.value) ? parseFloat(elements.keyPower.value) : 0.5;

    if (w) { lp += pwr; rp += pwr; }
    if (s) { lp -= pwr; rp -= pwr; }
    if (a) { lp -= pwr; rp += pwr; } // Pivot Left
    if (d) { lp += pwr; rp -= pwr; } // Pivot Right

    lp = Math.max(-1, Math.min(1, lp));
    rp = Math.max(-1, Math.min(1, rp));

    // Send only if changed
    if (lp === 0 && rp === 0 && (state.lastLeftPower !== 0 || state.lastRightPower !== 0)) {
        sendMessage({ type: "stop_manual" });
        state.lastLeftPower = 0; state.lastRightPower = 0;
    } else if (Math.abs(lp - state.lastLeftPower) > 0.01 || Math.abs(rp - state.lastRightPower) > 0.01) {
        sendMessage({ type: "set_power", motor: "left", power: lp });
        sendMessage({ type: "set_power", motor: "right", power: rp });
        state.lastLeftPower = lp; state.lastRightPower = rp;
    }

    // Update Sliders
    if (elements.leftSlider && elements.leftFill) {
        elements.leftSlider.value = Math.round(lp * 100);
        updateVisuals(elements.leftSlider.value, elements.leftFill, elements.leftThumb);
    }
    if (elements.rightSlider && elements.rightFill) {
        elements.rightSlider.value = Math.round(rp * 100);
        updateVisuals(elements.rightSlider.value, elements.rightFill, elements.rightThumb);
    }
}
