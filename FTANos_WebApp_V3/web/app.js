// FTANos Web — frontend logic
// Image click/mouse mapping follows the Subground_HVSR_WebApp pattern:
// backend returns axes bbox in figure-fraction + data bounds; we invert.

const $ = id => document.getElementById(id);

let fileLoaded = false;
let mapBnds = null, mapAxes = null;      // FTAN map coordinate mapping
let waveBnds = null, waveAxes = null;
let specBnds = null, specAxes = null;
let layers = [];                          // [{thk, vs}] editable model
let running = false;

// ─────────────────────────────────────────────────────────── helpers ──
function setStatus(msg, color = '#60a5fa') {
    const el = $('status-bar');
    el.textContent = msg;
    el.style.color = color;
}

function digMode() {
    return document.querySelector('input[name="digmode"]:checked').value;
}

function mapKind() {
    return document.querySelector('input[name="mapkind"]:checked').value;
}

function gatherParams() {
    return {
        Tmin:  parseFloat($('p-tmin').value),
        Tmax:  parseFloat($('p-tmax').value),
        vel1:  parseFloat($('p-vmin').value),
        vel2:  parseFloat($('p-vmax').value),
        nfilt: parseInt($('p-nfilt').value),
        alpha: parseFloat($('p-alpha').value),
        dist:  parseFloat($('p-dist').value),
        dt:    parseFloat($('p-dt').value),
        w0:    parseFloat($('p-w0').value),
        poisson: parseFloat($('p-poisson').value),
        map_kind: mapKind(),
    };
}

function pushParams(cb) {
    eel.set_params(gatherParams())(cb || function(){});
}

// Convert a mouse event on a plot <img> to data coordinates.
function imgToData(event, img, axes, bnds) {
    if (!img || img.style.display === 'none' || !axes || !bnds) return null;
    const rect = img.getBoundingClientRect();
    const fx = (event.clientX - rect.left) / rect.width;
    const fy = (event.clientY - rect.top) / rect.height;
    const ax = (fx - axes.x0) / (axes.x1 - axes.x0);
    const ay = (fy - (1 - axes.y1)) / (axes.y1 - axes.y0);
    if (ax < 0 || ax > 1 || ay < 0 || ay > 1) return null;
    let x = bnds.xmin + ax * (bnds.xmax - bnds.xmin);
    if (bnds.logx) x = Math.pow(10, x);
    const y = bnds.ymax - ay * (bnds.ymax - bnds.ymin);
    return {x: x, y: y};
}

// ─────────────────────────────────────────────────────── file loading ──
function afterLoad(result) {
    if (!result || !result.success) {
        if (result && result.error !== 'Cancelled')
            setStatus('⚠️ ' + (result ? result.error : 'load failed'), '#f87171');
        return;
    }
    fileLoaded = true;
    $('compute-btn').disabled = false;
    $('p-dt').value = result.dt;
    $('p-dist').value = result.dist.toFixed(1);
    updateShotSelector(result.meta);
    const shotNote = (result.meta.shot !== undefined)
        ? '  shot=' + result.meta.shot : '';
    setStatus('Loaded ' + result.file + '  (' + result.meta.npts +
              ' samples, dt=' + result.dt + ' s)' + shotNote, '#34d399');
    $('ftan-img').style.display = 'none';
    $('map-placeholder').style.display = 'block';
    refreshWaveform();
    refreshSpectrum();
    updatePickCount({disp: [], upper: [], lower: []});
}

// Populate/hide the Tromino shot dropdown from the load metadata (item iv).
function updateShotSelector(meta) {
    const row = $('shot-row');
    const sel = $('p-shot');
    if (!meta || meta.n_shots === undefined) { row.style.display = 'none'; return; }
    const n = meta.n_shots;
    let opts = '<option value="-1">Stack all (' + n + ')</option>';
    for (let i = 0; i < n; i++)
        opts += '<option value="' + i + '">Shot ' + (i + 1) + ' / ' + n + '</option>';
    sel.innerHTML = opts;
    sel.value = (meta.shot === 'stack' || meta.shot === undefined) ? '-1'
                                                                   : String(meta.shot);
    row.style.display = 'flex';
}

function shotChanged() {
    eel.select_tromino_shot(parseInt($('p-shot').value))(afterLoad);
}

function openSac()    { eel.open_sac_file()(afterLoad); }
function openAscii()  { eel.open_ascii_file(parseFloat($('p-dt').value))(afterLoad); }
function openTromino(){ eel.open_tromino_file(34, 2, 3, 1024)(afterLoad); }

function showInfo() {
    eel.get_info()(function(r) {
        if (!r.success) { setStatus('⚠️ ' + r.error, '#f87171'); return; }
        let txt = '';
        for (const [k, v] of Object.entries(r.meta))
            txt += k.padEnd(16) + ' : ' + v + '\n';
        $('info-body').textContent = txt;
        $('info-modal').style.display = 'flex';
    });
}

// ─────────────────────────────────────────────────────────── plotting ──
function refreshWaveform() {
    if (!fileLoaded) return;
    eel.plot_waveform($('show-syn').checked)(function(r) {
        if (!r || !r.success) return;
        $('wave-placeholder').style.display = 'none';
        const img = $('waveform-img');
        img.src = r.image; img.style.display = 'block';
        waveAxes = r.axes_norm; waveBnds = r.data_bounds;
    });
}

function refreshSpectrum() {
    if (!fileLoaded) return;
    const showSyn = $('show-syn') ? $('show-syn').checked : true;
    eel.plot_spectrum(showSyn)(function(r) {
        if (!r || !r.success) return;
        $('spec-placeholder').style.display = 'none';
        const img = $('spectrum-img');
        img.src = r.image; img.style.display = 'block';
        specAxes = r.axes_norm; specBnds = r.data_bounds;
    });
}

function mapCmax() {
    const el = $('map-cmax');
    return el ? parseFloat(el.value) : null;
}

function showOvertones() {
    const el = $('show-overtones');
    return el ? el.checked : true;
}

function refreshMap() {
    eel.plot_ftan_map(mapCmax(), showOvertones())(function(r) {
        if (!r || !r.success) return;
        $('map-placeholder').style.display = 'none';
        const img = $('ftan-img');
        img.src = r.image; img.style.display = 'block';
        mapAxes = r.axes_norm; mapBnds = r.data_bounds;
    });
}

function cmaxChanged() {
    const v = $('map-cmax').value;
    $('map-cmax-val').textContent = v;
    if (fileLoaded && $('ftan-img').style.display !== 'none') refreshMap();
}

function redrawProfile() {
    const val = id => { const v = $(id).value; return v === '' ? null : parseFloat(v); };
    eel.plot_profile(val('ax-vmin'), val('ax-vmax'),
                     val('ax-dmin'), val('ax-dmax'))(function(r) {
        if (!r || !r.success) return;
        $('profile-placeholder').style.display = 'none';
        const img = $('profile-img');
        img.src = r.image; img.style.display = 'block';
    });
}

function resetProfileAxes() {
    ['ax-vmin', 'ax-vmax', 'ax-dmin', 'ax-dmax'].forEach(id => $(id).value = '');
    redrawProfile();
}

// ─────────────────────────────────────────────────────── mouse readouts ──
function waveMouseMove(e) {
    const p = imgToData(e, $('waveform-img'), waveAxes, waveBnds);
    if (p) $('wave-readout').textContent =
        't(s)=' + p.x.toFixed(3) + '  amp=' + p.y.toExponential(3);
}

function specMouseMove(e) {
    const p = imgToData(e, $('spectrum-img'), specAxes, specBnds);
    if (p) $('spec-readout').textContent =
        'F(Hz)=' + p.x.toFixed(3) + '  T(s)=' + (1 / p.x).toFixed(3) +
        '  Amp=' + p.y.toExponential(2);
}

function mapMouseMove(e) {
    const p = imgToData(e, $('ftan-img'), mapAxes, mapBnds);
    if (p) $('map-readout').textContent =
        'T(s)=' + p.x.toFixed(4) + '  U(m/s)=' + p.y.toFixed(1);
}

// ─────────────────────────────────────────────────────────── FTAN map ──
function mapKindChanged() {
    $('w0-row').style.display = (mapKind() === 'cwt') ? 'flex' : 'none';
    if (fileLoaded && $('ftan-img').style.display !== 'none') computeMap();
}

function computeMap() {
    if (!fileLoaded) return;
    setStatus('Computing ' + (mapKind() === 'cwt' ? 'CWT' : 'FTAN') + ' map…', '#fbbf24');
    pushParams(function() {
        eel.compute_map()(function(r) {
            if (!r || !r.success) {
                setStatus('⚠️ ' + (r ? r.error : 'map failed'), '#f87171');
                return;
            }
            $('map-placeholder').style.display = 'none';
            const img = $('ftan-img');
            img.src = r.image; img.style.display = 'block';
            mapAxes = r.axes_norm; mapBnds = r.data_bounds;
            refreshMap();        // re-render honouring colour max + overtones
            setStatus('Map ready — pick the dispersion curve (Digitize → Disp. Curve).', '#34d399');
            refreshSpectrum();   // band highlight follows Tmin/Tmax
        });
    });
}

function mapClick(e) {
    const mode = digMode();
    if (mode === 'view') return;
    const p = imgToData(e, $('ftan-img'), mapAxes, mapBnds);
    if (!p) return;
    eel.add_pick(p.x, p.y, mode, $('snap-max').checked)(function(r) {
        if (!r.success) return;
        updatePickCount(r.picks);
        refreshMap();
    });
}

function undoPick() {
    eel.undo_pick(digMode() === 'view' ? 'disp' : digMode())(function(r) {
        updatePickCount(r.picks); refreshMap();
    });
}

function clearAllPicks() {
    eel.clear_picks(null)(function(r) {
        updatePickCount(r.picks); refreshMap();
    });
}

function updatePickCount(picks) {
    $('pick-count').textContent =
        picks.disp.length + ' disp / ' + picks.upper.length + ' up / ' +
        picks.lower.length + ' low';
}

// update mode tag as radios change
document.querySelectorAll('input[name="digmode"]').forEach(el =>
    el.addEventListener('change', () => {
        const m = digMode();
        const tag = $('map-mode-tag');
        tag.textContent = m.toUpperCase();
        tag.classList.toggle('active', m !== 'view');
    }));

// ─────────────────────────────────────────────────────── model table ──
function defaultLayers() {
    const thk = [2, 2, 2, 2, 2, 2.5, 2.5, 2.5, 2.5, 5, 5, 5, 5, 5, 5, 5];
    const vs  = [1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000,
                 1500, 1500, 1500, 1500, 1500, 1500, 1500, 1500];
    return thk.map((t, i) => ({thk: t, vs: vs[i]}));
}

function renderModelTable(rows) {
    const tb = $('model-tbody');
    tb.innerHTML = '';
    let depth = 0;
    layers.forEach((L, i) => {
        const row = rows && rows[i];
        const tr = document.createElement('tr');
        tr.innerHTML =
            '<td class="ro">' + depth.toFixed(1) + '</td>' +
            '<td><input value="' + L.thk + '" onchange="updLayer(' + i + ',\'thk\',this.value)"></td>' +
            '<td class="ro">' + (row ? row.rho.toFixed(2) : '—') + '</td>' +
            '<td class="ro">' + (row ? row.vp.toFixed(0) : '—') + '</td>' +
            '<td><input value="' + L.vs + '" onchange="updLayer(' + i + ',\'vs\',this.value)"></td>';
        tb.appendChild(tr);
        depth += parseFloat(L.thk) || 0;
    });
}

function pushModel(cb) {
    eel.set_model(layers.map(l => l.thk), layers.map(l => l.vs),
                  parseFloat($('p-poisson').value))(function(r) {
        if (r.success && modelView() === 'table') renderModelTable(r.rows);
        if (cb) cb(r);
    });
}

function modelView() {
    const el = document.querySelector('input[name="modelview"]:checked');
    return el ? el.value : 'table';
}

// Read-only render used by the Best-fit view (item i).
function renderModelReadonly(rows) {
    const tb = $('model-tbody');
    tb.innerHTML = '';
    rows.forEach(row => {
        const tr = document.createElement('tr');
        tr.innerHTML =
            '<td class="ro">' + row.depth.toFixed(1) + '</td>' +
            '<td class="ro">' + row.thk.toFixed(1) + '</td>' +
            '<td class="ro">' + row.rho.toFixed(2) + '</td>' +
            '<td class="ro">' + row.vp.toFixed(0) + '</td>' +
            '<td class="ro">' + row.vs.toFixed(1) + '</td>';
        tb.appendChild(tr);
    });
}

function modelViewChanged() {
    const which = modelView();
    if (which === 'table') {
        pushModel();                       // restore editable initial model
        return;
    }
    eel.get_model_view(which)(function(r) {
        if (!r || !r.success) {
            setStatus('No best-fit model yet — run an inversion first.', '#fbbf24');
            document.querySelector('input[name="modelview"][value="table"]')
                .checked = true;
            pushModel();
            return;
        }
        renderModelReadonly(r.rows);
    });
}

function updLayer(i, key, val) {
    layers[i][key] = parseFloat(val);
    pushModel(() => redrawProfile());
}

function addLayer() {
    const last = layers[layers.length - 1];
    layers.push({thk: last.thk, vs: last.vs});
    pushModel(() => redrawProfile());
}

function removeLayer() {
    if (layers.length > 2) layers.pop();
    pushModel(() => redrawProfile());
}

$('p-poisson').addEventListener('change', () => pushModel(() => redrawProfile()));

function syncModelFromBackend(cb) {
    eel.get_model()(function(r) {
        if (r.success) {
            layers = r.rows.map(row => ({thk: row.thk, vs: row.vs}));
            renderModelTable(r.rows);
        }
        if (cb) cb();
    });
}

// ─────────────────────────────────────────────────────── forward model ──
function forwardModel() {
    pushParams();
    pushModel(function() {
        setStatus('Forward modelling…', '#fbbf24');
        eel.forward_model()(function(r) {
            if (!r.success) { setStatus('⚠️ ' + r.error, '#f87171'); return; }
            const tb = $('fm-tbody');
            tb.innerHTML = '';
            r.rows.forEach(row => {
                const tr = document.createElement('tr');
                tr.innerHTML = '<td>' + row.f + '</td><td>' + row.T +
                    '</td><td>' + row.U + '</td><td>' +
                    (row.C === null ? '—' : row.C) + '</td>';
                tb.appendChild(tr);
            });
            setStatus('Forward model done — overlaid on FTAN map.', '#34d399');
            refreshMap();
            redrawProfile();
        });
    });
}

// ─────────────────────────────────────────────────────────── inversion ──
function setRunning(on, label) {
    running = on;
    $('invert-btn').disabled = on;
    $('mcmc-btn').disabled = on;
    $('stop-btn').style.display = on ? 'inline-block' : 'none';
    $('inv-progress-wrap').style.display = on ? 'block' : 'none';
    if (on) { $('inv-progress').style.width = '0%';
              $('inv-progress-label').textContent = label || ''; }
}

function stopRun() { eel.stop_run()(); setStatus('Stopping…', '#fbbf24'); }

// progress callbacks invoked from Python
eel.expose(nmProgress);
function nmProgress(i, n, score, best) {
    $('inv-progress').style.width = (100 * i / n).toFixed(1) + '%';
    $('inv-progress-label').textContent =
        'NM instance ' + i + '/' + n + '  score=' + score.toFixed(3) +
        '  best=' + best.toFixed(3);
}

eel.expose(mcmcProgress);
function mcmcProgress(i, n, L, Lbest, acc, step) {
    $('inv-progress').style.width = (100 * i / n).toFixed(1) + '%';
    $('inv-progress-label').textContent =
        'MCMC ' + i + '/' + n + '  L1=' + L.toFixed(2) +
        '  best=' + Lbest.toFixed(2) +
        (acc !== null ? '  acc=' + (100 * acc).toFixed(0) + '%' : '') +
        '  step=' + step.toFixed(3);
}

function invParams() {
    return {
        poisson:      parseFloat($('p-poisson').value),
        max_vs:       parseFloat($('p-maxvs').value),      // m/s
        min_vs:       parseFloat($('p-minvs').value),      // m/s, hard floor
        nm_instances: parseInt($('p-nminst').value),
        nm_max_iter:  parseInt($('p-nmiter').value),
        nm_no_improv_break: parseInt($('p-nmbreak').value),
        nm_step:      parseFloat($('p-nmstep').value),
        n_ite:        parseInt($('p-mcite').value),
        n_burn:       parseInt($('p-mcburn').value),
        step_size:    parseFloat($('p-mcstep').value),
        step_floor:   parseFloat($('p-mcfloor').value),
        mc_alpha:     parseFloat($('p-mcalpha').value),
        mc_beta:      parseFloat($('p-mcbeta').value),
        adaptive:     $('p-adaptive').checked,
        use_bounds:   $('p-usebounds').checked,
        write_table:  $('p-writetable').checked,
        start_from:   document.querySelector('input[name="mcstart"]:checked').value,
    };
}

const INV_DEFAULTS = {
    'p-nminst': 18, 'p-nmiter': 500, 'p-nmbreak': 100, 'p-nmstep': 0.11,
    'p-maxvs': 4000, 'p-minvs': 50,
    'p-mcite': 2000, 'p-mcburn': 1, 'p-mcstep': 0.01, 'p-mcfloor': 0.08,
    'p-mcalpha': 0.51, 'p-mcbeta': 1.01,
};

function resetInvDefaults() {
    for (const [id, v] of Object.entries(INV_DEFAULTS)) $(id).value = v;
    $('p-adaptive').checked = true;
    $('p-usebounds').checked = true;
    $('p-writetable').checked = false;
    document.querySelector('input[name="mcstart"][value="nm"]').checked = true;
    setStatus('Inversion parameters reset to defaults.', '#34d399');
}

function afterInversion(r, kind) {
    setRunning(false);
    if (!r.success) { setStatus('⚠️ ' + r.error, '#f87171'); return; }
    if (kind === 'nm') {
        $('inv-stats').textContent =
            'NM best score = ' + r.best.toFixed(3) +
            '   L1 = ' + r.L1.toFixed(2) +
            '\ninstances: [' + r.scores.map(s => s.toFixed(2)).join(', ') + ']';
        setStatus('NM inversion complete. Best score ' + r.best.toFixed(3) +
                  ' — consider MCMC next for uncertainties.', '#34d399');
    } else {
        $('inv-stats').textContent =
            'MCMC kept ' + r.n_kept + ' models   L1 best = ' +
            r.L1_best.toFixed(2) +
            (r.acc !== null ? '   mean acc = ' + (100 * r.acc).toFixed(0) + '%' : '') +
            '\nstart: ' + r.start_used +
            '   σ from FTAN bounds: ' + (r.used_bounds ? 'yes' : 'no');
        setStatus('MCMC complete (' + r.n_kept + ' models kept).', '#34d399');
    }
    syncModelFromBackend(function() {
        modelViewChanged();   // honour Initial/Best table view (item i)
        refreshMap();
        redrawProfile();
        refreshWaveform();    // synthetic overlay now available
        refreshSpectrum();    // synthetic spectral response now available (item vii)
    });
}

function runNM() {
    if (running) return;
    pushParams();
    pushModel(function() {
        setRunning(true, 'Starting Nelder-Mead…');
        setStatus('Running staggered Nelder-Mead inversion…', '#fbbf24');
        eel.run_inversion(invParams())(r => afterInversion(r, 'nm'));
    });
}

function runMcmc() {
    if (running) return;
    pushParams();
    pushModel(function() {
        setRunning(true, 'Starting MCMC…');
        setStatus('Running MCMC…', '#fbbf24');
        eel.run_mcmc(invParams())(r => afterInversion(r, 'mcmc'));
    });
}

// ─────────────────────────────────────────────────────────── exports ──
function reportSave(r, what) {
    if (r.success) setStatus('Saved ' + what + ' → ' + r.path, '#34d399');
    else if (r.error !== 'Cancelled') setStatus('⚠️ ' + r.error, '#f87171');
}

function saveDisp()   { eel.save_dispersion()(r => reportSave(r, 'dispersion')); }
function saveModel()  { eel.save_model()(r => reportSave(r, 'model')); }
function saveMcmcCsv(){ eel.save_mcmc()(r => reportSave(r, 'MCMC ensemble')); }
function saveMapSvg() { eel.save_map_svg()(r => reportSave(r, 'FTAN map SVG')); }

function loadDisp() {
    eel.load_dispersion()(function(r) {
        if (!r.success) {
            if (r.error !== 'Cancelled') setStatus('⚠️ ' + r.error, '#f87171');
            return;
        }
        updatePickCount(r.picks);
        refreshMap();
        setStatus('Dispersion curve loaded (' + r.picks.disp.length + ' points).', '#34d399');
    });
}

// ─────────────────────────────────────────────────────────── startup ──
window.addEventListener('DOMContentLoaded', function() {
    layers = defaultLayers();
    pushModel(() => redrawProfile());
});
