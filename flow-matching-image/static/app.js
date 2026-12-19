const get = id => document.getElementById(id);
const form = get('settings');
let previewVersion = 0;

function panel(name, url, placeholder) {
  const image = get(name);
  image.hidden = !url;
  if (url) image.src = url;
  else image.removeAttribute('src');
  const empty = get(name + '-empty');
  empty.hidden = Boolean(url);
  empty.textContent = placeholder || '';
}

function clearResult() {
  panel('reconstruction', null, 'Run to reconstruct');
  get('results').hidden = true;
  get('status').textContent = '';
}

async function post(path, data) {
  const response = await fetch(path, {method:'POST', body:data, headers:{'X-FlowDPS':'1'}});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Request failed.');
  return result;
}

async function refreshPreview() {
  const version = ++previewVersion;
  panel('reference', null, 'Loading…');
  panel('measurement', null, 'Loading…');
  try {
    const data = await post('/observation', new FormData(form));
    if (version !== previewVersion) return;
    panel('reference', data.reference);
    panel('measurement', data.measurement);
  } catch (error) {
    if (version !== previewVersion) return;
    panel('reference', null, 'Preview unavailable');
    panel('measurement', null, 'Preview unavailable');
    get('status').textContent = error.message;
  }
}

form.oninput = clearResult;
get('missing').oninput = () => {
  get('percent').value = get('missing').value + '%';
  panel('measurement', null, 'Updating…');
};
get('task').onchange = () => {
  const pooling = get('task').value === 'pooling';
  get('mask-controls').hidden = pooling;
  get('observation-info').textContent = pooling ? '64 × 64 RGB observation. Noise σ = 0.03.' :
    'Hidden pixels appear gray. Observation noise σ = 0.03.';
  refreshPreview();
};
get('image').onchange = refreshPreview;
get('missing').onchange = refreshPreview;
get('prior').onchange = () => {
  get('detail').textContent = get('prior').value === 'sd3' ?
    'Uses the pretrained checkpoint on the server.' : 'Bicubic decoding with an analytic Gaussian flow.';
};
form.onsubmit = async event => {
  event.preventDefault();
  const data = new FormData(form);
  for (const field of form.elements) field.disabled = true;
  panel('reconstruction', null, 'Reconstructing…');
  get('results').hidden = true;
  get('status').textContent = 'Reconstructing image…';
  try {
    const result = await post('/reconstruct', data);
    ++previewVersion;
    for (const name of ['reference','measurement','reconstruction']) panel(name, result[name]);
    const rmse = result.metrics.measurement_rmse;
    get('rmse').textContent = rmse === null ? 'No observed pixels' : rmse.toFixed(5);
    get('psnr').textContent = Number(result.metrics.reference_psnr_db).toFixed(2) + ' dB';
    get('download').href = result.reconstruction;
    get('results').hidden = false;
    get('status').textContent = 'Reconstruction complete.';
  } catch (error) {
    panel('reconstruction', null, 'Run failed');
    get('status').textContent = error.message;
  } finally {
    for (const field of form.elements) field.disabled = false;
  }
};
refreshPreview();
