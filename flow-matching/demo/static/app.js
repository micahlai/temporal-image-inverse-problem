const get = id => document.getElementById(id);
const previews = ['clean', 'measurement', 'reconstructed'];
const progress = get('progress');
const run = get('run');

async function checkSSH() {
  get('check').disabled = true;
  try {
    const status = await fetch('/api/ssh').then(r => r.json());
    get('connection').dataset.ready = status.ready;
    get('connection').textContent = status.ready ? 'SSH connected' : status.connected ? 'SSH connected · setup needed' : 'SSH unavailable';
    get('host').textContent = status.ready ? status.detail : status.host;
    get('host').title = status.detail;
  } catch {
    get('connection').dataset.ready = false;
    get('connection').textContent = 'SSH status unavailable';
  } finally {
    get('check').disabled = false;
  }
}

function showVideo(name, job) {
  const video = get(name);
  if (!video.hidden) return;
  video.src = '/runs/' + job + '/' + name + '.mp4';
  video.hidden = false;
  video.previousElementSibling.hidden = true;
}

function showError(message) {
  get('error').textContent = message;
  get('error').hidden = !message;
}

function psnr(value) {
  return value === 'Infinity' ? '∞ dB' : value.toFixed(2) + ' dB';
}

async function poll(job) {
  run.disabled = true;
  try {
    const response = await fetch('/api/jobs/' + job);
    if (response.status === 404) {
      sessionStorage.removeItem('flowJob');
      get('phase').textContent = 'Ready to run';
      progress.value = 0;
      run.disabled = false;
      return;
    }
    if (!response.ok) throw new Error('Progress request failed.');
    const state = await response.json();
    get('phase').textContent = state.phase;
    get('counter').textContent = state.step ? state.step + ' / ' + state.steps + ' steps' : '';
    if (state.phase === 'Reconstructing' && state.rmse !== null) {
      get('counter').textContent += ' · RMSE ' + state.rmse.toFixed(4);
    }
    if (state.step || state.state !== 'running') progress.value = state.step / state.steps * 100;
    else progress.removeAttribute('value');
    if (state.phase !== 'Preparing synthetic measurement' && state.state !== 'error') {
      for (const name of previews.slice(0, 2)) showVideo(name, job);
    }
    if (state.state === 'running') {
      setTimeout(() => poll(job), 900);
      return;
    }
    run.disabled = false;
    if (state.state === 'error') return showError(state.error);
    showVideo('reconstructed', job);
    get('input-psnr').textContent = psnr(state.metrics.measurement_psnr_db);
    get('output-psnr').textContent = psnr(state.metrics.reconstruction_psnr_db);
    get('rmse').textContent = state.metrics.measurement_rmse.toFixed(5);
    for (const [id, name] of [['video-link', 'reconstructed.mp4'], ['array-link', 'reconstructed.npy'], ['metrics-link', 'metrics.json']]) {
      get(id).href = '/runs/' + job + '/' + name + '?download=1';
    }
    get('downloads').hidden = false;
  } catch {
    get('phase').textContent = 'Reconnecting to local server';
    setTimeout(() => poll(job), 2500);
  }
}

get('experiment').addEventListener('submit', async event => {
  event.preventDefault();
  run.disabled = true;
  showError('');
  progress.removeAttribute('value');
  get('phase').textContent = 'Uploading inputs to local server';
  try {
    const response = await fetch('/api/jobs', {
      method: 'POST', headers: {'X-Flow-Demo': '1'}, body: new FormData(event.target)
    });
    if (response.status === 413) throw new Error('The combined upload limit is 128 MiB.');
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Unable to start reconstruction.');
    for (const name of previews) {
      const video = get(name);
      video.hidden = true;
      video.removeAttribute('src');
      video.load();
      video.previousElementSibling.hidden = false;
    }
    for (const id of ['input-psnr', 'output-psnr', 'rmse']) get(id).textContent = '—';
    get('downloads').hidden = true;
    get('counter').textContent = '';
    sessionStorage.setItem('flowJob', data.id);
    history.replaceState(null, '', '?job=' + data.id);
    poll(data.id);
  } catch (error) {
    run.disabled = false;
    progress.value = 0;
    get('phase').textContent = 'Ready to run';
    showError(error.message);
  }
});
get('check').addEventListener('click', checkSSH);
checkSSH();
setInterval(checkSSH, 30000);
const currentJob = new URLSearchParams(location.search).get('job') || sessionStorage.getItem('flowJob');
if (currentJob) poll(currentJob);

async function refreshActiveJobs() {
  const list = get('active-list');
  try {
    const response = await fetch('/api/jobs/recent', {cache: 'no-store'});
    if (!response.ok) throw new Error();
    const jobs = await response.json();
    const jobRow = job => {
      const row = document.createElement('div');
      const link = document.createElement('a');
      link.href = '?job=' + job.id;
      link.textContent = 'Job ' + job.id.slice(0, 8);
      row.append(link, ' · ' + job.phase + (job.steps ? ' · ' + job.step + '/' + job.steps + ' steps' : ''));
      return row;
    };
    const rows = jobs.filter(job => job.state === "running").map(jobRow);
    const recent = jobs.filter(job => job.state !== "running").map(jobRow);
    get("recent-list").replaceChildren(...(recent.length ? recent : ["No previous jobs"]));
    list.replaceChildren(...(rows.length ? rows : ['No active jobs']));
  } catch {
    list.textContent = 'Job status unavailable';
  } finally {
    setTimeout(refreshActiveJobs, 2000);
  }
}
refreshActiveJobs();

async function refreshWan(unload = false) {
  const button = get('unload');
  button.disabled = true;
  try {
    const options = unload ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'} : {cache: 'no-store'};
    const response = await fetch('/api/wan', options);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Worker unavailable');
    const labels = {ready: 'Loaded · ready for another job', running: 'Loaded · reconstructing', loading: 'Loading Wan', starting: 'Starting job', unloaded: 'Unloaded · loads on next job'};
    get('wan').textContent = labels[data.state] || data.state;
    button.disabled = data.state !== 'ready';
  } catch (error) {
    get('wan').textContent = error.message;
  }
}
get('unload').onclick = () => refreshWan(true);
refreshWan();
setInterval(refreshWan, 15000);
