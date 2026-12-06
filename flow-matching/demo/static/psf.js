const get = id => document.getElementById(id);
const form = document.querySelector('form');
const canvas = get('volume');
const slice = get('slice');
let yaw = .65, pitch = .48;
let previousTime = 9;
for (const [key, title, initial] of [['width','Width (px)',21], ['height','Height (px)',15], ['time','Time width (frames)',9]]) {
  const row = document.createElement('div');
  row.className = 'dimension';
  row.innerHTML = '<label for="'+key+'">'+title+'</label><input type="number" required min="1" max="256" id="'+key+'" name="'+key+'" value="'+initial+'"><input type="range" aria-label="'+title+'" min="1" max="256" value="'+initial+'">';
  get('dimensions').append(row);
  const [number, slider] = row.querySelectorAll('input');
  if (key === 'time') number.min = slider.min = '0';
  slider.oninput = () => { number.value = slider.value; };
  number.oninput = () => { if (number.validity.valid) slider.value = number.value; };
}

function drawVolume(shape, w, h, t) {
  const ctx = canvas.getContext('2d');
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  ctx.scale(ratio, ratio);
  const scale = .78 * Math.min(width,height) / Math.hypot(w,h,t);
  const cos = Math.cos, sin = Math.sin;
  function project([x,y,z]) {
    const depth = x*sin(yaw) + y*cos(yaw);
    return [x*cos(yaw)-y*sin(yaw), depth*sin(pitch)-z*cos(pitch), depth*cos(pitch)+z*sin(pitch)];
  }
  ctx.translate(width/2,height/2);
  const faces = [];
  function face(points) {
    const vertices = points.map(project);
    const [a,b,c] = vertices;
    const normal = [(b[1]-a[1])*(c[2]-a[2])-(b[2]-a[2])*(c[1]-a[1]),
      (b[2]-a[2])*(c[0]-a[0])-(b[0]-a[0])*(c[2]-a[2]),
      (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])];
    if (normal[2] <= 0) return;
    const light = (-.35*normal[0]-.65*normal[1]+.65*normal[2])/Math.hypot(...normal);
    faces.push({vertices, light, depth:vertices.reduce((sum,p)=>sum+p[2],0)/vertices.length});
  }
  const segments = shape === 'box' ? 4 : 48;
  const layers = shape === 'sphere' ? 28 : 1;
  function ring(level) {
    const latitude = Math.PI*(level/layers-.5);
    const radius = shape === 'sphere' ? cos(latitude) : 1;
    const z = t*(shape === 'sphere' ? sin(latitude) : 2*level-1)/2;
    return Array.from({length:segments}, (_,i) => {
      if (shape === 'box') return [[w/2,h/2,z],[-w/2,h/2,z],[-w/2,-h/2,z],[w/2,-h/2,z]][i];
      const angle = 2*Math.PI*i/segments;
      return [w*radius*cos(angle)/2,h*radius*sin(angle)/2,z];
    });
  }
  let lower = ring(0);
  if (shape !== 'sphere') face([...lower].reverse());
  for (let layer=1; layer<=layers; layer++) {
    const upper = ring(layer);
    for (let i=0; i<segments; i++) {
      const next = (i+1)%segments;
      face([lower[i],lower[next],upper[next],upper[i]]);
    }
    lower = upper;
  }
  if (shape !== 'sphere') face(lower);
  for (const {vertices,light} of faces.sort((a,b)=>a.depth-b.depth)) {
    ctx.beginPath();
    for (const [x,y] of vertices) ctx.lineTo(x*scale,y*scale);
    ctx.closePath();
    ctx.fillStyle = 'hsl(158 45% '+(46+30*light)+'%)';
    ctx.fill();
    ctx.strokeStyle = shape === 'box' ? '#b4f7d8' : ctx.fillStyle;
    ctx.stroke();
  }
  ctx.translate(58-width/2,height/2-57);
  ctx.font = 'bold 12px system-ui';
  ctx.textAlign = 'center';
  for (const [axis,label,color] of [[[1,0,0],'W','#ffc779'],[[0,1,0],'H','#8edcfa'],[[0,0,1],'T','#b7f5c2']]) {
    const [x,y] = project(axis);
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.beginPath(); ctx.moveTo(0,0); ctx.lineTo(34*x,34*y); ctx.stroke();
    ctx.fillText(label,45*x,45*y+4);
  }
}

function render() {
  get('center').setCustomValidity('');
  if (!form.checkValidity()) return;
  const shape = form.elements.shape.value;
  const [w,h,duration] = ['width','height','time'].map(key => Number(get(key).value));
  const t = Math.max(1, duration);
  const first = Number(get('center').value) - Math.floor(t/2);
  const last = first + t - 1;
  const signed = n => n > 0 ? '+'+n : String(n);
  const range = first === last ? signed(first) : signed(first)+' through '+signed(last);
  const timing = first < 0 ? 'Noncausal' : last === 0 ? 'Current frame only' : 'Causal';
  const error = first < -128 || last > 127 ? 'Keep all lags between −128 and +127.' : '';
  get('center').setCustomValidity(error);
  get('timing').textContent = error || timing + ' · lag ' + range;
  get('timing').style.color = error ? '#942a19' : '';
  form.querySelector('button').disabled = !!error;
  get('size').textContent = w+' × '+h+' × '+t;
  get('description').textContent = {
    box:'Uniform exposure throughout the volume.',
    cylinder:'An elliptical footprint held constant through time.',
    sphere:'An ellipsoid widest at the middle of the exposure.'
  }[shape];
  slice.max = t-1;
  if (t !== previousTime) slice.value = Math.floor(t/2);
  previousTime = t;
  const frame = Number(slice.value);
  get('position').textContent = 'Lag '+signed(first+frame)+' · slice '+(frame+1)+' of '+t;
  const pixels = get('pixels');
  const side = Math.max(w,h);
  pixels.width = pixels.height = side+2;
  const ctx = pixels.getContext('2d');
  ctx.fillStyle = '#85e2b3';
  const depth = shape === 'sphere' ? ((2*frame+1-t)/t)**2 : 0;
  for (let x=0; x<w; x++) {
    for (let y=0; y<h; y++) {
      const radius = ((2*x+1-w)/w)**2 + ((2*y+1-h)/h)**2 + depth;
      if (shape === 'box' || radius <= 1+1e-12) {
        ctx.fillRect(1+Math.floor((side-w)/2)+x,1+Math.floor((side-h)/2)+y,1,1);
      }
    }
  }
  drawVolume(shape,w,h,t);
}
function rotate(dx,dy) {
  yaw += dx;
  pitch = Math.max(-1.5,Math.min(1.5,pitch+dy));
  render();
}
canvas.onpointerdown = e => canvas.setPointerCapture(e.pointerId);
canvas.onpointermove = e => {
  if (canvas.hasPointerCapture(e.pointerId)) rotate(e.movementX*.012,e.movementY*.012);
};
canvas.onkeydown = e => {
  const step = {ArrowLeft:[-.15,0],ArrowRight:[.15,0],ArrowUp:[0,.15],ArrowDown:[0,-.15]}[e.key];
  if (step) { e.preventDefault(); rotate(...step); }
};
get('reset').onclick = () => { yaw=.65; pitch=.48; render(); };
form.oninput = slice.oninput = render;
new ResizeObserver(render).observe(canvas);
render();
