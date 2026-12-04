'use strict';
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const colors = ['#b9e688', '#a0bdf6', '#eab587', '#dc9dcc', '#77d5c4', '#e6d57b'];
const state = {data:null, scene:null, target:null, view:'cloud', photo:0, cloud:null, yaw:-.65, pitch:.62, zoom:1, page:'workspace', logId:null, importing:null, busy:false};
const labels = {success:'已成功', completed:'程序已结束', failed:'失败', needs_review:'待检查', interrupted:'已中断', cancelled:'已停止', running:'运行中', unconfirmed:'运行状态未确认', prepared:'候选已生成', prepared_scene_invalid:'场景检查未通过', configuration_rejected:'配置被拒绝', unknown:'未记录状态'};
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const number = value => Number.isFinite(value) ? value.toLocaleString('zh-CN') : '—';
const badge = status => `<span class="badge ${['failed','configuration_rejected','prepared_scene_invalid'].includes(status)?'danger':['needs_review','interrupted','cancelled','unconfirmed'].includes(status)?'warn':status==='success'||status==='completed'?'':'neutral'}">${esc(labels[status] || status)}</span>`;
function toast(message, error=false) {const el=$('#toast');el.textContent=message;el.classList.toggle('error',error);el.hidden=false;clearTimeout(toast.timer);toast.timer=setTimeout(()=>{el.hidden=true;},error?10000:6000);}
async function api(path, data) {
  const options=data===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-Workbench-Token':state.data?.token || ''},body:JSON.stringify(data)};
  const response=await fetch(path,options);const result=await response.json();if(!response.ok)throw Error(result.error || `请求失败 (${response.status})`);return result;
}
function navigate(page) {
  const names={workspace:'场景工作台',scenes:'采集与场景库',experiments:'实验与回放',tasks:'运行任务',guide:'使用指南'};
  if(!names[page])page='workspace';state.page=page;
  $$('.page').forEach(el=>el.hidden=el.id!==`page-${page}`);
  $$('.nav-item').forEach(el=>el.classList.toggle('active',el.dataset.nav===page));
  $('#page-title').textContent=names[page];history.replaceState(null,'',`#${page}`);
  if(page==='workspace')drawCloud();
}
async function refresh() {
  $('#refresh').disabled=true;
  try {
    const data=await api('/api/catalog');state.data=data;
    $('#connection').textContent='本机服务已连接';$('#load-error').hidden=true;
    $('#capture-count').textContent=data.captures.length;
    const old=state.scene?.id;state.scene=data.scenes.find(s=>s.id===old)||data.scenes[0]||null;
    $('#scene-select').innerHTML=data.scenes.map(s=>`<option value="${esc(s.id)}">${esc(shortName(s.name))}</option>`).join('');
    if(state.scene)$('#scene-select').value=state.scene.id;
    $('#scene-select').disabled=!state.scene;
    renderCaptures();renderRuns();renderJobs();renderEnvironments();renderScene();
    if(old!==state.scene?.id || !state.cloud)await loadCloud();
    if(data.warnings.length)toast(`有 ${data.warnings.length} 份记录无法读取；其余记录已载入。可检查服务日志或原始文件。`,true);
  }catch(error){$('#connection').textContent='连接中断，请检查服务';$('#load-error').textContent=`无法读取项目数据：${error.message}`;$('#load-error').hidden=false;toast(error.message,true);}
  finally{$('#refresh').disabled=false;}
}
function shortName(name){return name==='L2_multiview_20261120'?'L2 · 双视角桌面':name;}
function relatedRuns(){return (state.data?.runs||[]).filter(r=>r.scene===state.scene?.id);}
function renderScene() {
  const scene=state.scene;
  if(!scene){$('#object-list').innerHTML='<p class="empty">还没有可读取的重建场景。请先采集、分割并重建。</p>';$('#scene-state').textContent='等待重建';$('#viewport-message').textContent='导入观测并完成重建后，在这里查看点云。';$('#metrics').innerHTML='';$('#scene-runs').innerHTML='<p class="empty">暂无实验记录</p>';updateButtons();return;}
  if(!scene.objects.some(o=>o.name===state.target))state.target=scene.target||scene.objects[0].name;
  $('#scene-state').className=`badge ${scene.checked?'':'warn'}`;
  $('#scene-state').textContent=scene.checked?'已保存初始检查':'初始检查需复核';
  $('#scene-description').textContent=scene.fusion?'多视角实测点云 · 保留观测来源':'实测场景 · 简化碰撞模型';
  $('#object-count').textContent=`${scene.objects.length} 件物品`;
  $('#object-list').innerHTML=scene.objects.map((obj,i)=>`<button class="object-row ${obj.name===state.target?'active':''}" data-target="${esc(obj.name)}" aria-pressed="${obj.name===state.target}"><span class="swatch" data-color="${i}"></span><strong>${esc(obj.name)}</strong><small>${number(obj.points)} 点</small><span class="radio"></span></button>`).join('');
  $$('.swatch').forEach(el=>el.style.background=colors[Number(el.dataset.color)%colors.length]);
  const total=scene.objects.reduce((sum,o)=>sum+(o.points||0),0);
  const successful=relatedRuns().filter(r=>r.status==='success');
  const metrics=[['场景物品',scene.objects.length,'件','从分割记录识别','▦'],['实测输入',total||'—','点','保存的物品点云总数','◇'],['观测视角',scene.photos.length||'—','个',scene.fusion?'按物品检查后选择性融合':'依据可追溯的采集记录','◉'],['已完成实验',successful.length,'次','当前场景 · 含固定方案回放','✓']];
  $('#metrics').innerHTML=metrics.map(([label,value,unit,note,icon])=>`<div class="metric"><span class="metric-label">${label}</span><span class="metric-decoration">${icon}</span><div class="metric-value">${typeof value==='number'?number(value):value}<small>${unit}</small></div><div class="metric-note">${note}</div></div>`).join('');
  $('#scene-runs').innerHTML=runTable(relatedRuns().slice(0,4));
  $('#replay-scope').textContent=scene.replay?'已验证方案：cup → milk → VE。复用已保存候选；与重新自动搜索分开记录。':'此场景暂无固定方案回放。可选择目标生成候选或启动自动搜索。';
  updateButtons();renderView();
}
function updateButtons(){
  const running=!state.data||state.data.jobs.some(j=>j.status==='running')||state.busy;
  $('#run-auto').disabled=running||!state.scene;
  $('#prepare').disabled=running||!state.scene;
  $('#run-replay').disabled=running||!state.scene?.replay;
  $('#observation-ranking').disabled=running||!state.scene?.observation_ranking_supported;
  if(!state.scene?.observation_ranking_supported)$('#observation-ranking').checked=false;
  $('#observation-hint').textContent=state.scene?.observation_ranking_supported?'利用融合观测评价抓取附近的几何可靠性。':'此场景缺少融合配准与观测来源，暂不支持可信度排序。';
  $('#lookahead').disabled=running||!state.scene;
  $$('[data-action],[data-segment]').forEach(el=>el.disabled=running);
}
async function loadCloud(){
  state.cloud=null;drawCloud();
  const scene=state.scene;if(!scene?.has_cloud){renderView();return;}
  if(state.view==='cloud')$('#viewport-message').textContent='正在载入实测点云…';
  try{
    const cloud=await api('/api/cloud?scene='+encodeURIComponent(scene.id));
    if(state.scene?.id!==scene.id)return;
    state.cloud=cloud;
    const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
    cloud.xyz.forEach(p=>p.forEach((v,i)=>{lo[i]=Math.min(lo[i],v);hi[i]=Math.max(hi[i],v);}));
    cloud.center=lo.map((v,i)=>(v+hi[i])/2);cloud.span=Math.max(...hi.map((v,i)=>v-lo[i]),.15);
    renderView();drawCloud();
  }catch(error){if(state.scene?.id===scene.id){$('#viewport-message').textContent=`点云读取失败：${error.message}`;$('#viewport-message').hidden=false;toast(error.message,true);}}
}
function renderView(){
  const scene=state.scene,cloudView=state.view==='cloud';
  $$('.tab').forEach(el=>{const active=el.dataset.view===state.view;el.classList.toggle('active',active);el.setAttribute('aria-selected',String(active));});
  $('#cloud-canvas').hidden=!cloudView;$('#scene-image').hidden=cloudView;
  $('#cloud-controls').hidden=!cloudView;$('#axis-key').hidden=!cloudView;$('#viewer-tag').hidden=!cloudView;
  $('#photo-switch').hidden=true;$('#viewport-message').hidden=true;
  $('#view-meta').textContent=cloudView?'TABLE FRAME · m':state.view==='photo'?'RGB-D OBSERVATION':'SIMULATION REPLAY';
  if(cloudView){
    $('#point-count').textContent=state.cloud?`${number(state.cloud.displayed)} / ${number(state.cloud.total)} 点`:'—';
    $('#view-help').textContent='拖动旋转 · 滚轮缩放 · 支持键盘方向键';
    if(!state.cloud){$('#viewport-message').hidden=false;$('#viewport-message').textContent=scene?.has_cloud?'正在载入实测点云…':'当前场景没有可读取的点云。';}
    drawCloud();return;
  }
  let source=null;
  if(state.view==='photo'){
    const photos=scene?.photos||[];state.photo=Math.min(state.photo,Math.max(0,photos.length-1));source=photos[state.photo]?.url;
    $('#photo-switch').hidden=photos.length<2;
    $('#photo-switch').innerHTML=photos.map((p,i)=>`<button class="dark-button" data-photo="${i}" aria-pressed="${state.photo===i}">${esc(p.name)}</button>`).join('');
    $('#view-help').textContent='真实相机观测 · 保留原始采集文件';$('#point-count').textContent=photos[state.photo]?.name||'—';
  }else{
    const run=relatedRuns().find(r=>r.status==='success'&&r.animation)||relatedRuns().find(r=>r.animation);
    source=run?.animation;$('#view-help').textContent=run?`${run.kind} · ${labels[run.status]||run.status}`:'尚无动画';$('#point-count').textContent=run?.name||'—';
  }
  if(source){$('#scene-image').src=source;}else{$('#scene-image').removeAttribute('src');$('#viewport-message').hidden=false;$('#viewport-message').textContent=state.view==='photo'?'此场景没有可追溯的原始照片。':'当前场景还没有保存的抓取动画。';}
}
function drawCloud(){
  const canvas=$('#cloud-canvas');if(canvas.hidden||state.page!=='workspace')return;
  const rect=canvas.getBoundingClientRect();if(!rect.width)return;
  const dpr=Math.min(window.devicePixelRatio||1,2);canvas.width=rect.width*dpr;canvas.height=rect.height*dpr;
  const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);const w=rect.width,h=rect.height;
  ctx.clearRect(0,0,w,h);
  const cloud=state.cloud;if(!cloud)return;
  const scale=Math.min(w,h)*.87/cloud.span*state.zoom;
  const cy=Math.cos(state.yaw),sy=Math.sin(state.yaw),cp=Math.cos(state.pitch),sp=Math.sin(state.pitch);
  function project(p){const x=p[0]-cloud.center[0],y=p[1]-cloud.center[1],z=p[2]-cloud.center[2];const xx=cy*x-sy*y,yy=sy*x+cy*y;return [w*.5+xx*scale,h*.51+(yy*sp-z*cp)*scale,yy*cp+z*sp];}
  const size=Math.max(.3,cloud.span*1.5),spacing=.05;
  ctx.strokeStyle='#45607155';ctx.lineWidth=.6;
  for(let t=-size;t<=size;t+=spacing){for(const endpoints of [[[t,-size,0],[t,size,0]],[[-size,t,0],[size,t,0]]]){const a=project(endpoints[0]),b=project(endpoints[1]);ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();}}
  const colored=$('#color-mode').checked;
  const visible=cloud.xyz.map((p,i)=>({p:project(p),i})).sort((a,b)=>b.p[2]-a.p[2]);
  const objects=state.scene?.objects||[];
  const selected=objects.find(o=>o.name===state.target)?.label;
  for(const {p,i} of visible){
    if(p[0]<0||p[0]>w||p[1]<0||p[1]>h)continue;
    const label=cloud.labels[i],index=objects.findIndex(o=>o.label===label);
    const rgb=cloud.rgb[i];ctx.fillStyle=colored?colors[Math.max(0,index)%colors.length]:`rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
    ctx.globalAlpha=colored&&label!==selected ? .66:.95;
    const r=label===selected?2.0:1.5;ctx.fillRect(p[0],p[1],r,r);
  }
  ctx.globalAlpha=1;
  // Labels derive from the actual point groups, never from fitted proxy positions.
  for(const [index,obj] of objects.entries()){
    const indices=cloud.labels.flatMap((label,i)=>label===obj.label?[i]:[]);if(!indices.length)continue;
    const mean=[0,0,0];for(const i of indices)cloud.xyz[i].forEach((v,k)=>mean[k]+=v/indices.length);
    mean[2]=Math.max(...indices.map(i=>cloud.xyz[i][2]))+.014;
    const p=project(mean);ctx.font='12px "Segoe UI", sans-serif';const tw=ctx.measureText(obj.name).width;
    ctx.fillStyle='#142631dd';ctx.fillRect(p[0]-tw/2-8,p[1]-15,tw+16,23);ctx.fillStyle=colors[index%colors.length];ctx.fillText(obj.name,p[0]-tw/2,p[1]+1);
  }
}
function renderCaptures(){
  $('#capture-grid').innerHTML=state.data.captures.length?state.data.captures.map(c=>`<article class="capture-card">${c.photo?`<img src="${esc(c.photo)}" alt="${esc(c.name)} 原始采集" loading="lazy">`:''}<div class="capture-info"><h3>${esc(c.name)}</h3><p>${c.frames||'—'} 帧 · 整图有效深度 ${Number.isFinite(c.valid)?(c.valid*100).toFixed(1)+'%':'未记录'}</p><button class="button secondary full" data-segment="${esc(c.id)}">选择物品并分割</button></div></article>`).join(''):'<p class="empty">还没有采集记录。连接相机或导入一个采集目录。</p>';
  $('#scene-library').innerHTML=state.data.scenes.map(s=>`<article class="capture-card">${s.preview?`<img src="${esc(s.preview)}" alt="${esc(s.name)} 点云预览" loading="lazy">`:''}<div class="capture-info"><h3>${esc(shortName(s.name))}</h3><p>${s.objects.length} 件物品 · ${s.fusion?'多视角融合':'单视角重建'}</p><button class="button secondary full" data-scene="${esc(s.id)}">在工作台中打开</button></div></article>`).join('')||'<p class="empty">完成重建后刷新，即可在这里找到新场景。</p>';
}
function runTable(runs){
  if(!runs.length)return '<p class="empty">没有符合条件的实验记录。</p>';
  return `<div class="table-wrap"><table><thead><tr><th>实验</th><th>状态</th><th>已执行动作</th><th>记录</th></tr></thead><tbody>${runs.map(r=>`<tr><td>${esc(r.name)}<small>${esc(r.kind)}</small></td><td>${badge(r.status)}</td><td>${esc(r.steps.map(s=>s.target+(s.task_success?'':'（未完成）')).join(' → ')||'尚无实际动作')}</td><td><button class="text-button" data-run="${esc(r.id)}">查看结果</button></td></tr>`).join('')}</tbody></table></div>`;
}
function renderRuns(){const search=$('#run-search').value.toLowerCase(),filter=$('#run-filter').value;$('#all-runs').innerHTML=runTable((state.data?.runs||[]).filter(r=>r.name.toLowerCase().includes(search)&&(filter==='all'||r.status===filter)));}
function renderJobs(){
  const jobs=state.data?.jobs||[];
  $('#job-indicator').textContent=jobs.some(j=>j.status==='running')?'•':'';
  $('#jobs-list').innerHTML=jobs.length?jobs.map(j=>`<article class="job-card"><div class="job-main"><h3>${esc(j.title)}</h3><p>${esc(j.started.replace('T',' '))} · ${esc(j.message)}</p></div>${badge(j.status)}<button class="text-button" data-log="${j.id}">查看日志</button>${j.output&&j.status!=='running'?`<button class="text-button" data-output="${esc(j.output)}">查看结果</button>`:''}${j.status==='running'?`<button class="button secondary" data-stop="${j.id}">停止任务</button>`:''}</article>`).join(''):'<div class="card empty">这里显示通过工作台启动的任务。历史实验请在「实验与回放」中查看。</div>';
  updateButtons();
}
function renderEnvironments(){
  $('#environment-list').innerHTML=Object.entries(state.data.environments).map(([name,ok])=>`<div class="env-row"><span>${{sim:'仿真环境',vision:'视觉环境',camera:'相机环境'}[name]}</span><span class="badge ${ok?'':'warn'}">${ok?'解释器已找到':'需要安装'}</span></div>`).join('');
}
async function showRun(id){
  let run=state.data.runs.find(r=>r.id===id);
  if(!run){await refresh();run=state.data.runs.find(r=>r.id===id);}
  if(!run){toast('尚未生成完整摘要，请先查看任务日志。',true);return;}
  $('#result-title').textContent=run.name;$('#result-kind').textContent=run.kind;
  const metrics=run.metrics.filter(m=>m.target);
  $('#result-content').innerHTML=`${badge(run.status)}<p class="result-description">${esc(run.kind==='固定方案回放'?'使用已选定的候选和顺序进行连续仿真；不能视为一次新的自动搜索成功。':'动作由本轮自动搜索选择。未完成和被拒绝的尝试均保留在实验记录中。')}</p>${run.animation?`<img class="result-animation" src="${esc(run.animation)}" alt="${esc(run.name)} 连续执行动画">`:'<div class="empty">本次实验没有保存连续执行动画。</div>'}${metrics.length?`<div class="result-metrics table-wrap"><table><thead><tr><th>物品</th><th>最低抬升</th><th>双指接触</th><th>放置平面误差</th></tr></thead><tbody>${metrics.map(m=>`<tr><td>${esc(m.target)}</td><td>${Number.isFinite(m.hold_min_lift_m)?(m.hold_min_lift_m*100).toFixed(2)+' cm':'—'}</td><td>${Number.isFinite(m.dual_contact_fraction)?(m.dual_contact_fraction*100).toFixed(0)+'%':'—'}</td><td>${Number.isFinite(m.placement_xy_error_m)?(m.placement_xy_error_m*1000).toFixed(2)+' mm':'—'}</td></tr>`).join('')}</tbody></table></div>`:''}<div class="result-links">${[['summary','原始摘要'],['observation_ranking','观测排序依据'],['audit','核验记录'],['report','实验报告'],['animation','打开动画']].filter(([key])=>run[key]).map(([key,label])=>`<a href="${esc(run[key])}" target="_blank" rel="noopener">${label}</a>`).join('')}</div><p class="result-description">${run.verified?'已保存通过的记录核验。':'未发现通过的独立核验记录。'} 仿真采用简化碰撞模型与假设物性，不代表真实机械臂成功率。</p>`;
  $('#result-dialog').showModal();
}
async function start(action,extra={}){
  if(state.busy)return;state.busy=true;updateButtons();
  try{const job=await api('/api/jobs',{action,scene:state.scene?.id,target:state.target,count:Number($('#candidate-count').value),observation_ranking:$('#observation-ranking').checked,lookahead:$('#lookahead').checked,...extra});state.logId=job.id;await refresh();navigate('tasks');await readLog();toast(job.message);}
  catch(error){toast(error.message,true);}finally{state.busy=false;updateButtons();}
}
async function readLog(){if(!state.logId)return;try{const data=await api('/api/log?id='+encodeURIComponent(state.logId));$('#job-log').textContent=data.text||'任务刚刚启动，等待程序输出…';const job=state.data?.jobs.find(j=>j.id===state.logId);$('#log-title').textContent=job?job.title+' · 日志':'运行日志';}catch(error){$('#job-log').textContent=error.message;}}
async function poll(){
  try{if(!state.data)return;const {jobs}=await api('/api/jobs');const old=state.data.jobs.map(j=>`${j.id}:${j.status}`).join();const next=jobs.map(j=>`${j.id}:${j.status}`).join();state.data.jobs=jobs;if(old!==next){await refresh();}else if(state.page==='tasks')renderJobs();if(state.page==='tasks')await readLog();$('#connection').textContent='本机服务已连接';}
  catch{$('#connection').textContent='连接中断，请检查服务';}finally{setTimeout(poll,2500);}
}
async function folderSelected(event){
  const chosen=[...event.target.files];event.target.value='';if(!chosen.length)return;
  const allowed=['rgb.png','depth_m.npy','report.json','valid_mask.npy','valid_count.npy'];
  const files=chosen.filter(f=>allowed.includes(f.name)&&f.webkitRelativePath.split('/').length===2);
  if(!['rgb.png','depth_m.npy','report.json'].every(name=>files.some(f=>f.name===name))){toast('请选择直接包含 rgb.png、depth_m.npy、report.json 的采集目录。',true);return;}
  if(files.reduce((sum,f)=>sum+f.size,0)>28*1024*1024){toast('单次导入文件合计不能超过 28 MB。',true);return;}
  state.importing=files;$('#import-name').value=chosen[0].webkitRelativePath.split('/')[0].replace(/[^A-Za-z0-9_-]/g,'_');
  $('#import-description').textContent=`已选择 ${files.length} 个采集文件，将校验图片、深度和相机内参。`;
  $('#import-dialog').showModal();
}
async function importFiles(){
  const button=$('#confirm-import');button.disabled=true;button.textContent='正在校验与导入…';
  try{const entries=await Promise.all(state.importing.map(f=>new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve([f.name,reader.result.split(',')[1]]);reader.onerror=()=>reject(Error('文件读取失败'));reader.readAsDataURL(f);})));const result=await api('/api/import',{name:$('#import-name').value,files:Object.fromEntries(entries)});$('#import-dialog').close();await refresh();toast(result.message);}
  catch(error){toast(error.message,true);}finally{button.disabled=false;button.textContent='校验并导入';}
}
document.addEventListener('click',async event=>{
  const button=event.target.closest('button');if(!button||button.disabled)return;
  if(button.dataset.nav){navigate(button.dataset.nav);return;}
  if(button.dataset.view){state.view=button.dataset.view;renderView();return;}
  if(button.dataset.target){state.target=button.dataset.target;renderScene();drawCloud();return;}
  if(button.dataset.photo){state.photo=Number(button.dataset.photo);renderView();return;}
  if(button.dataset.scene){state.scene=state.data.scenes.find(s=>s.id===button.dataset.scene);$('#scene-select').value=state.scene.id;state.target=null;state.photo=0;renderScene();navigate('workspace');await loadCloud();return;}
  if(button.dataset.segment){await start('segment',{capture:button.dataset.segment});return;}
  if(button.dataset.action){await start(button.dataset.action);return;}
  if(button.dataset.run){await showRun(button.dataset.run);return;}
  if(button.dataset.output){await showRun(button.dataset.output+'/summary.json');return;}
  if(button.dataset.log){state.logId=button.dataset.log;await readLog();return;}
  if(button.dataset.stop){if(!confirm('停止当前任务？已经生成的部分结果会保留，本次任务不会计为完成。'))return;try{await api('/api/stop',{id:button.dataset.stop});await refresh();toast('当前任务已停止。');}catch(error){toast(error.message,true);}}
});
$('#scene-select').addEventListener('change',async event=>{state.scene=state.data.scenes.find(s=>s.id===event.target.value);state.target=null;state.photo=0;renderScene();await loadCloud();});
$('#refresh').addEventListener('click',refresh);
$('#run-auto').addEventListener('click',()=>start('automatic'));
$('#run-replay').addEventListener('click',()=>start('replay'));
$('#prepare').addEventListener('click',()=>start('prepare'));
$('#run-search').addEventListener('input',renderRuns);$('#run-filter').addEventListener('change',renderRuns);
$('#close-result').addEventListener('click',()=>$('#result-dialog').close());
$('#import-button').addEventListener('click',()=>$('#folder-input').click());$('#folder-input').addEventListener('change',folderSelected);
$('#confirm-import').addEventListener('click',importFiles);$('#close-import').addEventListener('click',()=>$('#import-dialog').close());
$('#reset-view').addEventListener('click',()=>{state.yaw=-.65;state.pitch=.62;state.zoom=1;drawCloud();});$('#color-mode').addEventListener('change',drawCloud);
const canvas=$('#cloud-canvas');let drag=null;
canvas.addEventListener('pointerdown',event=>{drag=[event.clientX,event.clientY];canvas.setPointerCapture(event.pointerId);});
canvas.addEventListener('pointermove',event=>{if(!drag)return;state.yaw+=(event.clientX-drag[0])*.008;state.pitch=Math.max(.06,Math.min(1.5,state.pitch+(event.clientY-drag[1])*.008));drag=[event.clientX,event.clientY];drawCloud();});
canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('pointercancel',()=>drag=null);
canvas.addEventListener('wheel',event=>{event.preventDefault();state.zoom=Math.max(.4,Math.min(3,state.zoom*Math.exp(-event.deltaY*.001)));drawCloud();},{passive:false});
canvas.addEventListener('keydown',event=>{const moves={ArrowLeft:()=>state.yaw-=.1,ArrowRight:()=>state.yaw+=.1,ArrowUp:()=>state.pitch=Math.min(1.5,state.pitch+.1),ArrowDown:()=>state.pitch=Math.max(.06,state.pitch-.1),'+':()=>state.zoom=Math.min(3,state.zoom*1.1),'-':()=>state.zoom=Math.max(.4,state.zoom/1.1)};if(moves[event.key]){event.preventDefault();moves[event.key]();drawCloud();}});
new ResizeObserver(drawCloud).observe($('#viewport'));
window.addEventListener('hashchange',()=>navigate(location.hash.slice(1)));
$('#scene-image').addEventListener('error',()=>{$('#viewport-message').hidden=false;$('#viewport-message').textContent='图片文件无法读取，请检查实验记录。';});
navigate(location.hash.slice(1)||'workspace');updateButtons();refresh();setTimeout(poll,2500);
