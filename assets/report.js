const toc = document.querySelector('nav');
toc.id = 'contents';
const back = document.createElement('a');
back.href = '#contents';
back.className = 'back';
back.textContent = '↑ 目录';
document.body.append(back);
const dialog = document.createElement('dialog');
dialog.innerHTML = '<header><strong></strong><button aria-label="缩小">−</button><button>适应宽度</button><button aria-label="放大">＋</button><button>关闭</button></header><div class="viewer"><img alt=""></div>';
document.body.append(dialog);
const picture = dialog.querySelector('img');
const [less, fit, more, closeView] = dialog.querySelectorAll('button');
function resizeGraph(width) {
  picture.style.width = Math.min(4600, Math.max(220, width)) + 'px';
}
fit.onclick = () => resizeGraph(dialog.querySelector('.viewer').clientWidth - 24);
less.onclick = () => resizeGraph(picture.width / 1.3);
more.onclick = () => resizeGraph(picture.width * 1.3);
closeView.onclick = () => dialog.close();
for (const link of document.querySelectorAll('.zoom')) {
  link.onclick = event => {
    if (event.ctrlKey || event.metaKey || !dialog.showModal) return;
    event.preventDefault();
    picture.src = link.href;
    picture.alt = link.firstElementChild.alt;
    dialog.querySelector('strong').textContent = picture.alt;
    dialog.showModal();
    resizeGraph(link.firstElementChild.naturalWidth);
    dialog.querySelector('.viewer').scrollTo(0,0);
  };
}
// Diagram IDs remain stable when sections are reordered.
const figures = new Map([...document.querySelectorAll('figure[data-graph]')].map(f => [f.dataset.graph, f]));
const headingFor = key => document.getElementById(key);
const numberOf = key => (figures.get(key)?.querySelector('figcaption b') ?? headingFor(key)).textContent.split('　')[0];
const titleOf = key => diagramIndex[key]?.title ?? headingFor(key).textContent.split('　').slice(1).join('　');
const make = (tag, cls, value) => {
  const el = document.createElement(tag);
  el.className = cls;
  if (value) el.textContent = value;
  return el;
};
const callSite = link => [link.scope, link.op].filter(Boolean).join(" / ");
const parents = new Map();
for (const [key] of figures) {
  for (const link of diagramIndex[key].links) {
    if (!figures.has(link.to)) continue;
    if (!parents.has(link.to)) parents.set(link.to, []);
    parents.get(link.to).push({from:key, op:callSite(link), id:link.id, kind:link.kind});
  }
}
function routeFor(key) {
  const stack = history.state?.diagramTrail;
  if (stack?.at(-1)?.to === key) return stack;
  const route = [];
  while (parents.has(key)) {
    const entry = parents.get(key)[0];
    route.unshift({...entry, to:key});
    key = entry.from;
  }
  return route;
}
function navigate(key, trail, node) {
  if (dialog.open) dialog.close();
  history.pushState({diagramTrail:trail}, '', '#'+key);
  const figure = refreshPath(key) ?? figures.get(key) ?? headingFor(key);
  const target = node && figure.querySelector('[data-node="'+node+'"]');
  if (target) {
    target.scrollIntoView({block:'center'});
    target.focus({preventScroll:true});
  } else {
    figure.scrollIntoView({block:'start'});
    figure.focus({preventScroll:true});
  }
}
function jump(key, title, fn) {
  const link = make('a','diagram-jump',title);
  link.href = '#'+key;
  link.onclick = e => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    fn();
  };
  return link;
}
function descend(from, link) {
  if (from === 'vi-editstep' && link.to === 'mask-target-pro') {
    maskViews.get(link.to)?.('phase',link.op);
  }
  navigate(link.to, [...routeFor(from), {from, to:link.to, id:link.id, op:callSite(link), kind:link.kind}]);
}
const detailReturn = make('div','detail-return');
function refreshPath(key) {
  detailReturn.remove();
  if (!figures.has(key)) {
    const route = history.state?.diagramTrail;
    const step = route?.at(-1);
    const heading = headingFor(key);
    if (!heading || step?.to !== key || !figures.has(step.from)) return;
    const up = jump(step.from, '↑ 返回'+numberOf(step.from)+' · '+step.op,
                    ()=>navigate(step.from,route.slice(0,-1),step.id));
    up.classList.add('return-node');
    detailReturn.replaceChildren(up);
    heading.tabIndex = -1;
    // The calling diagram and its mask can now share a subsection.
    const panel = document.querySelector('.fa-panel[data-fa="'+CSS.escape(key)+'"]');
    if (panel && heading.nextElementSibling !== panel) {
      detailReturn.tabIndex = -1;
      panel.before(detailReturn);
      return detailReturn;
    }
    heading.after(detailReturn);
    return;
  }
  const path = figures.get(key).querySelector('.diagram-path');
  const route = routeFor(key);
  path.replaceChildren();
  const info = diagramIndex[key];
  const active = history.state?.diagramTrail?.at(-1)?.to === key;
  const context = active && route.map(step => info.context?.[step.from]).find(Boolean);
  const lastCall = route.at(-1);
  const binding = active && lastCall && diagramIndex[lastCall.from].links.find(
    link => link.id === lastCall.id && link.to === key
  )?.ports;
  const hint = figures.get(key).querySelector('.diagram-binding');
  hint.hidden = !context && !binding;
  hint.textContent = [context, binding && binding.join(' → ')].filter(Boolean).join('　');
  for (const [index, step] of route.entries()) {
    const label = numberOf(step.from)+' '+step.op;
    const up = jump(step.from,label,()=>navigate(step.from,route.slice(0,index),step.id));
    up.title = '返回 '+diagramIndex[step.from].title+' 中的 '+step.op;
    path.append(up,make('span','separator','›'));
  }
  path.append(make('strong','',diagramIndex[key].title));
  const last = route.at(-1);
  if (last) {
    const up = jump(last.from, '↑ 返回调用点', ()=>navigate(last.from,route.slice(0,-1),last.id));
    up.classList.add('return-node');
    path.append(up);
  }
}
function annotate(stage, key) {
  const seen = new Set();
  for (const link of diagramIndex[key].links) {
    if (seen.has(link.id)) continue;
    seen.add(link.id);
    const button = jump(link.to, '', ()=>descend(key,link));
    const [x,y,w,h] = link.box;
    button.className='diagram-node';
    button.dataset.node=link.id;
    button.title=callSite(link)+' · '+link.kind+' → '+numberOf(link.to)+' '+titleOf(link.to);
    button.setAttribute('aria-label',button.title);
    Object.assign(button.style,{left:x+'%',top:y+'%',width:w+'%',height:h+'%'});
    stage.append(button);
  }
}
const enlarged = make('div','diagram-stage');
picture.replaceWith(enlarged);
enlarged.append(picture);
for (const [key,figure] of figures) {
  const info=diagramIndex[key];
  figure.id=key;
  figure.tabIndex=-1;
  const head=make('div','diagram-context');
  head.append(make('div','diagram-path'),make('p','diagram-binding'),make('p','diagram-note',info.note));
  if (!parents.has(key)) head.append(make('p','diagram-note','点击带 ↗ 的节点查看子图、正文或参数表，点击图中空白处放大。'));
  const routes=make('div','diagram-routes');
  const seen=new Set();
  for (const link of info.links) {
    const tag=link.id+link.to;
    if (seen.has(tag)) continue;
    seen.add(tag);
    const label=callSite(link)+' · '+link.kind+' → '+numberOf(link.to);
    const child=jump(link.to,label,()=>descend(key,link));
    child.title=titleOf(link.to);
    routes.append(child);
  }
  if (seen.size) head.append(routes);
  const other=parents.get(key)||[];
  if (other.length>1) {
    const extra=make('details','diagram-parents');
    extra.append(make('summary','', '全部关联位置（'+other.length+'）'));
    for (const item of other) {
      const name=numberOf(item.from)+' '+diagramIndex[item.from].title+' / '+item.op+' · '+item.kind;
      extra.append(jump(item.from,name,()=>navigate(item.from,routeFor(item.from),item.id)));
    }
    head.append(extra);
  }
  figure.querySelector('figcaption').after(head);
  const zoom=figure.querySelector('.zoom');
  const box=make('div','diagram-area');
  const stage=make('div','diagram-stage');
  zoom.replaceWith(box);
  box.append(stage);
  stage.append(zoom);
  annotate(stage,key);
  const open=zoom.onclick;
  zoom.onclick=e=>{
    enlarged.querySelectorAll('a').forEach(a=>a.remove());
    annotate(enlarged,key);
    open(e);
  };
  refreshPath(key);
}
const currentKey=()=>location.hash.slice(1);
function restoreFigure() {
  const key=currentKey();
  refreshPath(key);
}
window.addEventListener('popstate',restoreFigure);
window.addEventListener('hashchange',restoreFigure);
restoreFigure();
if (figures.has(currentKey())) {
  window.addEventListener('load',()=>figures.get(currentKey())?.scrollIntoView(),{once:true});
}

// The same source trace remains readable in Markdown and without JavaScript.
function setupEditingTrace(panel) {
  const rows = Array.from(panel.querySelectorAll('tbody tr'), row =>
    Array.from(row.cells, cell => cell.textContent));
  const choices = make('div', 'edit-choices');
  choices.setAttribute('role', 'group');
  choices.setAttribute('aria-label', '选择 Editing Chunk');
  const view = make('div', 'edit-view');
  view.setAttribute('aria-live', 'polite');
  const summary = make('details', 'edit-summary');
  summary.append(make('summary', '', '查看全部 Chunk 对照表'), panel.querySelector('.scroll'));
  panel.append(choices, view, summary);

  function historyStrip(title, history, current, evicted) {
    const strip = make('div', 'edit-history');
    strip.append(make('b', '', title));
    for (const token of history.split(' ')) {
      const fixed = token === 'C1';
      const label = token + (fixed ? ' 固定' : token === current ? ' 新增' : token === evicted ? ' 待淘汰' : '');
      const style = fixed ? 'fixed' : token === current ? 'new' : token === evicted ? 'drop' : '';
      strip.append(make('span', style, label));
    }
    return strip;
  }
  function showChunk(index) {
    const [chunk, before, length, evicted, after, frames] = rows[index];
    const kh = Number(length) - 2 * 576 - 576 - 128;
    Array.from(choices.children).forEach((btn,i) => btn.setAttribute('aria-pressed', i === index));
    const steps = make('div','steps');
    if (!index) steps.append(make('span','aux','静态 Prefill'));
    steps.append(make('span','','1 → 0.75'), make('span','','0.75 → 0'), make('span','aux','Refiner 0.5 → 0'));
    const phase = ['First Chunk', '首次读取历史'][index] ||
      (index === 6 ? '写满历史' : index === 7 ? '首次淘汰' : index === rows.length-1 ? 'Last Chunk' : 'Subsequent Chunk');
    view.replaceChildren(
      make('strong','',chunk+' · '+phase+'　输出第 '+frames+' 个 Video Frame'),
      steps,
      historyStrip('读入', before, '', evicted),
      historyStrip('写回后', after, chunk, ''),
      make('div','math','目标 Q = 576　·　K（历史 + 目标 + 源 + 参考 + 文本）= '+kh+' + 576 + 576 + 576 + 128 = '+length),
      make('p','','FirstForward 构建 ChunkKVWorkspace [2,'+length+',8,128]。SecondForward 只覆盖目标区间 ['+kh+', '+(kh+576)+')，复用源 Latent Frame、Reference Image、文本和已有历史。')
    );
  }
  rows.forEach(([chunk], index) => {
    const btn = make('button','',chunk);
    btn.type = 'button';
    btn.onclick = () => showChunk(index);
    choices.append(btn);
  });
  showChunk(0);
}
const editTrace = document.getElementById('edit-trace');
if (editTrace) setupEditingTrace(editTrace);

// Each panel follows one attention call. Static details remain usable without JS.
const maskViews = new Map();
for (const panel of document.querySelectorAll('.fa-panel')) {
  const entries = Array.from(panel.querySelectorAll('details'));
  const controls = make('div','fa-controls');
  const status = make('div','fa-status');
  status.setAttribute('aria-live','polite');
  panel.prepend(controls, status);
  let selected = entries[0];
  const selectors = [];
  for (const [field, name] of [['stage','执行阶段'],['phase','前向']]) {
    const values = [...new Set(entries.map(entry => entry.dataset[field]))];
    if (values.length < 2) continue;
    const group = make('div','fa-options');
    group.setAttribute('role','group');
    group.setAttribute('aria-label',name);
    group.append(make('span','',name));
    for (const value of values) {
      const button = make('button','',value);
      button.type = 'button';
      button.onclick = () => select(field, value);
      selectors.push({field, value, button});
      group.append(button);
    }
    controls.append(group);
  }
  function select(field, value) {
    if (field) {
      const matches = entries.filter(entry => entry.dataset[field] === value);
      const other = field === 'stage' ? 'phase' : 'stage';
      selected = matches.find(entry => entry.dataset[other] === selected.dataset[other]) || matches[0] || selected;
    }
    for (const entry of entries) {
      entry.hidden = entry !== selected;
      entry.open = !entry.hidden;
    }
    for (const item of selectors) item.button.setAttribute('aria-pressed',String(selected.dataset[item.field] === item.value));
    status.textContent = selected.querySelector('summary').textContent +
      (selected.querySelector('img') ? '　·　示例 ' + selected.querySelector('img').alt.split('示例 ').pop() : '　·　未调用 FA');
  }
  panel.classList.add('fa-live');
  maskViews.set(panel.dataset.fa,select);
  select();
}
