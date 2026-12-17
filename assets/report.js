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
  refreshPath(key);
  const figure = figures.get(key) ?? headingFor(key);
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
