const slot = document.querySelector('#weights');
const explorer = document.createElement('div');
explorer.className = 'panel inventory';
explorer.innerHTML = `<label>检查点 <select></select></label>
<label>权重名称 <input type="search" placeholder="输入层号、专家号或权重名"></label>
<label><input type="checkbox">合并相同规格</label>
<p aria-live="polite"></p>
<div class="scroll" style="max-height:420px"><table>
<thead><tr><th>权重名称</th><th>存储类型</th><th>物理 Shape</th><th>个数</th><th>单张量大小</th></tr></thead><tbody></tbody></table></div>
<div class="pager"><button type="button">上一页</button> <span></span> <button type="button">下一页</button></div>
<small>名称和物理 Shape 来自 safetensors 文件头。可用 * 匹配数字编号。合并时只统计命中的同规格张量。</small>`;
slot.after(explorer);
const pick = explorer.querySelector('select');
const query = explorer.querySelector('[type=search]');
const grouped = explorer.querySelector('[type=checkbox]');
const [prev, next] = explorer.querySelectorAll('button');
const pageSize = 100;
let page = 0, matches = [];
checkpointGroups.forEach((block, i) => pick.add(new Option(block.name, i)));

function drawPage() {
  const tbody = explorer.querySelector('tbody');
  tbody.replaceChildren();
  for (const [key, dtype, shape, bytes, count] of matches.slice(page*pageSize, (page+1)*pageSize)) {
    const row = tbody.insertRow();
    const size = bytes < 1048576 ? bytes.toLocaleString()+' B' : (bytes/1048576).toFixed(3)+' MiB';
    for (const item of [key, dtype, '['+shape.join(', ')+']', count, size]) row.insertCell().textContent = item;
  }
  const pages = Math.ceil(matches.length / pageSize);
  explorer.querySelector('.pager').hidden = pages <= 1;
  explorer.querySelector('.pager span').textContent = (page+1)+' / '+pages;
  prev.disabled = !page;
  next.disabled = page+1 >= pages;
  explorer.querySelector('.scroll').scrollTop = 0;
}

function showTensors() {
  const block = checkpointGroups[pick.selectedIndex];
  const term = query.value.trim().toLowerCase();
  const pattern = term.includes('*') ? new RegExp(term.split('*')
    .map(part => part.replace(/[.*+?^$()|[\]{}\\]/g, '\\$&')).join('\\d+'), 'i') : null;
  matches = [];
  page = 0;
  let sum = 0, n = 0;
  block.rows.forEach(([key, dtype, shape, bytes], i) => {
    let count = 0;
    for (const ids of block.indices[i] || [[]]) {
      let pos = 0;
      const name = key.replace(/\*/g, () => ids[pos++]);
      if (pattern ? !pattern.test(name) : !name.toLowerCase().includes(term)) continue;
      count++;
      if (!grouped.checked) matches.push([name, dtype, shape, bytes, 1]);
    }
    if (grouped.checked && count) matches.push([key, dtype, shape, bytes, count]);
    sum += bytes * count;
    n += count;
  });
  explorer.querySelector('th').textContent = grouped.checked ? '名称模式' : '权重名称';
  explorer.querySelector('p').textContent = '匹配 '+n+' / '+block.tensors+' 个张量，数据区共 '+sum.toLocaleString()+' 字节。文件总大小含头部 '+block.size.toLocaleString()+' 字节。';
  drawPage();
}
prev.onclick = () => { page--; drawPage(); };
next.onclick = () => { page++; drawPage(); };
query.oninput = pick.onchange = grouped.onchange = showTensors;
showTensors();
