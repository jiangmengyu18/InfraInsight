const slot = document.querySelector('#weights');
const explorer = document.createElement('div');
explorer.className = 'panel inventory';
explorer.innerHTML = `<h3>权重张量查询</h3>
<label>检查点 <select></select></label>
<label>张量名称 <input type="search" placeholder="例如 qkv、experts、conv"></label>
<p aria-live="polite"></p>
<div class="scroll" style="max-height:420px"><table>
<thead><tr><th>名称模式</th><th>存储类型</th><th>物理 shape</th><th>个数</th><th>单张量大小</th></tr></thead><tbody></tbody></table></div>
<small>星号合并数字层号或专家编号。同名但形状不同的张量分行显示。标量用 [] 表示。</small>`;
slot.after(explorer);
const pick = explorer.querySelector('select');
const query = explorer.querySelector('input');
checkpointGroups.forEach((block, i) => pick.add(new Option(block.name, i)));
function showTensors() {
  const block = checkpointGroups[pick.selectedIndex];
  const result = block.rows.filter(row => row[0].toLowerCase().includes(query.value.trim().toLowerCase()));
  const tbody = explorer.querySelector('tbody');
  tbody.replaceChildren();
  let sum = 0, n = 0;
  for (const [key, dtype, shape, bytes, count] of result) {
    const row = tbody.insertRow();
    const size = bytes < 1048576 ? bytes.toLocaleString()+' B' : (bytes/1048576).toFixed(3)+' MiB';
    for (const item of [key, dtype, '['+shape.join(', ')+']', count, size]) row.insertCell().textContent = item;
    sum += bytes * count;
    n += count;
  }
  explorer.querySelector('p').textContent = '匹配 '+n+' / '+block.tensors+' 个张量，数据区共 '+sum.toLocaleString()+' 字节。文件总大小含头部 '+block.size.toLocaleString()+' 字节。';
  explorer.querySelector('.scroll').scrollTop = 0;
}
query.oninput = pick.onchange = showTensors;
showTensors();
