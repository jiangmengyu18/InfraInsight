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
    picture.parentElement.scrollTo(0,0);
  };
}
