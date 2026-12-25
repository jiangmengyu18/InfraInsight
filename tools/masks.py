"""Generate one logical attention matrix per invocation and switchable report sections."""
from dataclasses import dataclass
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/masks"
COLORS = dict(video="#176ac1", audio="#047961", text="#8451b3", ref="#a25412",
              aux="#52627b", source="#a94161")


@dataclass(frozen=True)
class Group:
    name: str
    count: int
    kind: str = "video"
    frame: int = 0
    branch: str = ""


def tokens(groups):
    return [(group, i) for group in groups for i in range(group.count)]


@dataclass
class Stage:
    name: str
    q: list
    k: list
    nq: str
    nk: str
    note: str
    rule: str = "dense"
    phase: str = ""

    def support(self):
        rows, cols = tokens(self.q), tokens(self.k)
        assert len(set(rows)) == len(rows) and len(set(cols)) == len(cols)
        assert self.rule in ("dense", "prefix", "cfg")
        def visible(q, k):
            if self.rule == "prefix":
                return cols.index(k) <= cols.index(q) or (q[0].branch == k[0].branch == "image")
            if self.rule == "cfg":
                return q[0].branch == k[0].branch
            return True
        return [[visible(q, k) for k in cols] for q in rows]


def joint(name, groups, size, note, rule="dense"):
    return Stage(name, groups, groups, size, size, note, rule)


@dataclass
class Panel:
    anchor: str
    title: str
    graph: str
    query: str
    kv: str
    layout: str
    stages: list
    kh: int = 0

    def shape(self, size, key=False):
        return self.layout.replace("N", str(size)).replace("H", str(self.kh if key else 32))


def matrix(stage):
    grid = stage.support()
    assert grid and all(any(row) for row in grid)
    nr, nc = len(grid), len(grid[0])
    step, left = 17, 182
    top = max(116, 45 + max(len(g.name) for g in stage.k) * 7)
    width, height = max(410, left + nc * step + 75), top + nr * step + 18
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" role="img"><title>{escape(stage.name)} · {nr} × {nc}</title>',
           '<rect width="100%" height="100%" fill="#f7fafe"/>',
           '<g font-family="Arial,sans-serif" font-weight="600">']

    def label(x, y, text, size=12, anchor="middle", color="#163657", rotate=False):
        rot = f' transform="rotate(-66 {x} {y})"' if rotate else ''
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}"{rot} '
                   f'fill="{color}">{escape(str(text))}</text>')

    def line(x, y, dx, dy, color, thick=1):
        out.append(f'<path d="M{x} {y}l{dx} {dy}" stroke="{color}" stroke-width="{thick}"/>')

    label(18, top - 52, "Query ↓    Key →", 14, "start")
    label(18, top - 29, f"Token   {nr} × {nc}", 12, "start", "#486488")
    for i, row in enumerate(grid):
        for j, visible in enumerate(row):
            color = "#2467b7" if visible else "#dfe6ef"
            out.append(f'<rect x="{left+j*step}" y="{top+i*step}" width="16" height="16" rx="2" fill="{color}"/>')
    for horizontal, groups in ((True, stage.k), (False, stage.q)):
        pos = 0
        for g in groups:
            color = COLORS[g.kind]
            length = step * g.count
            center = pos + length / 2
            if horizontal:
                label(left + center + 3, top - 27, g.name, 12, "start", color, True)
                line(left + pos + 1, top - 20, length - 3, 0, color, 3)
            else:
                label(left - 29, top + center + 4, g.name, 12, "end", color)
                line(left - 22, top + pos + 1, 0, length - 3, color, 3)
            for i in range(1, g.count + 1):
                mid = pos + step / 2
                label(left + mid if horizontal else left - 11, top - 5 if horizontal else top + mid + 3,
                      i, 10, color=color)
                pos += step
                if i == g.count or (g.frame and i % g.frame == 0):
                    line(left + (pos if horizontal else 0) - .5, top + (0 if horizontal else pos) - .5,
                         0 if horizontal else step*nc, step*nr if horizontal else 0,
                         "#fff" if i == g.count else "#163657", 3 if i == g.count else 1)
    return "\n".join(out + ["</g></svg>", ""])


def hy():
    text = [Group("Text", 6, "text")]
    ref = [Group("PrefixText", 3, "text"),
           *[Group(x, 1, "aux") for x in ("BOI", "BaseSize", "Ratio", "TimeToken")],
           Group("VAE", 6, "ref", branch="image"), Group("joint_img_sep", 1, "ref", branch="image"),
           Group("ViT", 4, "ref", branch="image"), Group("EOI", 1, "aux"), Group("SuffixText", 3, "text")]
    current = [Group("QueryIDs", 1, "text")]
    yield Panel("mask-ar", "AR · CausalAttention", "hy-ar-layer", "ARNormQ", "ARCache", "[B,N,H,128]", [
        joint("Text Prefill", text, "La", "示例取 6 个文本位置。每行读到自身，当前 K/V 写入 ARCache。", "prefix"),
        joint("Multimodal Prefill", ref, "La", "启用 Prefix LM 时，VAE、joint_img_sep 和 ViT 形成连续双向区间。BOI、EOI 和图像头仍按因果顺序读取。", "prefix"),
        Stage("Decode", current, text + current, 1, "Pa", "紧接 Text Prefill。Pa 包含 6 个历史位置和当前输入，只有最后一个位置发起 Query。", "prefix")], 8)
    keys = [Group("Prefix 1–96", 6, "text"), Group("Prefix 97–128", 2, "text"),
            *[Group(x, 1, "aux") for x in ("TimeToken", "GuidanceToken", "NextTimeToken")],
            Group("ImageTokens", 16, branch="image")]
    stages = []
    for i, (name, cached) in enumerate([("首步 · 无缓存", 0), ("首步 · 部分命中", 96), ("后续步 · 完整命中", 128)]):
        stages.append(Stage(name, keys[i:], keys, 4227-cached, 4227,
                            f"Pkv = {cached}，Pq = {128-cached}。已命中的位置只提供 PrefixKey 和 PrefixValue，"
                            "三个特殊位置保持因果。4096 个 ImageTokens 缩为 16 格，区间内双向可见。", "prefix"))
    yield Panel("mask-dit", "DiT · Attention", "hy-attn", "NormQ", "VisibleKeys / VisibleValues",
                "[B,N,H,128]", stages, 8)


def magi():
    def branch(sign, n):
        return [Group("VideoLatent " + sign, 20, "video", 5, sign),
                Group("AudioLatent " + sign, 5, "audio", branch=sign),
                Group("TextFeatures " + sign, n, "text", branch=sign)]
    pos, neg = branch("CFG+", 4), branch("CFG−", 2)
    image = pos + [Group("FigureToken", 1, "aux"), Group("Reference Image", 5, "ref")]
    yield Panel("mask", "PackedAttention · VarlenAttention", "mg-attn", "RotatedQ", "RotatedK / OrderedV",
                "[N,24,128]", [
        joint("Packed CFG", pos + neg, 29364, "CuSeqLens = [0,14714,29364]，示例边界为 [0,29,56]。两个样本各自归一化。SinkLogits 只参与分母。", "cfg"),
        joint("CFG+ · 分卡", pos, 14714, "正分支按 Video、Audio、Text 排列，有效长度分别为 14336、250、128。"),
        joint("CFG− · 分卡", neg, 14650, "负分支只保留 64 个有效文本位置，移除 Padding。"),
        joint("I2VA · CFG+", image, "S₊", "在正分支文本末尾依次拼接 FigureToken 和 Reference Image 网格，S₊ = 14714 + R。首步至末步共用该规则。")])


def lingbot():
    chunks = [Group(f"Chunk {i}", 6, "video", 2) for i in range(1, 8)]
    stages = []
    for i, name, note in [(1,"First Chunk · C1","没有历史，当前 3 个 Latent Frame 双向可见。"),
                          (2,"Subsequent Chunk · C2","读取 C1 的 CommittedKV，当前 Chunk 内完整可见。"),
                          (6,"满窗口 · C6","18 个 Latent Frame 填满窗口，C1–C3 为 Sink。"),
                          (7,"首次淘汰 · C7","保留 C1–C3，移除 C4，再拼接 C5、C6 和当前 C7。")]:
        keys = chunks[:i] if i <= 6 else chunks[:3] + chunks[4:]
        for phase in ("DMD Probe 1–4", "Clean KV"):
            action = "四次预测共用同一历史，不提交。" if phase.startswith("DMD") else "t = 0 重新计算并提交本 Chunk 的 K/V。"
            stages.append(Stage(name, [chunks[i-1]], keys, 4680, 4680*len(keys), note + action, phase=phase))
    yield Panel("mask", "SelfAttention · Attention", "lb-attn", "RotatedQ", "VisibleKV", "[1,N,40,128]", stages)
    yield Panel("mask-cross", "CrossAttention · Attention", "lb-cross", "QueryHeads", "TextK / TextV",
                "[1,N,40,128]", [
        Stage("First Chunk · 投影", chunks[:1], [Group("TextTokens", 4, "text")], 4680, "T",
              "当前视频 Query 只读 T 个文本位置。冷路径计算并保存每层的 TextK、TextV。"),
        Stage("Subsequent Chunk · 复用", chunks[-1:], [Group("TextTokens", 4, "text")], 4680, "T",
              "以 C7 为例。文本缓存命中后仍执行 Attention，视频历史淘汰不影响文本序列。")])

LOCAL = "[N,8,128]"
TEXT = [Group("CaptionCache", 2, "text")]
REF = [Group("ReferenceKV", 3, "ref")]


def avatar(mini=False):
    prefix = "mini-" if mini else ""
    family = "Avatar Mini" if mini else "Avatar Pro"
    graph = "mini" if mini else "vi-attn"
    video, audio = [], []
    for i, name, action in [
        (0, "PortraitPrefill", "t = 0。肖像与起始音频写入历史，提示词建立 CaptionCache。"),
        (1, "First Chunk · C1", "t = 1、0.953125、0.75。三次预测读取同一肖像历史，暂不提交视频。"),
        (1, "CleanForward", "t = 0。使用最终 BodyLatent 重算视频 KV，连同音频固定为前缀。"),
        (2, "Subsequent Chunk · C2", "末次预测提交 t = 0.75 的 KV，随后更新视频至 t = 0。"),
        (7, "满历史 · C7", "读取固定前缀和 C2–C6。提交 C7 后淘汰 C2。"),
        (8, "首次淘汰后 · C8", "保留肖像、C1 和 C3–C7。视频和音频历史均无 C2。")]:
        history = list(range(min(i, 2))) + list(range(max(2, i-5), i))
        hv = [Group("PastVideoKV · " + (f"C{j}" if j else "Portrait"), 9 if j else 3, "video", 3) for j in history]
        ha = [Group("PastAudioKV · " + (f"C{j}" if j else "Prefill"), 3 if j else 2, "audio") for j in history]
        v = [Group(f"ChunkVideoKV · C{i}" if i else "PortraitLatent", 9 if i else 3, "video", 3)]
        a = [Group(f"ChunkAudioKV · C{i}" if i else "PrefillAudioTokens", 3 if i else 2, "audio")]
        nv, na = (1728, 25) if i else (576, 8)
        video_len = 576 + min(i, 7) * 1728
        audio_len = 8 + min(i, 7) * 25
        base = video_len + (na if mini else audio_len)
        keys = hv + ([] if mini else ha)
        vq = [Group("VideoQuery · " + (f"C{i}" if i else "Portrait"), v[0].count, "video", 3)]
        aq = [Group("RotAudioQ · " + (f"C{i}" if i else "Prefill"), a[0].count, "audio")]
        video.append(Stage(name, vq, keys + v + a + TEXT, nv, f"{base} + T", action))
        if i == 2:
            visual = REF + hv if mini else keys + REF
            video.append(Stage("C2 · Reference Image", vq, visual + v + a + TEXT, nv, f"{base} + R + T",
                               "额外输入一张 Reference Image。ReferenceKV 仅加入视频路径，音频仍按原顺序读取。"))
        if mini and name == "CleanForward":
            continue
        if mini:
            action = "进入本 Chunk 时计算一次音频条件。各次视频预测复用该条件，CleanForward 不再执行音频 FA。" + ("提交后淘汰 C2。" if i == 7 else "")
        audio.append(Stage(name, aq, ha + a + TEXT, na, f"{audio_len} + T", action))
    yield Panel("mask-mini" if mini else "mask", family + " · Video FA", graph,
                "VideoQuery", "VideoContext", LOCAL, video)
    yield Panel("mask-" + prefix + "audio", family + " · Audio FA", graph, "RotAudioQ", "AudioContext", LOCAL, audio)
    yield Panel("mask-" + prefix + "text", family + " · Text FA", graph, "Text Query", "CaptionCache", LOCAL, [
        Stage("CaptionCache 未命中", [Group("Text Query", 2, "text")], TEXT, "T", "T", "非末层仅对有效文本位置做 Self-Attention。提示词变化时重新建立 CaptionCache。"),
        Stage("CaptionCache 命中", [], [], 0, 0, "复用文本 K/V，不再投影文本 Query。视频与音频仍可读取 CaptionCache。")])
    yield Panel("mask-" + prefix + "ref", family + " · Reference FA", graph, "Reference Query", "ReferenceKV",
                LOCAL, [Stage("单张 Reference Image", [Group("Reference Query", 3, "ref")], REF, "R", "R", "参考 Query 只读参考集合。未输入额外 Reference Image 时省略该调用。")])


def editing():
    text, ref = [Group("EditTextKV", 2, "text")], [Group("EditRefKV", 3, "ref")]
    yield Panel("mask-edit", "Editing · Static Prefill · Reference FA", "vi-static", "Reference Query",
                "EditRefKV / EditTextKV", "[N,32,128]", [
        Stage("Static Prefill", [Group("Reference Query", 3, "ref")], ref + text, 576, 704, "Reference Query 读取 EditRefKV 和 EditTextKV。Pro、Mini 均先计算完整 32 头，再按本卡头范围保存。")])
    yield Panel("mask-edit-text", "Editing · Static Prefill · Text FA", "vi-static", "Text Query",
                "EditTextKV", "[N,32,128]", [Stage("Static Prefill", [Group("Text Query", 2, "text")], text, 128, 128, "非末层仅对指令做 Self-Attention。后续复用 EditTextKV。")])
    targets = [[], []]
    sources = []
    for i, label in [(1,"First Chunk · C1"), (2,"Subsequent Chunk · C2"), (8,"满历史 · C8"), (9,"首次淘汰后 · C9")]:
        prior = ([1] if i > 1 else []) + list(range(max(2, i-6), i))
        history = [Group(f"EditHistory · C{j}", 3) for j in prior]
        target = [Group(f"TargetKV · C{i}", 3)]
        source = [Group(f"SourceKV · C{i}", 3, "source")]
        for step in ("FirstForward", "SecondForward"):
            first = step == "FirstForward"
            note = ("t = 1。写入当前 SourceKV 与 TargetKV，暂不提交。" if first else
                    "t = 0.75。复用 SourceKV，更新并提交 TargetKV。" + ("提交后淘汰 C2。" if i == 8 else ""))
            for stages, suffix in zip(targets, (target + source + ref + text, ref + text + target + source)):
                stages.append(Stage(label, [Group(f"Target Query · C{i}", 3)], history + suffix, 576, 1856 + 576*len(prior), note, phase=step))
            if first:
                sources.append(Stage(label, [Group(f"Source Query · C{i}", 3, "source")], source, 576, 576,
                                     "仅当前 SourceFrame 参与 Self-Attention，与 Target 分开归一化。Pro 末层省略此调用。", phase=step))
            else:
                sources.append(Stage(label, [], [], 0, 0, "Source 不再产生 Query。Target FA 仍保留 SourceKV 列。", phase=step))
    for variant, stages in zip(("Pro", "Mini"), targets):
        yield Panel("mask-target-" + variant.lower(), f"Editing {variant} · Target FA",
                    "vi-editstep" if variant == "Pro" else "mini", "Target Query", "ChunkKVWorkspace" if variant == "Pro" else "Target K/V",
                    LOCAL, stages)
    yield Panel("mask-source", "Editing · Source FA", "vi-editstep", "Source Query", "SourceKV", LOCAL, sources)


def refiner():
    stages = []
    for task in ["Avatar", "Editing"]:
        for i in [1, 2]:
            avatar_mode = task == "Avatar"
            seq = [Group("AnchorLatent", 6, "ref")] if avatar_mode or i == 2 else []
            seq += [Group(f"RefVideoAttnIn · C{i}", 18 if avatar_mode else 6, "video", 6)]
            if avatar_mode:
                if i == 2:
                    seq += [Group("RefinerDAC · C1 tail", 2, "audio")]
                seq += [Group(f"RefAudioAttnIn · C{i}", 4, "audio")]
            n = ([9241, 9243] if avatar_mode else [2304, 4608])[i-1]
            note = ("AnchorLatent 取上一 Chunk 末个 Video Frame 的编码。" if i == 2 else
                    "AnchorLatent 来自高分辨率肖像。" if avatar_mode else "First Chunk 没有 AnchorLatent。")
            if avatar_mode:
                note += ("先拼入上一 Chunk 的 2 行 DAC，再拼当前 25 行。" if i == 2 else "视频后拼接 25 行音频。") + "音视频联合归一化。"
            else:
                note += "仅视频参与 Attention。"
            stages.append(joint(task + (" · First Chunk" if i == 1 else " · Subsequent Chunk"), seq, n, note))
    yield Panel("mask-refiner", "Refiner · Joint Attention", "vi-joint", "JointQK · Q", "JointQK · K / JointV",
                "[1,8,N,128]", stages)


def panels():
    yield from hy()
    yield from magi()
    yield from lingbot()
    yield from avatar()
    yield from avatar(True)
    yield from editing()
    yield from refiner()

NAMES = {"hy": "HunyuanImage-3.0", "vi": "Vidu-S3", "mg": "MAGI-2", "lb": "LingBot-World-v2"}


def panel_html(panel, images):
    output = [f'<div class="fa-panel" data-fa="{panel.anchor}">']
    back = "Mini" if panel.graph == "mini" else "架构图"
    for index, stage in enumerate(panel.stages):
        heading = stage.name + (" · " + stage.phase if stage.phase else "")
        output.append(f'<details data-stage="{stage.name}" data-phase="{stage.phase}"' +
                      (' open' if not index else '') + f'><summary>{heading}</summary>')
        if stage.q:
            path = f'{panel.graph}-{panel.anchor}-{index+1}.svg'
            images[path] = matrix(stage)
            assert len(tokens(stage.q)) > 0 and len(tokens(stage.k)) > 0
            output.append(f'<p class="fa-shape"><b>{panel.query}</b> <code>{panel.shape(stage.nq)}</code>　'
                          f'<b>{panel.kv}</b> <code>{panel.shape(stage.nk, True)}</code>（K、V 各自）</p>')
            output.append(f'<p class="fa-seq"><b>Key 顺序</b>　{" → ".join(g.name for g in stage.k)}</p>')
        output.append(f'<p class="fa-note">{stage.note}</p>')
        if stage.q:
            alt = f'{panel.title} · {heading} · 示例 {len(tokens(stage.q))} × {len(tokens(stage.k))}'
            url = "../assets/masks/" + path
            output.append(f'<a class="fa-image" href="{url}"><img src="{url}" alt="{alt}"></a>')
        output.append('</details>')
    output.append(f'<a class="fa-return" href="#{panel.graph}">↑ 返回{back}</a>')
    return "\n".join(output + ['</div>'])


def render(check=False):
    images, reports = {}, {}
    for panel in panels():
        family = panel.graph[:2] if panel.graph != "mini" else "vi"
        path = ROOT / "reports" / (NAMES[family] + ".html")
        if path not in reports:
            reports[path] = path.read_text(encoding="utf8")
        start, end = f"<!-- fa {panel.anchor} -->", "<!-- /fa -->"
        html = reports[path]
        assert html.count(start) == 1, panel.anchor
        a = html.index(start) + len(start)
        b = html.index(end, a)
        reports[path] = html[:a] + "\n" + panel_html(panel, images) + "\n" + html[b:]
    for path, html in reports.items():
        if check:
            assert path.read_text(encoding="utf8") == html, f"Run python tools/masks.py for {path.name}"
        else:
            path.write_bytes(html.encode())
    if not check:
        ASSETS.mkdir(exist_ok=True)
    for name, svg in images.items():
        path = ASSETS / name
        if check:
            assert path.read_text(encoding="utf8") == svg, name
        else:
            path.write_bytes(svg.encode())
    if check:
        assert set(images) == {p.name for p in ASSETS.glob("*.svg")}, "Stale mask SVG"


if __name__ == "__main__":
    render()
