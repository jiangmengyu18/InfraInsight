"""Generate aligned token grids with one row block per attention call and switchable report sections."""
from dataclasses import dataclass, replace
from html import escape
from pathlib import Path
import re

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
    names: tuple = ()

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
    kh: int | str = 0
    qh: int | str = 32

    def shape(self, size, key=False):
        dims = {"N": str(size), "H": str(self.kh if key else self.qh)}
        return re.sub(r"\b[NH]\b", lambda match: dims[match[0]], self.layout)


# A row block is one actual call. The union is only a view, never a new softmax.
@dataclass
class View:
    stages: list
    keys: list
    note: str

    def grid(self):
        columns = tokens(self.keys)
        assert len(set(columns)) == len(columns)
        rows, cuts = [], []
        for call in self.stages:
            local = tokens(call.k)
            indices = [columns.index(token) for token in local]
            assert indices == sorted(indices), "Conflicting KV order"
            if rows:
                cuts.append(len(rows))
            for row in call.support():
                expanded = [False] * len(columns)
                for j, val in zip(indices, row, strict=True):
                    expanded[j] = val
                rows.append(expanded)
        assert rows and all(map(any, rows)) and all(map(any, zip(*rows)))
        return rows, cuts


def combine(*calls, keys=None, note=None):
    active = [call for call in calls if call.q]
    if keys is None:
        keys = max(active, key=lambda x: len(x.k)).k
    return View(active, keys, note or " ".join(dict.fromkeys(c.note for c in calls)))


SHORT = {
    "PastVideoKV": "Hist V", "PastAudioKV": "Hist A", "ChunkVideoKV": "Video",
    "ChunkAudioKV": "Audio", "VideoQuery": "Video Q", "RotAudioQ": "Audio Q",
    "Reference Query": "Ref Q", "ReferenceKV": "Ref", "CaptionCache": "Text",
    "EditHistory": "Hist", "TargetKV": "Target", "SourceKV": "Source",
    "EditTextKV": "Text", "EditRefKV": "Ref", "Target Query": "Target Q",
    "Source Query": "Source Q", "PortraitLatent": "Portrait", "PrefillAudioTokens": "Audio",
    "RefVideoAttnIn": "Video", "RefAudioAttnIn": "Audio", "RefinerDAC": "DAC",
    "AnchorLatent": "Anchor", "joint_img_sep": "Sep", "GuidanceToken": "Guide",
    "NextTimeToken": "Next t", "TimeToken": "Time", "Text Query": "Text Q",
}


def short(group):
    base, _, owner = group.name.partition(" · ")
    return " ".join(filter(None, (SHORT.get(base, base), owner)))


def matrix(view):
    grid, cuts = view.grid()
    nr, nc = len(grid), len(grid[0])
    step, left = 17, 184
    queries = [g for call in view.stages for g in call.q]
    # Stagger horizontal labels on narrow key groups without padding the sequence.
    tracks, labels, pos = [], [], 0
    for g in view.keys:
        center = left + (pos + g.count / 2) * step
        span = 4 * len(short(g)) + 5
        lane = next((i for i, end in enumerate(tracks) if center - span >= end), len(tracks))
        if lane == len(tracks):
            tracks.append(0)
        tracks[lane] = center + span
        labels.append((center, lane, g))
        pos += g.count
    top = 58 + len(tracks)*22
    width, height = max(410, left + nc*step + 24, max(tracks)+8), top + nr*step + 18
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" role="img"><title>{escape(view.stages[0].name)} · {nr} × {nc}</title>',
           '<rect width="100%" height="100%" fill="#f7fafe"/>',
           '<g font-family="Arial,sans-serif" font-weight="600">']

    def label(x, y, text, size=12, anchor="middle", color="#163657"):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'fill="{color}">{escape(str(text))}</text>')

    def line(x, y, dx, dy, color, thick=1, dash=""):
        pattern = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<path d="M{x} {y}l{dx} {dy}" stroke="{color}" stroke-width="{thick}"{pattern}/>')

    label(15, top-47, "Query ↓   Key →", 13, "start")
    label(15, top-24, f"{len(view.stages)} FA   /   {nr} × {nc}", 12, "start", "#47627c")
    for center, lane, g in labels:
        line(center, top-21, 0, -9-lane*22, COLORS[g.kind])
    for center, lane, g in labels:
        y = top-35-lane*22
        w = len(short(g))*8 + 4
        out.append(f'<rect x="{center-w/2}" y="{y-12}" width="{w}" height="16" fill="#f7fafe"/>')
        label(center, y, short(g), 12, color=COLORS[g.kind])
    palette = [COLORS[group.kind] for group, _ in tokens(view.keys)]
    for i, row in enumerate(grid):
        for j, visible in enumerate(row):
            color = palette[j] if visible else "#dfe6ef"
            out.append(f'<rect x="{left+j*step}" y="{top+i*step}" width="16" height="16" rx="2" fill="{color}"/>')
    for horizontal, groups in ((True, view.keys), (False, queries)):
        pos = 0
        for g in groups:
            color = COLORS[g.kind]
            length = step*g.count
            if horizontal:
                line(left+pos+1, top-20, length-3, 0, color, 3)
            else:
                label(left-29, top+pos+length/2+4, short(g), 12, "end", color)
                line(left-22, top+pos+1, 0, length-3, color, 3)
            for i in range(1, g.count+1):
                mid = pos + step/2
                label(left+mid if horizontal else left-11, top-5 if horizontal else top+mid+3,
                      i, 10, color=color)
                pos += step
                if i == g.count or (g.frame and i % g.frame == 0):
                    line(left+(pos if horizontal else 0)-.5, top+(0 if horizontal else pos)-.5,
                         0 if horizontal else step*nc, step*nr if horizontal else 0,
                         "#fff" if i == g.count else "#163657", 3 if i == g.count else 1)
    if cuts:
        for i, (start, end) in enumerate(zip([0]+cuts, cuts+[nr]), 1):
            label(12, top+(start+end)*step/2+4, f"FA {i}", 11, "start")
        for cut in cuts:
            y = top + cut*step - .5
            line(8, y, left+nc*step-8, 0, "#fff", 4)
            line(8, y, left+nc*step-8, 0, "#172f50", 2, "6 4")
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
    # 2 s, 540p, 25 fps: 13 video latents, 87 audio rows and 128 prompt rows.
    video = [Group("VideoInput", 26, "video", 2)]
    fixed = [Group("FirstLatent", 2, "source"), Group("VideoInput", 24, "video", 2)]
    tail = [Group("AudioState", 4, "audio"), Group("TextFeatures", 5, "text")]
    ra = [Group("RefAudio", 4, "source")]
    ri = [Group("RefImageRows", 3, "ref")]
    rv = [Group("RefVideoRows", 7, "aux")]
    def dense(label, groups, size, note):
        return combine(joint(label, groups, size, note))
    views = [
        dense("T2V", video+tail, 23511, "13 × 1792 个 Video token、87 个 Audio token 和 128 个 Text token 共享一次双向 Attention。"),
        dense("I2V", fixed+tail, 23511, "FirstLatent 占用最前面的 1792 行，Timestep 固定为 0。其 Query 与 Key 均保留。"),
        dense("R2V · 图像", video+tail+ri, "23511+Ri", "RefImage 追加在文本之后，Ri 是参考网格面积。目标视频的首帧仍由噪声初始化。"),
        dense("R2V · 带音轨视频", video+tail+ra+rv, "23511+Ra+Rv", "音轨先于视频网格进入序列，二者使用同一参考组的时间原点。"),
        dense("R2V · 混合参考", video+tail+ra+ri+rv, "23511+R", "R = Ra + Ri + Rv。参考条件保持在零时刻，仍与目标序列双向可见。"),
    ]
    # Align the four video calls and the one global suffix call on a common Key axis.
    blocks = [Group(f"Video B{i+1}", n*2, "video", 2) for i,n in enumerate((4,4,4,1))]
    sizes = [7168,7168,7168,1792]
    calls = []
    for i, group in enumerate(blocks):
        span = slice(max(0,i-1),i+2)
        calls.append(Stage("T2V · 局部窗口", [group], blocks[span]+tail, sizes[i], sum(sizes[span])+215,
                           "", names=(group.name+" Q", "Visible K/V")))
    calls.append(Stage("T2V · 局部窗口", tail, blocks+tail, 215, 23511, "",
                       names=("Audio + Text Q", "Visible K/V")))
    views.append(combine(*calls, keys=blocks+tail, note="仅示例配置 magi2_sparse_window = 7168。四个视频块各自读取左右最多 7168 行及完整后缀。音频和文本一起读取全序列。"))
    yield Panel("mask", "Attention · 音视频联合序列", "mg-attn", "RotatedQ", "RotatedK / OrderedV",
                "[N,H,128]", views, 8, 64)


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
    video_views, condition_views = [], []
    for v in video:
        first = v.name == "PortraitPrefill"
        ref = "Reference Image" in v.name
        if mini:
            video_views.append(combine(v))
        if mini and v.name == "CleanForward":
            continue
        a = next(x for x in audio if x.name == ("Subsequent Chunk · C2" if ref else v.name))
        aq = replace(a, names=("RotAudioQ", "AudioContext"))
        text = Stage(v.name, [Group("Text Query", 2, "text")], TEXT, "T", "T",
                     "文本缓存未命中，非末层计算文本 Query。", names=("Text Query", "CaptionCache"))
        rq = Stage(v.name, [Group("Reference Query", 3, "ref")], REF, "R", "R",
                   "一张 Reference Image，构建 ReferenceKV。", names=("Reference Query", "ReferenceKV"))
        if mini:
            # Mini computes conditions before the denoising loop, not inside its video FA.
            calls = ([text] if first else []) + [replace(aq, name=v.name)] + ([rq] if ref else [])
            condition_views.append(combine(*calls, keys=aq.k + (REF if ref else [])))
        else:
            calls = ([rq] if ref else []) + [v, aq] + ([text] if first else [])
            video_views.append(combine(*calls))
        if v.name == "Subsequent Chunk · C2":
            miss = "C2 · 更新提示词"
            if mini:
                condition_views.append(combine(replace(text, name=miss), aq))
            else:
                video_views.append(combine(replace(v, name=miss), aq, text))
    yield Panel("mask-mini" if mini else "mask", family + (" · Video FA" if mini else " · Attention"),
                graph, "VideoQuery", "VideoContext", LOCAL, video_views)
    if mini:
        yield Panel("mask-mini-audio", "Avatar Mini · Conditions", graph, "RotAudioQ", "AudioContext",
                    LOCAL, condition_views)


def editing():
    text, ref = [Group("EditTextKV", 2, "text")], [Group("EditRefKV", 3, "ref")]
    reference = Stage("Static Prefill", [Group("Reference Query", 3, "ref")], ref + text, 576, 704,
                      "Pro 和 Mini 的非末层均以 32 头计算，按头分片保存 KV。Pro 末层仅保存 KV，不执行这两次 FA。")
    caption = Stage("Static Prefill", [Group("Text Query", 2, "text")], text, 128, 128,
                    "非末层的文本只读指令。", names=("Text Query", "EditTextKV"))
    yield Panel("mask-edit", "Editing · Static Prefill", "vi-static", "Reference Query",
                "EditRefKV / EditTextKV", "[N,32,128]", [
                    combine(reference, caption),
                    combine(replace(reference, name="Mini · Block 23",
                                    note="Mini 末层仅 Reference Query 执行 FA，仍读取 EditRefKV 和 EditTextKV。"))])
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
        yield Panel("mask-target-" + variant.lower(), f"Editing {variant} · Target 与 Source",
                    "vi-editstep" if variant == "Pro" else "mini", "Target Query", "ChunkKVWorkspace" if variant == "Pro" else "Target K/V",
                    LOCAL, [combine(t, replace(src, names=("Source Query", "SourceKV")))
                            for t, src in zip(stages, sources, strict=True)])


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


def minicpmo():
    # Illustrative sequence groups, in append order. Head counts come from the checkpoint.
    a1 = [Group("Mel U1", 8, "audio")]
    a2 = [Group("Mel U2", 8, "ref")]
    yield Panel("audio-mask", "Audio Encoder · SDPA", "cp-audio", "AudioQ", "AudioK / AudioV",
                "[1,Ha,N,da]", [
        joint("First Unit", a1, "Qa", "单请求路径，音频历史为空。每个当前 Query 都能读取整个当前块。"),
        Stage("Next Unit", a2, a1+a2, "Qa", "Pa+Qa", "沿用上一块的 K/V。这里用等长示例表示两组卷积后的位置。"),
        joint("Cache Reset", a2, "Qa", "达到音频位置表上限后清空旧 K/V，本次仅保留当前块。")])
    prefix = [Group("Prompt", 5, "text")]
    def unit(i):
        return [Group("Unit "+i, 1, "aux"), Group("Video "+i, 12, "video"),
                Group("Audio "+i, 5, "audio"), Group("SpokenStart "+i, 1, "aux")]
    one = prefix + unit("U1")
    prev = one + [Group("Reply U1", 3, "source")]
    two = unit("U2")
    step = [Group("Decode", 1, "text")]
    yield Panel("mask", "Thinker · Full Attention", "cp-attn", "RotQ", "VisibleKey / VisibleValue",
                "[N,H,d]", [
        joint("First Prefill", one, "S1", "仅展示一次冷启动追加。Prompt 后按 Unit、Video、Audio、SpokenStart 排列。各模态边界并入对应组。", "prefix"),
        Stage("Append U2", two, prev+two, "S2", "T+S2", "U1 及已写入的回答构成历史 T。U2 的图像位置即使共享时间坐标，仍遵循因果顺序。", "prefix"),
        Stage("Decode U2", step, prev+two+step, 1, "T+S2+1", "本次只查询一个位置。Key 包括已写入的历史、U2 输入和本次 Decode 位置。", "prefix")], "Hk", "Hq")
    cond = [Group("SpeechRows", 4, "text"),Group("AudioBOS", 1, "aux")]
    codes = [Group("Codes", 6, "audio")]
    new = [Group("NextCode", 1, "ref")]
    tail = [Group("NewSpeech", 3, "text"),Group("TextEOS", 1, "source"),Group("NewBOS", 1, "aux")]
    yield Panel("talk-mask", "Talker · Llama", "cp-talker", "TalkerQ", "TalkerK / TalkerV",
                "[N,H,dt]", [
        joint("Condition Prefill", cond, 5, "本轮初始条件示例。4 行文本与语义向量相加，再追加 AudioBOS。", "prefix"),
        Stage("Code Decode", new, cond+codes+new, 1, 12, "6 个 Code 已进入历史，当前输入第 7 个 Code，用最后一行预测下一项。", "prefix"),
        Stage("Close Text", tail, cond+codes+tail, 5, 16, "独立例子。沿用 5 行初始条件与 6 个已写入 Code，本次追加 3 行文本、TextEOS 和 AudioBOS。假定未发生窗口重建。", "prefix")], "Htk", "Htq")


def panels():
    yield from minicpmo()
    yield from hy()
    yield from magi()
    yield from lingbot()
    yield from avatar()
    yield from avatar(True)
    yield from editing()
    yield from refiner()

NAMES = {"cp": "MiniCPM-o-5.5", "hy": "HunyuanImage-3.0", "vi": "Vidu-S3", "mg": "MAGI-2", "lb": "LingBot-World-v2"}


def views(panel):
    if isinstance(panel.stages[0], View):
        return panel.stages
    return [combine(stage) for stage in panel.stages]


def panel_html(panel, images):
    output = [f'<div class="fa-panel" data-fa="{panel.anchor}">']
    back = "Mini" if panel.graph == "mini" else "架构图"
    for index, view in enumerate(views(panel)):
        stage = view.stages[0]
        assert all(call.phase == stage.phase for call in view.stages), "Different forward phases"
        heading = stage.name + (" · " + stage.phase if stage.phase else "")
        output.append(f'<details data-stage="{stage.name}" data-phase="{stage.phase}"' +
                      (' open' if not index else '') + f'><summary>{heading}</summary>')
        path = f'{panel.graph}-{panel.anchor}-{index+1}.svg'
        images[path] = matrix(view)
        multi = len(view.stages) > 1
        for j, call in enumerate(view.stages, 1):
            query, kv = call.names or (panel.query, panel.kv)
            tag = f"FA {j}　" if multi else ""
            output.append(f'<p class="fa-shape"><b>{tag}{query}</b> <code>{panel.shape(call.nq)}</code>　'
                          f'<b>{kv}</b> <code>{panel.shape(call.nk, True)}</code>（K、V 各自）</p>')
            output.append(f'<p class="fa-seq"><b>Key 顺序</b>　{" → ".join(g.name for g in call.k)}</p>')
        output.append(f'<p class="fa-note">{view.note}</p>')
        if multi:
            output.append('<p class="fa-key">虚线划分独立 FA，各自执行 Softmax。灰格表示该调用未读取对应 Key。</p>')
        nr, nc = sum(len(tokens(c.q)) for c in view.stages), len(tokens(view.keys))
        alt = f'{panel.title} · {heading} · 示例 {nr} × {nc}'
        url = "../assets/masks/" + path
        output.append(f'<a class="fa-image" href="{url}"><img src="{url}" alt="{alt}"></a>')
        aliases = {SHORT[name]: name for g in view.keys + [g for c in view.stages for g in c.q]
                   if (name := g.name.partition(" · ")[0]) in SHORT}
        if aliases:
            output.append('<p class="fa-alias">' + '　·　'.join(f'<b>{k}</b> = {v}' for k, v in aliases.items()) + '</p>')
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
