"""Generate the GitHub landing page from the checked-in project catalog."""
from calendar import monthrange
from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
from string import Template
from urllib.parse import quote, unquote, urlsplit
from xml.sax.saxutils import escape
import re


class Meta(HTMLParser):
    def __init__(self):
        super().__init__()
        self.title = ""
        self.desc = ""
        self.guide = ""
        self.anchor = ""
        self.inside = False
        self.ids = set()
        self.links = set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "title":
            self.inside = True
        if tag == "meta" and a.get("name") == "description":
            self.desc = a["content"]
        if tag == "meta" and a.get("name") == "reading-guide":
            self.guide = a["content"]
        if tag == "meta" and a.get("name") == "reading-anchor":
            self.anchor = a["content"]
        if "id" in a:
            assert a["id"] not in self.ids, a["id"]
            self.ids.add(a["id"])
        if a.get("href", "").startswith("#"):
            self.links.add(a["href"][1:])

    def handle_endtag(self, tag):
        if tag == "title":
            self.inside = False

    def handle_data(self, data):
        if self.inside:
            self.title += data


def project(manifest):
    info = manifest["project"]
    for key in ("owner", "name", "branch"):
        if not re.fullmatch(r"[A-Za-z0-9][\w.-]*", info[key], re.ASCII):
            raise ValueError(f"Invalid project {key}")
    return dict(info, repo="https://github.com/{owner}/{name}".format(**info),
                pages="https://{owner}.github.io/{name}".format(**info))


def cell(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing catalog text")
    return escape(" ".join(value.split())).replace("|", r"\|")


def reports(root, pages):
    rows = []
    for path in sorted((root / "reports").glob("*.html")):
        meta = Meta()
        meta.feed(path.read_text("utf8"))
        if meta.anchor and meta.anchor not in meta.ids:
            raise ValueError(f"{path.name}: missing #{meta.anchor}")
        target = f"{pages}/reports/{quote(path.name)}"
        if meta.anchor:
            target += "#" + quote(meta.anchor)
        guide = meta.guide or meta.desc.partition("。")[0]
        rows.append(f"| [{cell(meta.title)}]({target}) | {cell(guide)} |")
    return rows


def catalog(root, data):
    skills = data["skills"]
    base = root / ".agents/skills"
    actual = {f.parent.name for f in base.glob("*/SKILL.md")}
    if actual != set(skills):
        raise ValueError(f"infra.json and skill directories differ: {sorted(actual ^ set(skills))}")
    rows = []
    for key, item in skills.items():
        path = base / key / "SKILL.md"
        parts = re.split("^---$", path.read_text("utf8"), maxsplit=2, flags=re.M)
        if (not re.fullmatch(r"[a-z0-9-]+", key) or len(parts) != 3 or parts[0]
                or f"name: {key}" not in parts[1].splitlines()):
            raise ValueError(f"Invalid SKILL.md name: {key}")
        label = cell(item["title"])
        rows.append(f"| [{label}]({path.relative_to(root).as_posix()}) | "
                    f"{cell(item['example'])} | {cell(item['output'])} |")
    tasks = [f"| {cell(skills[k]['title'])} | {'、'.join(t['times'])} | {cell(t['summary'])} |"
             for k, t in data["schedules"].items()]
    if data["upstreams"].keys() != data["usage"].keys():
        raise ValueError("List the use of each upstream in infra.json")
    deps = []
    for key, url in data["upstreams"].items():
        if not url.startswith("https://") or not urlsplit(url).hostname or re.search(r"[\s()]", url):
            raise ValueError(f"Invalid upstream link: {key}")
        deps.append(f"- [{cell(key)}]({url})　{cell(data['usage'][key])}")
    return dict(skills="\n".join(rows), tasks="\n".join(tasks),
                deps="\n".join(deps), count=len(rows))


def validate_links(root, content, brand, generated):
    for href in re.findall(r'\]\(([^)]+)\)|(?:href|src)="([^"]+)"', content):
        url = href[0] or href[1]
        if url.startswith(brand["pages"] + "/"):
            url = url[len(brand["pages"]) + 1:]
        elif url.startswith("https://"):
            continue
        dest = urlsplit(url)
        path = root / unquote(dest.path)
        if dest.path and (not path.resolve().is_relative_to(root.resolve())
                          or (path not in generated and not path.is_file())):
            raise ValueError(f"Missing README link: {url}")
        if dest.fragment:
            doc = generated.get(path) if dest.path else content
            if doc is None:
                doc = path.read_text("utf8")
            if dest.path.endswith(".html"):
                found = re.search(r"""id=['"]""" + re.escape(unquote(dest.fragment)) + """['"]""", doc)
            else:
                found = unquote(dest.fragment) in {
                    h.lower().replace(" ", "-").replace("、", "") for h in re.findall(r"^#+ (.+)$", doc, re.M)}
            if not found:
                raise ValueError(f"Missing README anchor: {url}")


def update_section(text, name, body):
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) > text.index(end):
        raise ValueError(f"Check {name} markers in docs/operations.md")
    return text.split(start)[0] + start + "\n\n" + body + "\n\n" + end + text.split(end)[1]


def operations(text, brand, deps):
    clone = f"git clone {brand['repo']}.git"
    script = f"-B ./{brand['name']}/tools/infra.py setup"
    commands = f"""**Windows PowerShell**

```powershell
{clone}; if ($LASTEXITCODE -eq 0) {{ python {script} }}
```

**Linux / macOS**

```bash
{clone} && python3 {script}
```"""
    text = update_section(text, "install", commands)
    return update_section(text, "dependencies", deps)


def highlights(changelog):
    """Only the curated table contributes to the homepage, never routine logs."""
    heading = "## 重要更新\n"
    if changelog.count(heading) != 1:
        raise ValueError("Expected one important updates section in CHANGELOG.md")
    section = changelog.split(heading, 1)[1].split("\n## ", 1)[0].strip().splitlines()
    if section[:2] != ["| 日期 | 功能 | 更新内容 |", "|:---|:---|:---|"]:
        raise ValueError("Check important updates table in CHANGELOG.md")
    items = {}
    for line in section[2:]:
        fields = [field.strip() for field in line.split("|")]
        if len(fields) != 5 or fields[0] or fields[-1]:
            raise ValueError(f"Invalid CHANGELOG.md row: {line}")
        _, stamp, name, detail, _ = fields
        try:
            day = date.fromisoformat(stamp)
        except ValueError as exc:
            raise ValueError(f"Invalid CHANGELOG.md date: {stamp}") from exc
        if day.isoformat() != stamp or (day, name) in items:
            raise ValueError(f"Check date or combine entries for {stamp} {name}")
        items[day, name] = f"| {stamp} | {cell(name)} | {cell(detail)} |"
    return sorted(items.items(), key=lambda entry: entry[0][0], reverse=True)


def recent(items, today):
    """Subtract six calendar months, clamping the date to the end of the month."""
    year, month = divmod(today.year * 12 + today.month - 1 - 6, 12)
    month += 1
    cutoff = date(year, month, min(today.day, monthrange(year, month)[1]))
    rows = [row for (day, _), row in items if cutoff <= day <= today][:8]
    if not rows:
        return "近半年暂无重要更新。"
    return "| 日期 | 功能 | 更新内容 |\n|:---|:---|:---|\n" + "\n".join(rows)


def beijing_today():
    return datetime.now(timezone(timedelta(hours=8))).date()


def update_table(root, write, today=None):
    items = highlights((root / "CHANGELOG.md").read_text("utf8"))
    today = today or beijing_today()
    page = root / "README.md"
    previous = page.read_text("utf8") if page.is_file() else ""
    marker = re.search(r"^<!-- updates: (\d{4}-\d{2}-\d{2}) -->$", previous, re.M)
    table = recent(items, today)
    # No date-only churn. A published ZIP must still install after the window rolls.
    if marker:
        day = date.fromisoformat(marker[1])
        old = recent(items, day)
        if (not write and not (root / ".git").exists()) or (day <= today and old == table):
            today, table = day, old
    return f"<!-- updates: {today} -->\n\n{table}"


def sync(root, data, roadmap, write=False):
    brand = project(data)
    cases = reports(root, brand["pages"])
    template = Template((root / "tools/README.template.md").read_text("utf8"))
    entries = catalog(root, data)
    deps = entries.pop("deps")
    home = template.substitute(**brand, **entries, reports="\n".join(cases),
                               updates=update_table(root, write), case_count=len(cases), roadmap=roadmap)
    if re.search(r"assets/masks/|!\[[^\]]*(?:mask|掩码)", home, re.I):
        raise ValueError("Keep mask previews inside the interactive reports")
    cover = Template((root / "tools/cover.template.svg").read_text("utf8")).substitute(**brand)
    targets = {root / "assets/cover.svg": cover, root / "README.md": home}
    guide = root / "docs/operations.md"
    targets[guide] = operations(guide.read_text("utf8"), brand, deps)
    changed = [p for p, s in targets.items() if not p.exists() or p.read_text("utf8") != s]
    validate_links(root, home, brand, targets)
    if changed and not write:
        raise ValueError("Stale " + ", ".join(p.name for p in changed) + ". Run python -B tools/infra.py docs")
    for p in changed:
        p.write_bytes(targets[p].encode())
        print("Updated", p.name)
    print("PASS README", len(data["skills"]), "skills,", len(cases), "reports")
