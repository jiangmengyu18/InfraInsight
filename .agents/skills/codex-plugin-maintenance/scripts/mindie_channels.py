"""Keep source observations distinct from native release eligibility."""
import concurrent.futures
import json
import re
import tomllib
import urllib.request
from urllib.error import HTTPError
from core import STATE, run

BASE = "https://gitcode.com/Ascend/MindIE-Agent"
API = "https://api.gitcode.com/api/v5/repos/Ascend/MindIE-Agent/releases"
TAG = r"v?[0-9]+\.[0-9]+\.[0-9]+"


def read(url):
    try:
        with urllib.request.urlopen(url, timeout=12) as response:
            body = response.read(2_000_001)
            if len(body) > 2_000_000:
                return "oversize"
            if url.endswith("/releases/latest") and url.startswith(BASE):
                final = response.geturl()
                match = re.fullmatch(re.escape(BASE) + r"/releases/tag/("+TAG+")", final)
                if match:
                    return {"tag_name": match[1]}
            if body.lstrip().startswith(b"<"):
                return "HTML"
            return json.loads(body)
    except HTTPError as e:
        if e.code == 400 and b"Release not found" in e.read(2048):
            return "release not found"
        return "HTTP "+str(e.code)


def source():
    repo = STATE/"mindie-upstream"
    if not repo.exists():
        run("git","clone","--quiet","--depth","1","--no-checkout",BASE+".git",str(repo))
    def git(*args):
        return run("git","-C",str(repo),*args)
    if git("remote","get-url","origin") != BASE+".git":
        return "unexpected origin"
    git("fetch","--quiet","--no-tags","--depth=1","origin","HEAD")
    commit = git("rev-parse","FETCH_HEAD")
    project = tomllib.loads(git("show",commit+":pyproject.toml"))["project"]
    if project["name"]!="mindie-agent" or not re.fullmatch(TAG,project["version"]):
        return "unknown source metadata"
    return {"version":project["version"],"commit":commit}


def tags():
    refs=run("git","ls-remote","--tags","--refs",BASE+".git")
    return re.findall(r"refs/tags/("+TAG+r")$",refs,re.M)


def collect():
    jobs={"latest":(read,API+"/latest"),"releases":(read,API),
          "page":(read,BASE+"/releases/latest"),"source":(source,),"tags":(tags,)}
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        tasks={k:pool.submit(*job) for k,job in jobs.items()}
        results={}
        for k,t in tasks.items():
            try:
                results[k]=t.result()
            except Exception as exc:
                results[k]=type(exc).__name__
    return results


def fallback(current, probe):
    data=collect()
    result={"installed":current,"source":data["source"],"release":"unconfirmed"}
    if isinstance(data["source"],dict):
        result["source_matches_installed"]=data["source"]["version"]==current
    candidates=set()
    for key in ("latest","releases","page","tags"):
        entries=data[key]
        if isinstance(entries,str):
            result[key]=entries
            continue
        found=set()
        for entry in entries if isinstance(entries,list) else [entries]:
            if key=="tags":
                tag=entry
            elif isinstance(entry,dict) and not (entry.get("draft") or entry.get("prerelease")):
                tag=entry.get("tag_name")
            else:
                continue
            if isinstance(tag,str) and re.fullmatch(TAG,tag):
                found.add(tag)
        candidates.update(found)
        result[key]=len(found)
    def number(v):
        return tuple(map(int,v.lstrip("v").split(".")))
    if not candidates or not re.fullmatch(TAG,current):
        return result,None
    tag=max(candidates,key=lambda t:(number(t),t))
    result["candidate"]=tag
    if number(tag)<number(current):
        return result,None
    url=BASE+"/releases/download/"+tag+"/release-channel.json"
    try:
        check=probe("check",url)
    except Exception:
        return result,None
    if (check.get("ok") is True and not check.get("error") and not check.get("from_cache")
            and check.get("current_version")==current):
        if check.get("update_available") is True and check.get("available_version")==tag.lstrip("v"):
            result["release"]="update available"
            return result,url
        if check.get("update_available") is False and number(tag)==number(current):
            result["release"]="verified at tag"
    return result,None
