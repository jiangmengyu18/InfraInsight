import json, sys, tempfile, unittest, zipfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import bootstrap as b, core, rules, delta, package, rollback, efficiency
import mindie_channels as channels

class Tests(unittest.TestCase):
    def test_sync_guards(self):
        import sync
        with tempfile.TemporaryDirectory() as tmp, patch.object(sync,"ROOT",Path(tmp)):
            with self.assertRaises(SystemExit):
                sync.sync("pull")
            (Path(tmp)/".git").mkdir()
            def fake(*args):
                return {"branch":"main","config":"secondary","remote":"https://github.com/example/demo.git","status":" M README.md"}.get(args[0],"")
            with patch.object(sync,"git",side_effect=fake):
                with self.assertRaisesRegex(SystemExit,"pull only"):
                    sync.sync("publish")
                with self.assertRaisesRegex(SystemExit,"local changes"):
                    sync.sync("pull")
    def test_suite_guards(self):
        import sync
        with tempfile.TemporaryDirectory() as tmp, patch.object(sync,"ROOT",Path(tmp)), patch.object(sync,"SUITE",True):
            (Path(tmp)/".git").mkdir()
            def fake(*args):
                if args[0]=="rev-parse":
                    return Path(tmp).as_posix()
                if args[0]=="diff":
                    return "reports/test.html"
                return {"branch":"main","config":"primary","remote":"https://invalid.example/project"}.get(args[0],"")
            with patch.object(sync,"git",side_effect=fake):
                with self.assertRaisesRegex(SystemExit,"unrelated"):
                    sync.sync("publish")
                with self.assertRaisesRegex(SystemExit,"GitHub"):
                    sync.sync("pull")

    def test_no_forced_merge(self):
        import sync, subprocess
        calls=[]
        def fake(*args):
            calls.append(args)
            if args[0]=="merge":
                raise subprocess.CalledProcessError(1,"merge")
            return {"branch":"main","remote":"https://github.com/example/demo.git","ls-remote":"abc refs/heads/main"}.get(args[0],"")
        with tempfile.TemporaryDirectory() as tmp, patch.object(sync,"ROOT",Path(tmp)), patch.object(sync,"git",side_effect=fake):
            (Path(tmp)/".git").mkdir()
            with self.assertRaises(subprocess.CalledProcessError):
                sync.sync("pull")
            self.assertEqual(calls[-1],("merge","--ff-only","FETCH_HEAD"))

    def test_package_rejects_tokens(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(package,"FILES",["SKILL.md"]):
            root=Path(tmp)/"test"
            root.mkdir()
            (root/"SKILL.md").write_text("ghp_"+"x"*32)
            with self.assertRaisesRegex(ValueError,"private data"):
                package.package(tmp,root)

    def test_no_release(self):
        data=dict(source={"version":"0.3.0"},page="HTML",latest="release not found",
                  releases=[{"tag_name":"v0.4.0","prerelease":True}],tags=["../bad"])
        with patch.object(channels,"collect",return_value=data),patch.object(b,"native") as probe:
            result,url=channels.fallback("0.2.0",probe)
            self.assertIsNone(url)
            self.assertEqual(result["release"],"unconfirmed")
            probe.assert_not_called()

    def test_backup_channel(self):
        data=dict(source="offline",page="HTML",latest="HTTP 400",
                  releases=[{"tag_name":"v0.10.0"}],tags=["v0.9.0"])
        valid=dict(ok=True,current_version="0.2.0",available_version="0.10.0",update_available=True)
        old=dict(active_slot_id="a",active_disk_version="0.2.0")
        new=dict(active_slot_id="b",active_disk_version="0.10.0")
        with patch.object(channels,"collect",return_value=data),patch.object(b,"STATE",self.state),patch.object(b,"backup"),patch.object(b,"status",side_effect=[old,new]),patch.object(b,"smoke",side_effect=["0.2.0","0.10.0"]),patch.object(b,"native",side_effect=[RuntimeError(),valid,{}]) as native:
            self.assertEqual(b.upgrade_mindie(True)[1],"0.10.0")
            url=channels.BASE+"/releases/download/v0.10.0/release-channel.json"
            self.assertEqual(native.call_args_list[1].args,("check",url))
            native.assert_called_with("apply",url)
        with patch.object(channels,"collect",return_value=data):
            for invalid in (dict(valid,from_cache=True),dict(valid,available_version="0.8.0"),dict(valid,ok=False)):
                self.assertIsNone(channels.fallback("0.2.0",lambda *_:invalid)[1])

    def test_token_efficiency_context(self):
        for msg in ("Token 布局", "tokenizer", "每个 token 的维度", "Token 数量", "减少 Token 维度", "节Token", "省 tokenizer"):
            self.assertNotIn("efficiency", delta.signals(msg))
        for msg in ("节省 Token", "减少token", "token 用量", "TOKEN budget", "save tokens", "重复读取"):
            self.assertIn("efficiency", delta.signals(msg))

    def test_wrapper_categories(self):
        self.assertEqual(delta.category("exec",{"input":"await tools.exec_command({})"}),"wrapper_exec_command")
        self.assertEqual(delta.category("functions.exec",{"input":"tools.web__run({}); tools.exec_command({})"}),"mixed_wrapper")
        self.assertEqual(delta.category("exec",{"input":"text('mindie')"}),"wrapper")
        self.assertEqual(delta.category("kb_query",{"namespace":"mcp__mindie_agent"}),"mindie")
        self.assertEqual(delta.category("unrecognized",{}),"other")

    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        # Match core.ROOT when a system temp path is a short name or symlink.
        self.h=Path(temp.name).resolve()
        self.state=self.h/"state"

    def test_incremental_review(self):
        import sqlite3
        folder=self.h/"sessions"
        folder.mkdir()
        log=folder/"manager.jsonl"
        def record(kind,category="response_item",**data):
            return json.dumps(dict(type=category,payload=dict(type=kind,**data)))+"\n"
        def trigger(name):
            return record("task_started","event_msg",turn_attribution={"turn_trigger":name})
        def user(text):
            return record("message",role="user",content=[{"text":text}])
        call=record("function_call",name="mindie")
        failure=record("function_call_output",output="Error: fake")
        core.save(self.state/"offsets.json",{})
        log.write_text(user("historical"))
        (folder/"extra_segment.jsonl").write_text(record("meta","session_meta",id="manager")+user("duplicate history"))
        self.assertEqual(delta.baseline_manager("manager",self.h,self.state),2)
        self.assertEqual(delta.baseline_manager("manager",self.h,self.state),0)
        with log.open("a") as stream:
            stream.write(trigger("automation_heartbeat_scheduled")+user("heartbeat")+call)
        efficiency.start("manager",self.h,self.state)
        self.assertEqual(efficiency.finish(self.state)["current"]["review_count"],0)
        with log.open("a") as stream:
            stream.write(call+trigger("composer")+user("# AGENTS.md instructions for example")+user("wrong result token=hidden")+call)
            stream.write(record("message",role="assistant",phase="final_answer",content=[{"text":"fixed locally"}]))
        (folder/"child.jsonl").write_text(record("meta","session_meta",source={"subagent":{}})+user("nested")+call+failure)
        (folder/"archived.jsonl").write_text(user("archived"))
        with sqlite3.connect(self.h/"state_5.sqlite") as conn:
            conn.execute("CREATE TABLE threads(id TEXT, archived INTEGER)")
            conn.execute("INSERT INTO threads VALUES('archived',1)")
        conn.close()
        summary=efficiency.start("manager",self.h,self.state)
        self.assertEqual(summary["events"],{"calls.mindie":1,"user_events":1,"child_anomalies":1})
        self.assertEqual(summary["flagged"],1)
        page=efficiency.review_page(home=self.h,state=self.state)["untrusted_local_excerpts"]
        self.assertEqual(page[0]["request"],"wrong result [private]")
        self.assertNotIn("outcome",page[0])
        full=efficiency.review_page(context=1,home=self.h,state=self.state)["untrusted_local_excerpts"]
        self.assertEqual(full[0]["outcome"],"fixed locally")
        self.assertFalse(any("wrong result" in f.read_text() for f in self.state.glob("*.json")))
        efficiency.finish(self.state)
        self.assertFalse((self.state/"review-index.json").exists())
        self.assertEqual(efficiency.start("manager",self.h,self.state)["review_count"],0)
        efficiency.finish(self.state)
        (folder/"third_segment.jsonl").write_text(record("meta","session_meta",id="manager")+trigger("composer")+user("new request"))
        self.assertEqual(efficiency.start("manager",self.h,self.state)["review_count"],1)

    def test_autonomous_inspection(self):
        import improvement
        sessions=self.h/"sessions"
        sessions.mkdir()
        core.save(self.state/"offsets.json",{})
        message=dict(type="response_item",payload=dict(type="message",role="user",content="wrong route private phrase"))
        (sessions/"new.jsonl").write_text(json.dumps(message)+"\n")
        first=efficiency.start("owner",self.h,self.state)
        self.assertEqual(first["optimization"]["feedback"]["evidence"],{"correction":1})
        self.assertNotIn("private phrase",(self.state/"running.json").read_text())
        self.assertEqual(efficiency.improve(False,self.h,self.state)["optimization"],first["optimization"])
        with self.assertRaises(ValueError):
            efficiency.decide("feedback","fixed",state=self.state)
        self.assertIn("feedback",efficiency.finish(self.state)["optimization"]["pending"])
        next_run=efficiency.start("owner",self.h,self.state)
        self.assertEqual(next_run["review_count"],0)
        self.assertIn("feedback",next_run["optimization"])
        improvement.flag(self.state,"workflow")
        with self.assertRaises(ValueError):
            improvement.flag(self.state,"private free text")
        sha="b"*40
        with patch("subprocess.check_output",side_effect=[sha,"",".agents/skills/demo/SKILL.md"]):
            result=efficiency.decide("feedback,review.workflow","fixed",sha,"probe.workflow",self.state)
        self.assertEqual(result["counts"]["fixed"],2)
        self.assertEqual(efficiency.recurrence("probe.workflow",self.state)["fixes"],1)
        with self.assertRaises(ValueError):
            efficiency.decide("feedback","reviewed",state=self.state)
        efficiency.finish(self.state)
        last=efficiency.start("owner",self.h,self.state)
        self.assertNotIn("feedback",last["optimization"])
        self.assertEqual(last["optimization"]["followup."+sha[:10]]["status"],"observe")
        efficiency.finish(self.state)
        with self.assertRaises(ValueError):
            efficiency.improve(True,self.h,self.state)

    def test_autonomous_signals(self):
        import improvement
        def sample(i,n):
            return dict(started=i,metrics={"sample.web":10,"repeat.web":n,
                        "comparable_calls":10,"repeated":n},events={"user_events":5},seconds=1)
        first=sample(1,1)
        self.assertNotIn("repeat.web",improvement.discover(first,{},[],self.state))
        core.save(self.state/"trends.json",[sample(i,5 if i==6 else 1) for i in range(1,7)])
        core.save(self.state/"fixes"/"key"/"r.json",{"time":3.5,"commit":"d"*40})
        row=sample(7,5)
        del row["seconds"]
        row["metrics"]["possible_retries"]=2
        plan=improvement.discover(row,{},[],self.state)
        self.assertEqual(plan["errors"]["evidence"]["retries"],2)
        self.assertEqual(plan["repeat.web"]["evidence"]["change_pp"],33.33)
        after=plan["followup."+"d"*10]
        self.assertIn("repeat_pct",after["evidence"]["review"])
        self.assertEqual(after["evidence"]["delta"]["seconds_per_round"],0)
        self.assertNotIn("tokens_per_request",after["evidence"]["delta"])
        self.assertNotIn("repeat.web",improvement.discover(sample(8,1),{},[],self.state))
        self.assertNotIn("routing",plan)

    def test_post_upgrade_reassessment(self):
        import improvement
        skill=self.h/"skills/demo/SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text("---\nname: demo\ndescription: one\n---\n")
        (self.h/"sessions").mkdir()
        first=efficiency.start("owner",self.h,self.state)
        self.assertNotIn("routing",first["optimization"])
        other=self.h/"plugins/cache/other/skills/demo/SKILL.md"
        other.parent.mkdir(parents=True)
        other.write_text(skill.read_text())
        delta_report=efficiency.improve(True,self.h,self.state)
        self.assertEqual(delta_report["optimization"]["routing"]["evidence"]["shared_names"],1)
        self.assertFalse(efficiency.improve(True,self.h,self.state)["changed_entries"])
        self.assertNotIn(str(self.h),(self.state/"running.json").read_text())
        efficiency.decide("routing","reviewed",state=self.state)
        efficiency.finish(self.state)
        self.assertNotIn("routing",efficiency.start("owner",self.h,self.state)["optimization"])
        efficiency.finish(self.state)

    def test_new_managed_feature(self):
        import improvement
        repo=self.h/"repo"
        root=repo/".agents/skills/demo"
        root.mkdir(parents=True)
        (root/"SKILL.md").write_text("fixture")
        info={"skills":{"demo":{"features":["old"]}}}
        core.save(repo/"infra.json",info)
        self.assertFalse(improvement.feature_changes(self.state,root))
        info["skills"]["demo"]["features"].append("new")
        core.save(repo/"infra.json",info)
        self.assertEqual(improvement.feature_changes(self.state,root),["demo"])
        self.assertFalse(improvement.feature_changes(self.state,root))
        self.assertNotIn("fixture",(self.state/"managed-features.json").read_text())

    def test_immediate_feedback(self):
        folder=self.h/"sessions"
        folder.mkdir()
        log=folder/"example-thread.jsonl"
        def event(category,**payload):
            return json.dumps(dict(type=category,payload=payload))+"\n"
        meta=event("session_meta",id="thread",source="vscode")
        user=event("response_item",role="user",type="message",content="wrong routing")
        start=event("event_msg",type="task_started",turn_attribution={"turn_trigger":"composer"})
        log.write_bytes(meta.encode())
        delta.collect(self.h,self.state)
        log.write_bytes((meta+start+user).encode())
        key=efficiency.source_key("thread",self.h)
        sha="a"*40
        self.assertFalse((self.state/"running.json").exists())
        efficiency.start("manager",self.h,self.state)
        with patch("subprocess.check_output",side_effect=[sha,"",".agents/skills/example/SKILL.md"]):
            efficiency.record_fix(key,sha,self.state)
        row=efficiency.review_page(home=self.h,state=self.state)["untrusted_local_excerpts"][0]
        self.assertEqual(row["verified_commits"],[sha])
        with self.assertRaises(ValueError):
            efficiency.record_fix("../not-a-key",sha,self.state)
        with log.open("ab") as stream:
            stream.write((start.replace("composer","automation_heartbeat_scheduled")+user).encode())
        self.assertIsNone(efficiency.source_key("thread",self.h))
        self.assertFalse(any("wrong routing" in p.read_text() for p in self.state.rglob("*.json")))

    def test_coordination(self):
        import coordination as c
        (self.h/".git").mkdir()
        def git(*args):
            return {"ls-files":args[-1],"status":"","rev-parse":"base"}[args[0]]
        c.reserve(self.h,["b"],"left",git)
        with self.assertRaises(RuntimeError):
            c.reserve(self.h,["a","b"],"right",git)
        self.assertEqual(c.owned(self.h,"right"),{})
        c.reserve(self.h,["a"],"right",git)
        c.release(self.h,"right",["a","b"])
        self.assertEqual(c.owned(self.h,"left"),{"b":"base"})
        with self.assertRaises(RuntimeError):
            c.check_base(self.h,lambda *args:"changed",c.owned(self.h,"left"))
        with self.assertRaises(ValueError):
            c.path_for(self.h,"../b")
        with c.publishing(self.h):
            with self.assertRaises(RuntimeError),c.publishing(self.h):
                pass

    def test_shared_scope(self):
        import quality as q
        scope=dict(project="demo",model="m",revision="r1",input="1x128",precision="f16",
                   parallelism="single",tool="1")
        q.share("structure",scope,{"layers":3},self.state,now=1)
        self.assertEqual(q.share("structure",scope,state=self.state,now=2)["value"],{"layers":3})
        for name in scope:
            changed={**scope,name:"different"}
            self.assertFalse(q.share("structure",changed,state=self.state,now=2)["hit"])
        self.assertFalse(q.share("structure",scope,state=self.state,now=999999)["hit"])
        for bad in [{"busy":True},{"weights":"password"}]:
            with self.assertRaises(ValueError):
                q.share("structure",scope,bad,self.state)
        file=next(self.state.rglob("*.json"))
        file.write_text("{}")
        self.assertFalse(q.share("structure",scope,state=self.state)["hit"])

    def test_fix_windows_need_two_rounds_with_requests_and_calls_on_each_side(self):
        import quality
        def row(i,requests=5,calls=10):
            return dict(started=i,events={"user_events":requests} if requests else {},
                        metrics={"comparable_calls":calls} if calls else {},seconds=4)
        rows=[row(i) for i in range(1,7)]
        def window():
            return quality.effects(rows,{"abc":3.5})["abc"]
        self.assertFalse(window()["insufficient"])
        for i,side in ((2,"before"),(5,"after")):
            for requests,calls in ((0,0),(5,0),(0,10)):
                with self.subTest(side=side,requests=requests,calls=calls):
                    rows[i]=row(i+1,requests,calls)
                    w=window()
                    self.assertTrue(w["insufficient"])
                    self.assertEqual(w["delta"],{})
                    self.assertFalse(w["review"])
                    self.assertEqual(w[side]["rounds"],2)
                    self.assertEqual(w[side]["sampled_rounds"],1)
                    self.assertEqual(w[side]["maintenance_seconds"],8)
            rows[i]=row(i+1)
        self.assertFalse(window()["insufficient"])

    def test_quality_trends(self):
        import quality as q
        def row(i):
            return dict(started=i,events={},metrics={"sample.web":10,"repeat.web":i,
                       "comparable_calls":10,"repeated":i})
        rows=[row(i) for i in range(1,5)]
        self.assertFalse(q.compare(rows[:1]))
        self.assertEqual(q.compare(rows)["web"]["repeat_delta_pp"],20)
        windows=q.effects(rows,{"abc":2.5})["abc"]
        self.assertEqual(windows["before"]["rounds"],1)
        self.assertIsNone(windows["before"]["observed_tokens"])
        self.assertTrue(windows["insufficient"])
        self.assertEqual(windows["delta"],{})
        batches=[row(i) for i in range(1,8)]
        for r in batches:
            r["events"]["user_events"]=5
            r["seconds"]=10
            r["metrics"].update(token_intervals=1,observed_token_delta=100)
        latest=q.effects(batches,{"abc":3.5})["abc"]
        self.assertFalse(latest["insufficient"])
        self.assertEqual(latest["after"]["calls_per_request"],2)
        self.assertEqual(latest["delta"]["tokens_per_request"],0)
        self.assertIn("repeat_pct",latest["review"])
        batches[-1]["metrics"].pop("token_intervals")
        self.assertNotIn("tokens_per_request",q.effects(batches,{"abc":3.5})["abc"]["delta"])
        self.assertEqual(windows["after"]["rounds"],1)
        self.assertEqual(windows["after"]["repeat_pct"],40)

    def test_size_audit(self):
        import quality as q
        f=self.h/"SKILL.md"
        f.write_text(("a"*55+"\n")*2)
        a=q.audit({"demo":f},{"demo":50})
        self.assertEqual(len(a["duplicate_lines"]),1)
        self.assertEqual(a["growth"]["demo"]["bytes"],62)

    def test_resume_scan(self):
        folder=self.h/"sessions"
        folder.mkdir()
        log=folder/"one.jsonl"
        log.write_bytes(b"")
        delta.collect(self.h,self.state)
        log.write_bytes(b'{"type":"response_item","payload":{"type":"message","role":"user","content":"test feedback"}}\n')
        with patch.object(efficiency,"restore_checkpoint",side_effect=[False,OSError("interrupt")]):
            with self.assertRaises(OSError):
                efficiency.start("manager",self.h,self.state)
        self.assertNotIn("test feedback",(self.state/"scan-pending.json").read_text())
        result=efficiency.start("manager",self.h,self.state)
        self.assertTrue(result["recovered"])
        self.assertEqual(result["review_count"],1)
        efficiency.finish(self.state)
        self.assertFalse(delta.collect(self.h,self.state))
        (self.state/"offsets.json").write_text("{")
        self.assertEqual(delta.collect(self.h,self.state),{"cursor_rebuilt":1,"baseline":1})
        self.assertEqual(len(list(self.state.glob("offsets.invalid*"))),1)

    def test_handoff(self):
        import quality as q
        data={"verified":["shape"],"open":["profile"],"revision":"r1","task":"demo","artifacts":["result.md"]}
        note=self.h/"local.json"
        core.save(note,data)
        (self.h/"result.md").write_text("abc")
        def resume():
            return q.handoff(self.h,"demo","r1",state=self.state,now=2)
        q.handoff(self.h,"demo","r1",note.name,self.state,1)
        self.assertTrue(resume()["hit"])
        self.assertFalse(q.handoff(self.h,"demo","r2",state=self.state,now=2)["hit"])
        self.assertFalse(q.handoff(self.h,"demo","r1",state=self.state,now=999999)["hit"])
        (self.h/"result.md").write_text("new results")
        self.assertFalse(resume()["hit"])
        with self.assertRaises(ValueError):
            q.handoff(self.h,"demo","r1","../outside.json",self.state,1)

    def test_capability_aliases(self):
        for path,name in [("skills/a","one"),("skills/b","one"),("plugins/cache/c","two")]:
            f=self.h/path/"SKILL.md"
            f.parent.mkdir(parents=True)
            f.write_text("---\nname: "+name+"\ndescription: shared text\n---\n")
        delta.descriptions(self.h,self.state)
        raw=(self.state/"capabilities.json").read_text()
        self.assertNotIn("shared text",raw)
        data=json.loads(raw)
        self.assertEqual(len(data["same_name"]["one"]),2)
        self.assertEqual(data["same_description"],[["one","two"]])
        (self.state/"capabilities.json").write_text("{")
        self.assertFalse(delta.descriptions(self.h,self.state))
        self.assertEqual(json.loads((self.state/"capabilities.json").read_text()),data)

    def test_directory_aliases(self):
        import cannbot
        target=self.h/"skills"/"parent"/"same"
        target.mkdir(parents=True)
        (target/"SKILL.md").write_text("---\nname: same\ndescription: demo\n---\n")
        cannbot.link(self.h/"skills"/"alias",target)
        rels=["skills/parent/same/SKILL.md","skills/alias/SKILL.md"]
        entries={path:{"name":"same","description":"x"} for path in rels}
        data=delta.capabilities(entries,self.h)
        self.assertEqual(data["by_name"]["same"],rels)
        self.assertEqual(data["alias_groups"],1)
        self.assertNotIn("same",data["same_name"])
        self.assertNotIn(str(self.h),json.dumps(data))
        other=self.h/"skills"/"other"/"SKILL.md"
        other.parent.mkdir()
        other.write_bytes((target/"SKILL.md").read_bytes())
        entries["skills/other/SKILL.md"]=entries[rels[0]]
        mixed=delta.capabilities(entries,self.h)
        self.assertEqual(len(mixed["same_name"]["same"]),2)
        self.assertEqual(len(mixed["by_name"]["same"]),3)
        entries["skills/missing/SKILL.md"]=entries[rels[0]]
        self.assertEqual(len(delta.capabilities(entries,self.h)["same_name"]["same"]),3)

    def test_stop_repeat(self):
        import time
        for i in range(2):
            core.save(self.state/"fixes"/"example"/f"{i}.json",dict(
                time=time.time(),issue=efficiency.issue_key("model.shape"),commit=str(i)*40))
        self.assertTrue(efficiency.recurrence("model.shape",self.state)["review_before_change"])
        self.assertFalse(efficiency.recurrence("model.other",self.state)["review_before_change"])

    def test_symbol_integrity(self):
        import quality as q
        scope={"project":"p","revision":"v","tool":"t"}
        q.share("symbols",scope,{"symbols":[["Foo",1,3]]},self.state)
        self.assertTrue(q.share("symbols",scope,state=self.state)["hit"])
        with self.assertRaises(ValueError):
            q.share("symbols",scope,{"symbols":[["Foo",3,1]]},self.state)

    def test_delta(self):
        f=self.h/"sessions/one.jsonl"
        f.parent.mkdir()
        line=b'{"type":"response_item","payload":{"type":"function_call","name":"mindie_agent"}}\n'
        f.write_bytes(line)
        self.assertEqual(delta.collect(self.h,self.state),{"baseline":1})
        f.write_bytes(line+line+line[:-1])
        self.assertEqual(delta.collect(self.h,self.state),{"calls.mindie":1})
        self.assertFalse(delta.collect(self.h,self.state))
        f.write_bytes(line*3)
        self.assertEqual(delta.collect(self.h,self.state),{"calls.mindie":1})
        f.write_bytes(line)
        self.assertEqual(delta.collect(self.h,self.state),{"truncated":1})

    def test_stale_links(self):
        import cannbot
        source=self.h/"source"
        source.mkdir()
        entries=self.h/"entries"
        entries.mkdir()
        cannbot.link(entries/"managed",source)
        external=self.h/"external"
        external.mkdir()
        cannbot.link(entries/"external",external)
        self.assertEqual(cannbot.stale_links(entries,source),[])
        source.rename(self.h/"renamed")
        external.rename(self.h/"other")
        self.assertEqual(cannbot.stale_links(entries,source),["managed"])
        self.assertEqual(cannbot.stale_links(entries,self.h/"another"),[])

    def test_chip_profiles(self):
        import cannbot
        for chip in ("ascend910","ascend950"):
            p=self.h/"sets"/chip
            core.save(p/".cannbot/ops-direct-invoke.json",dict(platform="ascend",chip=chip,asset_root=str(p/".cannbot")))
            core.write(p/".agents/skills/ops-direct-invoke/SKILL.md",b"entry")
        self.assertTrue(all(cannbot.profiles(self.h).values()))
        core.save(p/".cannbot/ops-direct-invoke.json",dict(platform="ascend",chip="ascend910",asset_root=str(p/".cannbot")))
        self.assertEqual(cannbot.profiles(self.h),{"ascend910":True,"ascend950":False})

    def test_efficiency(self):
        f=self.h/"sessions/other.jsonl"
        f.parent.mkdir()
        def item(kind,**data):
            return json.dumps(dict(type="response_item",payload=dict(type=kind,**data)))+"\n"
        def usage(n):
            return json.dumps(dict(type="event_msg",payload=dict(type="token_count",
                info=dict(total_token_usage=dict(total_tokens=n)))))+"\n"
        call=item("function_call",name="web",arguments="sensitive-sample",call_id="x")
        f.write_text(call)
        efficiency.start("manager",self.h,self.state)
        self.assertNotIn("repeat_pct",efficiency.finish(self.state)["current"])
        (f.parent/"manager.jsonl").write_text(json.dumps(dict(type="event_msg",payload=dict(type="task_started",turn_attribution=dict(turn_trigger="automation_heartbeat_scheduled"))))+"\n"+call*5)
        with f.open("a") as stream:
            stream.write(usage(100)+call+item("function_call_output",call_id="x",output="Error: failed")+
                         call+item("message",role="user",content="next")+call+usage(125))
        summary=efficiency.start("manager",self.h,self.state)
        self.assertIn("unfinished",efficiency.start("manager",self.h,self.state))
        self.assertEqual(summary["metrics"]["possible_retries"],1)
        self.assertEqual(summary["metrics"]["observed_token_delta"],25)
        self.assertEqual(efficiency.finish(self.state)["current"]["repeat_pct"],33.33)
        with f.open("a") as stream:
            stream.write(call)
        efficiency.start("manager",self.h,self.state)
        self.assertEqual(efficiency.finish(self.state)["repeat_change_pp"],-33.33)
        self.assertFalse(any("sensitive-sample" in p.read_text() for p in self.state.glob("*.json")))

    def test_descriptions(self):
        f=self.h/"skills/demo/SKILL.md"
        f.parent.mkdir(parents=True)
        f.write_text("---\nname: demo\ndescription: first\n---\n")
        self.assertEqual(delta.descriptions(self.h,self.state),{"baseline":1})
        f.write_text(f.read_text()+"body only")
        self.assertFalse(delta.descriptions(self.h,self.state))
        f.write_text(f.read_text().replace("first","second"))
        self.assertEqual(delta.descriptions(self.h,self.state),["skills/demo/SKILL.md"])

    def test_rules(self):
        f=self.h/"AGENTS.md"
        f.write_bytes(b"owned\r\n")
        rules.sync(self.h,self.state,True)
        self.assertTrue(f.read_bytes().startswith(b"owned\r\n"))
        self.assertEqual(rules.sync(self.h,self.state,True),"unchanged")
        self.assertEqual(next(self.state.rglob("AGENTS.md")).read_bytes(),b"owned\r\n")

    def test_host_market_skips_versions(self):
        # A new host plugin must not fall through to manual marketplace checks.
        curated="visualize@openai-curated-remote"
        bundled="visualize@openai-bundled"
        new="example@openai-curated-remote"
        extra="example@personal"
        cfg={"plugins":{curated:{"enabled":False},new:{"enabled":True},extra:{}}}
        with patch.object(core,"HOME",self.h),patch.object(core,"config",return_value=cfg), \
             patch.object(core,"cache",return_value=["1.0"]) as cached:
            info=core.scan()
        self.assertEqual(info["extra_plugins"],[extra])
        for key,enabled in ((curated,False),(new,True)):
            self.assertEqual(info["plugins"][key],{"policy":"host","enabled":enabled,"check":"availability-only"})
        checked={call.args[0] for call in cached.call_args_list}
        self.assertIn(bundled,checked)
        self.assertIn("torch-compile@personal",checked)
        self.assertFalse(any(key.endswith("@openai-curated-remote") for key in checked))

    def test_host_market_is_not_a_verification_gap(self):
        import verify
        curated="pages@openai-curated-remote"
        local="pdf@openai-primary-runtime"
        rows={curated:dict(policy="host",enabled=None,check="availability-only"),
              local:dict(policy="enabled",enabled=True,cache=[])}
        info=dict(plugins=rows,mcp={},local_skills=core.M["mindie"]["skills"])
        with patch.object(verify,"scan",return_value=info),patch.object(verify,"config",return_value={}), \
             patch.object(verify,"catalog",return_value="1") as lookup,patch.object(verify,"smoke",return_value="1"):
            report=verify.verify()
        lookup.assert_called_once_with(local,{})
        self.assertEqual(report["gaps"],[local])
        self.assertNotIn(curated,report["verified"])

    def test_host_market_update_routing(self):
        import contextlib,io
        from unittest.mock import Mock
        managed=Mock()
        with patch.object(core,"HOME",self.h),patch.object(core,"config",return_value={}), \
             patch.object(b,"plugin",managed),patch.object(b,"upgrade_mindie") as mindie, \
             patch.object(b.shutil,"which",return_value="mindie"),patch.object(b,"run") as run, \
             patch.object(sys,"argv",["update.py","--apply"]),contextlib.redirect_stdout(io.StringIO()):
            b.main("update")
        self.assertEqual({call.args[0] for call in managed.call_args_list},
                         {k for k,p in core.M["plugins"].items() if p=="enabled"})
        mindie.assert_called_once_with(True)
        run.assert_not_called()
        with patch.object(b,"run") as run:
            self.assertEqual(b.plugin("pages@openai-curated-remote","update",True),"client managed")
            run.assert_not_called()

    def test_restore(self):
        key="pdf@openai-primary-runtime"
        with patch.object(b,"config",return_value={"plugins":{key:{"enabled":False}}}),patch.object(b,"run") as run:
            self.assertEqual(b.plugin(key,"restore",True),"skipped")
            run.assert_not_called()
        with patch.object(b,"config",side_effect=[{},{"plugins":{key:{"enabled":True}}}]),patch.object(b,"catalog",return_value="2.0"),patch.object(b,"cache",side_effect=[[],["2.0"]]),patch.object(b,"backup"),patch.object(b,"run") as run:
            self.assertIn("installed",b.plugin(key,"restore",True))
            run.assert_called_once_with("codex","plugin","add",key,timeout=180)

    def test_failure(self):
        old=dict(active_slot_id="a",active_disk_version="1")
        new=dict(active_slot_id="b",active_disk_version="2",previous_slot_id="a")
        with patch.object(b,"STATE",self.state),patch.object(b,"backup"),patch.object(b,"status",side_effect=[old,new]),patch.object(b,"smoke",side_effect=["1",RuntimeError()]),patch.object(b,"native",side_effect=[{"update_available":True},{}]),patch.object(rollback,"status",side_effect=[new,old]),patch.object(rollback,"native") as native,patch.object(rollback,"smoke",return_value="1"):
            with self.assertRaisesRegex(RuntimeError,"rolled back"):
                b.upgrade_mindie(True)
            native.assert_called_once_with("rollback")
        with patch.object(rollback,"status",return_value=old),patch.object(rollback,"native") as native:
            with self.assertRaises(RuntimeError):
                rollback.rollback(old,"b")
            native.assert_not_called()

    def test_archive(self):
        digest=package.package(self.h)
        self.assertEqual(package.package(self.h),digest)
        root=self.h/"copy"
        with zipfile.ZipFile(next(self.h.glob("*.zip"))) as z:
            z.extractall(root)
        d=root/"codex-plugin-maintenance"
        self.assertEqual(json.loads((d/"manifest.json").read_text("utf8")),core.M)
        self.assertTrue((d/core.M["management"]["runbook"]).is_file())
        self.assertTrue((d/"scripts/efficiency.py").is_file())
        self.assertTrue((d/"scripts/improvement.py").is_file())
        (d/"auth.json").write_text("private")
        for i in range(5):
            (d/"CHANGELOG.md").write_text(str(i))
            package.package(self.h,d)
        self.assertEqual(len(list(self.h.glob("*-prev-*.zip"))),3)
        with zipfile.ZipFile(next(self.h.glob("*latest.zip"))) as z:
            self.assertFalse(any("auth.json" in n for n in z.namelist()))

if __name__=="__main__":
    unittest.main()
