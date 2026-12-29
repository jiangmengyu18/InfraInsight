"""Test real SQLite transactions in an isolated database."""
import sqlite3
from datetime import datetime
import track as t


def test():
    db = sqlite3.connect(":memory:")
    times = ["08:00","13:00","17:00"]
    assert not t.periods("2026-05-31T13:00",times)
    assert t.periods("2026-05-31T17:00",times)=={"week":"2026-05-25","month":"2026-05-01"}
    assert t.periods("2028-02-29T16:00",["08:00","16:00"])=={"month":"2028-02-01"}
    assert t.periods("2027-01-03T17:00",times)=={"week":"2026-12-28"}
    assert not t.archive(db,"2026-01-01","2026-01-31")["items"]
    with db:
        assert t.feedback(db,{"interest":["Flow"]})["interest"]==["Flow"]
    with db:
        db.execute("UPDATE interests SET until_day='2000-01-01'")
    with db:
        assert "interest" not in t.feedback(db,{})
    now = int(datetime(2026,1,1,8,tzinfo=t.BJ).timestamp())
    hour = 3600
    with db:
        t.feedback(db, {"focus":["语音","语音"], "miss":["Model A"], "source":["Example"]})
    try:
        with db:
            t.feedback(db, {"remove_focus":["语音"], "source":["https://example.org/?token=1"]})
    except ValueError:
        pass
    else:
        raise AssertionError("invalid label accepted")
    assert t.slot_at(now-1,times) is None
    assert t.slot_at(now,["07:30","16:00"]).endswith("07:30")
    with db:
        first = t.begin(db,now,times,[(300,100,now+hour)])
    assert first["watch"] == {"focus":["语音"], "miss":["Model A"], "source":["Example"]}
    with db:
        assert "skip" in t.begin(db,now+1,times,[])
    event = dict(id="model-a:release",title="Model A",url="https://example.org/a")
    def save(run, items, ok=t.SOURCES):
        with db:
            return t.finish(db,dict(slot=run["slot"],started=run["started"],ok=ok,items=items))
    def invalid(run, items):
        try:
            save(run,items)
        except ValueError:
            return
        raise AssertionError("stale or invalid batch accepted")
    invalid(first,[event,dict(event,url="file:///local")])
    morning = save(first,[event,event],["models","openai"])
    assert morning["retry_sources"] == ["Example"]
    review = morning["review_7d"]
    assert (review["runs"],review["fresh"],review["duplicates"]) == (1,1,1)
    assert review["failures"]["models"] == 0 and review["failures"]["kernels"] == 1
    assert review["pending"] == ["Model A"]
    with db:
        t.feedback(db, {"remove_miss":["Model A"]})
    assert morning["new"]==[event["id"]] and "kernels" in morning["retry"]
    invalid(first,[])
    with db:
        assert t.begin(db,now+100,times,[])["skip"]=="already reported"
    with db:
        noon = t.begin(db,now+5*hour,times,[(300,1,now+9*hour)])
    window = noon["quota_by_minutes"]["300"]
    assert window["available_again"] and window["reset_time_advanced"] and window["remaining_pct"]==99
    assert noon["since"]["kernels"]==first["since"]["kernels"]
    assert noon["since"]["models"]==t.stamp(now-hour)
    assert noon["source_since"]["Example"] == first["source_since"]["Example"]
    assert noon["backfill_since"] is None
    weights = dict(event,id="model-a:weights",topics=["语音","Flow","Flow"])
    assert save(noon,[event,weights])["new"]==[weights["id"]]
    with db:
        expired = t.begin(db,now+9*hour,times,[])
    with db:
        last = t.begin(db,now+10*hour,times,[])
    invalid(expired,[])
    assert last["last_slot"] and not last["quota_by_minutes"]
    assert last["backfill_since"] == t.stamp(last["started"]-7*t.DAY)
    assert len(save(last,[])["today"])==2
    history = t.archive(db,"2026-01-01","2026-01-01","flow")
    assert history["recorded_days"] == ["2026-01-01"]
    assert [r["id"] for r in history["items"]] == ["model-a:weights"]
    assert set(history["items"][0]["topics"])=={"语音","Flow"}
    assert not t.archive(db,"2026-01-02","2026-01-31")["items"]
    with db:
        tomorrow = t.begin(db,now+t.DAY,times,[(300,10,0)])
    assert tomorrow["quota_by_minutes"]["300"]["next_reset"] is None
    result = save(tomorrow,[event])
    assert not result["today"] and not result["review_7d"]["pending"]
    with db:
        later = t.begin(db,now+9*t.DAY,times,[])
    with db:
        result = t.finish(db,dict(slot=later["slot"],started=later["started"],ok=[],items=[],
                                  feedback={"source":["New source"]}))
    assert result["review_7d"]["runs"] == 1
    with db:
        assert t.feedback(db,{})["source"] == ["Example","New source"]
    with db:
        batch = t.begin(db,now+10*t.DAY,times,[])
    items = [dict(event,id=f"model-{i}:release") for i in range(32)]
    payload = dict(slot=batch["slot"], started=batch["started"], ok=list(t.SOURCES), items=items)
    try:
        with db:
            t.finish(db,dict(payload,checked_sources=["Unknown"]))
    except ValueError:
        pass
    else:
        raise AssertionError("unknown source accepted")
    with db:
        result = t.finish(db,dict(payload,checked_sources=["New source"]))
    assert len(result["new"]) == 32 and result["retry_sources"] == ["Example"]
    with db:
        again = t.begin(db,now+11*t.DAY,times,[])
    assert again["source_since"]["Example"] == first["source_since"]["Example"]
    assert again["source_since"]["New source"] == t.stamp(batch["started"]-hour)
    assert not save(again,items)["new"]
    with db:
        final = t.begin(db,now+95*t.DAY,times,[])
    invalid(final,[dict(event,id="topic:bad",topics=["https://bad"])])
    save(final,[])
    assert not db.execute("SELECT * FROM topics").fetchall()
    db.close()


if __name__=="__main__":
    test()
    print("PASS slots, retries, deduplication, quota, weekly/monthly periods, topics and interest expiry")
