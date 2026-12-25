from core import *

def rollback(before,after):
    live=status()
    if not after or live["active_slot_id"]!=after or live.get("previous_slot_id")!=before["active_slot_id"]:
        raise RuntimeError("rollback slot changed; inspect manually")
    native("rollback")
    if status()["active_slot_id"]!=before["active_slot_id"] or smoke()!=before["active_disk_version"]:
        raise RuntimeError("rollback verification failed")
    return "rolled back"

if __name__=="__main__":
    import sys
    receipt=json.loads((STATE/"last-switch.json").read_text("utf8"))
    print(rollback(receipt["before"],receipt["after"]) if sys.argv[1:]==["--apply"] else "preview only")
