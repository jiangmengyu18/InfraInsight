"""Run only isolated fixture tests, ignoring live host and authorization settings."""
import tempfile, shutil, subprocess, sys, yaml
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)/"fixture"
    shutil.copytree(Path(__file__).resolve().parent,root,ignore=shutil.ignore_patterns("hosts.json","config.yaml","models","__pycache__","*.log",".local"))
    kit=root/"npu-keepalive"
    cfg=yaml.safe_load((kit/"config.example.yaml").read_text())
    assert not cfg["keepalive"]["enabled"] and not cfg["keepalive"]["start_confirmed"]
    cfg["keepalive"].update(machine_sha256="0"*64,enabled=True,start_confirmed=True)
    cfg["monitor"]["auto_recovery"]=True
    (kit/"config.yaml").write_text(yaml.safe_dump(cfg))
    shutil.copytree(kit/"examples",kit/"models")
    subprocess.run([sys.executable,"-B","offline.py"],cwd=root,check=True)
