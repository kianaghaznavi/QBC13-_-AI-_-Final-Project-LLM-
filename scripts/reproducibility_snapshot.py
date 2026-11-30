"""Save hashes and Git/runtime facts; never reads or prints credential values."""
import hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def git(*args):
 try:return subprocess.check_output(['git',*args],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
 except Exception:return None
snap={'python':sys.version,'branch':git('branch','--show-current'),'commit_sha':git('rev-parse','HEAD'),'inputs':{},'test_command':'.venv\\Scripts\\python.exe -m pytest tests\\test_contracts.py -q','api_key_present':bool(__import__('os').getenv('QBC13_API_KEY'))}
for p in [ROOT/'data/evaluation_input/sample_products_3k.parquet',ROOT/'data/evaluation_input/sample_comments_50k.parquet']:
 if p.exists():snap['inputs'][p.name]={'sha256':sha(p),'bytes':p.stat().st_size}
(ROOT/'eval/results/reproducibility.json').write_text(json.dumps(snap,indent=2),encoding='utf-8')
# Scan tracked text files only. Report filenames, never matching values.
tracked=git('ls-files','-z') or ''; hits=[]
for rel in tracked.split('\0'):
 if not rel:continue
 p=ROOT/rel
 if p.suffix.lower() not in {'.py','.txt','.md','.json','.yml','.yaml','.toml'} or not p.exists():continue
 try:
  text=p.read_text(encoding='utf-8',errors='ignore')
  if __import__('re').search(r'(?i)(sk-[A-Za-z0-9]{20,}|QBC13_API_KEY\s*=\s*[\"\'][^$])',text):hits.append(rel)
 except OSError:pass
snap['secret_scan_files_with_pattern']=hits
(ROOT/'eval/results/reproducibility.json').write_text(json.dumps(snap,indent=2),encoding='utf-8')
print(json.dumps({'branch':snap['branch'],'commit_sha':snap['commit_sha'],'input_count':len(snap['inputs']),'api_key_present':snap['api_key_present'],'secret_scan_flagged_file_count':len(hits)},ensure_ascii=False))
