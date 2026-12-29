"""Make portable, verified local snapshots. No upload or in-place overwrite."""
from pathlib import Path
import zipfile,sys,subprocess,json
root=Path(__file__).resolve().parent
out=root/'v222_results'
if __name__=='__main__':
    subprocess.run([sys.executable,'check.py'],cwd=root,check=True)
    meta=json.loads((out/'summary.json').read_text())
    i=meta['last_issue']
    if not meta['status'].startswith('交叉核验至 '+i):
        sys.exit('未通过当期联网核验，暂停发布')
    if any(not x['source'] or x['total'] is None for x in meta['awards']):
        sys.exit('奖金表仍待复核，暂不发布')
    target=root.parent/('DLT_Auto_'+i+'.zip')
    report=root.parent/('DLT_Report_'+i+'.html')
    if target.exists() or report.exists():sys.exit('同一期文件已存在，请勿重复发布')
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            relative=p.relative_to(root)
            if p.is_symlink() or not p.is_file() or any(q.startswith('.') or q in ['__pycache__','notified'] for q in relative.parts):continue
            if len(relative.parts)>1 and relative.parts[0] not in ('archive','v222_results'):continue
            if p.suffix not in {'.py','.txt','.command','.html','.csv','.npz','.json'} and p.name!='manifest':continue
            z.write(p,'DLT_Auto/'+str(relative))
    with zipfile.ZipFile(target) as z:
        if z.testzip():raise ValueError('压缩损坏')
    with report.open('xb') as f:f.write((out/'DLT_V222_Report.html').read_bytes())
    print(target,report)
