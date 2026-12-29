"""Run a local, monitored full backtest and validate it before opening the report."""
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import platform
import queue
import signal
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'v222_results'
REPORT=OUT/'DLT_V222_Report.html'
LOG=Path.home()/'Desktop'/'DLT_Auto.log'
if not LOG.parent.is_dir():
    LOG=ROOT/LOG.name

def log(line):
    print(line,flush=True)
    with LOG.open('a',encoding='utf-8') as stream:
        stream.write(line+'\n')

def drive(args, limit=180):
    # A new session makes both the timeout and Ctrl+C specific to this invocation.
    proc=subprocess.Popen([sys.executable,'-u','-X','faulthandler',*args],cwd=ROOT,
                        stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                        text=True,encoding='utf-8',errors='replace',start_new_session=True)
    events=queue.Queue()
    def read():
        try:
            for line in proc.stdout:
                events.put(line.rstrip())
        finally:
            events.put(None)
    threading.Thread(target=read,daemon=True).start()
    last=time.monotonic()
    try:
        while True:
            try:
                line=events.get(timeout=min(15,max(.05,limit-(time.monotonic()-last))))
            except queue.Empty:
                elapsed=time.monotonic()-last
                if elapsed>=limit:
                    raise TimeoutError(f'{args[0]} 已有 {limit} 秒无新输出，停止本次任务并保留日志。')
                log(f'  尚在等待本批返回，已 {elapsed:.0f} 秒无新输出。')
                continue
            if line is None:
                break
            log(line)
            last=time.monotonic()
        rc=proc.wait(timeout=8)
        if rc:
            raise RuntimeError(f'{args[0]} 退出，代码 {rc}。')
    except BaseException:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
            except ProcessLookupError:pass
        raise

def main():
    args=sys.argv[1:]
    if not args: args=['--online']
    if args[0]=='--online':args=args[1:]
    print('本次日志',LOG,flush=True)
    log('\n== 大乐透 V2.2.2 · 自动核奖版 '+dt.datetime.now().astimezone().isoformat(timespec='seconds')+' ==')
    log(f'{platform.system()} / {platform.machine()} / Python {platform.python_version()}')
    log('默认交叉核验，离线模式仅使用本地记录。模型依次训练，XGBoost 与 PyTorch 分开加载。')
    if args!=['--check']:
        drive(['Run_DLT_V222.py',*args])
    drive(['check.py'])
    m=json.loads((OUT/'summary.json').read_text(encoding='utf8'))
    if not REPORT.is_file() or len(m['models'])!=21:
        raise ValueError('报告不完整。')
    log(f"本机回测校验通过 · 21 项 · 截至第 {m['last_issue']} 期 · Python {m['versions']['python']}")
    log('本机报告 '+str(REPORT))
    if args!=['--check']:
        import awards
        awards.notify(OUT,m['awards'])
    if sys.platform=='darwin' and args!=['--check']:
        subprocess.run(['/usr/bin/open',str(REPORT)],check=False)

if __name__=='__main__':
    with (OUT/'.monitor.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:sys.exit('此独立版已在运行，请查看原窗口。')
        try:main()
        except KeyboardInterrupt:
            log('本次运行已按要求中止。')
            sys.exit(130)
        except Exception as exc:
            log('本次未完成。'+str(exc))
            log('请查看日志末尾。'+str(LOG))
            sys.exit(1)
