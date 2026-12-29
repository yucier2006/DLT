"""Persistent, fresh Python workers. Only exchange JSON arguments and numeric arrays."""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

class Isolated:
    def __init__(self):
        self.tasks={}
        self.directory=None

    def request(self,kind,arrays,**args):
        if self.directory is None:
            self.directory=tempfile.TemporaryDirectory(prefix='dlt_jobs_')
        base=Path(self.directory.name)/kind
        if kind not in self.tasks:
            print(f"  启动独立进程 {kind}",flush=True)
            self.tasks[kind]=subprocess.Popen(
                [sys.executable,'-I','-u','-X','faulthandler',str(Path(__file__).with_name('worker.py')),kind,str(base)],
                stdin=subprocess.PIPE)
        task=self.tasks[kind]
        out=base.with_suffix('.result.npz')
        if out.exists():
            raise RuntimeError("上一次训练结果还未读取")
        np.savez(base.with_suffix('.npz'),**arrays)
        task.stdin.write((json.dumps(args)+'\n').encode())
        task.stdin.flush()
        start=time.monotonic()
        while not out.is_file():
            if task.poll() is not None:
                raise RuntimeError(f'{kind} 工作进程退出，代码 {task.returncode}，详见上面错误')
            if time.monotonic()-start>150:
                raise TimeoutError(f'{kind} 单批超过 150 秒，已停止等待。')
            time.sleep(.04)
        with np.load(out,allow_pickle=False) as data:
            result={n:data[n] for n in data.files}
        out.unlink()
        return result

    def close(self):
        for task in self.tasks.values():
            if task.poll() is None:
                try:task.stdin.close()
                except BrokenPipeError:pass
                try:task.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    task.kill()
                    task.wait()
        self.tasks.clear()
        if self.directory is not None:
            self.directory.cleanup()
            self.directory=None

pool=Isolated()
