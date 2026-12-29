"""Offline regression checks using temporary copies and the archived draw of 26148."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import engine
import math
import feeds
import ledger as l
import support as s
import scores
from DLT_Picks import groups

class UpgradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=l.load(s.OUT).iloc[:2966]
        cls.logs=l.logs(s.OUT,cls.d) if len(l.load(s.OUT))==2966 else {
            v:{k.stem:l.read(k) for k in (s.OUT/'frozen'/v).glob('*.json') if k.stem<='26149'} for v in [l.PREV,l.NEW]}
        cls.prev=cls.d.iloc[:-1]
        cls.draw={r[0]:r[1:] for r in cls.d.tail(2).itertuples(index=False,name=None)}
        cls.sources={feeds.JS:cls.draw,s.PRIMARY:{'26147':cls.draw['26147']},
                     s.CHECK:{'26147':cls.draw['26147']},feeds.FIVE+'26148':{'26148':cls.draw['26148']}}

    def test_two_stale_sources(self):
        with tempfile.TemporaryDirectory() as root:
            out=Path(root)
            file=out/'dlt_history.csv'
            file.write_bytes(l.csv(self.prev))
            a,b,proof=feeds.consensus(self.prev,self.sources)
            self.assertEqual(len(proof['26148']),2)
            d=l.sync(out,self.prev,a,b,proof)
            self.assertEqual(file.read_bytes(),l.csv(self.d))
            self.assertEqual(l.csv(d),l.csv(self.d))
            self.assertEqual((out/'backups/history_26147.csv').read_bytes(),l.csv(self.prev))
            same=l.sync(out,d,*feeds.consensus(d,self.sources))
            self.assertEqual(l.csv(same),l.csv(d))

    def test_needs_confirmation(self):
        for missing in [feeds.FIVE+'26148',feeds.JS]:
            with self.assertRaises(ValueError):
                feeds.consensus(self.prev,{k:v for k,v in self.sources.items() if k!=missing})

    def test_conflict_even_if_majority(self):
        src=copy.deepcopy(self.sources)
        src[s.PRIMARY]['26148']=('2026-12-26',1,10,23,28,33,4,9)
        with self.assertRaises(ValueError): feeds.consensus(self.prev,src)

    def test_past_only_inputs(self):
        actual=scores.actual(self.d)
        for x,k in [(actual[:,:35],5),(actual[:,35:],2)]:
            x=x[-600:].copy()
            f,r=engine.features(x,k)
            x[-3:]=0
            a,b=engine.features(x,k)
            np.testing.assert_array_equal(a[:-2],f[:-2])
            for name in r:
                np.testing.assert_array_equal(b[name][:-2],r[name][:-2])

    def test_bad_row(self):
        original=['26148',*self.draw['26148']]
        self.assertEqual(original,l.parse(self.prev,original))
        for pos,bad in [(0,'26147'),(0,'26149'),(1,'2026-12-25'),(2,0),(3,4),(4,8),(6,36),(8,4),(8,13)]:
            row=original.copy()
            row[pos]=bad
            with self.assertRaises(ValueError): l.parse(self.prev,row)

    def test_frozen_integrity(self):
        rec=copy.deepcopy(self.logs[l.PREV]['26148'])
        l.validate(l.PREV,'26148',rec,self.d)
        rec['probabilities']['Ensemble']['front'][0]+=0.001
        with self.assertRaises(ValueError): l.validate(l.PREV,'26148',rec,self.d)

    def test_brier(self):
        t=scores.forward(self.d,self.logs)
        rows=t['forecast_scores']
        rec=self.logs[l.PREV]['26148']
        f=set(self.draw['26148'][1:6])
        b=set(self.draw['26148'][6:])
        for model,probs in rec['probabilities'].items():
            z=[(p-(i in actual))**2 for area,actual in [('front',f),('back',b)] for i,p in enumerate(probs[area],1)]
            self.assertEqual(len(z),47)
            val=rows[(rows.version==l.PREV)&(rows.issue=='26148')&(rows.model==model)].iloc[0]
            self.assertAlmostEqual(math.fsum(z)/47,val.brier,places=14)
            self.assertAlmostEqual((35*val.front_brier+12*val.back_brier)/47,val.brier,places=14)
        self.assertNotIn('26149',set(rows.issue))
        self.assertTrue(t['forecast_windows'].skill_pct.isna().all())
        self.assertEqual(len(t['forecast_windows']),126)
        self.assertFalse(t['forecast_windows'].duplicated(['version','model','window']).any())

    def test_no_late_creation(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.object(l,'logs',return_value={l.NEW:{}}),patch.object(l,'now',return_value=l.cutoff(l.target(self.d)[1])):
                self.assertEqual(l.freeze(Path(root),self.d,True,{}),'未新增冻结记录。')
                self.assertFalse(list(Path(root).iterdir()))

    def test_pick_repeatability(self):
        rec=self.logs[l.NEW]['26149']
        l.validate(l.NEW,'26149',rec,self.d)
        combos=groups(rec)
        self.assertEqual(combos,groups(rec))
        self.assertEqual(len(combos),6)
        self.assertEqual(len(set(n for a,b in combos for n in a)),30)
        self.assertTrue(all(len(set(a))==5 and len(set(b))==2 for a,b in combos))

if __name__=='__main__':
    unittest.main()
