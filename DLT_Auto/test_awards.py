from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import unittest
import awards as a
import ledger as l
import support as s

class Check(unittest.TestCase):
    def test_all_combinations(self):
        # row = number of front hits, column = number of back hits
        self.assertEqual([[a.LEVEL.get((i,j),0) for j in range(3)] for i in range(6)],
                        [[0,0,7],[0,0,7],[0,7,6],[7,6,5],[5,4,3],[3,2,1]])
    def test_known_draw(self):
        d=l.load(s.OUT)
        r=a.inspect(s.OUT,d,l.logs(s.OUT,d))[0]
        self.assertEqual((r['issue'],r['count'],r['total']),('26149',1,5))
        self.assertEqual([x['level'] for x in r['rows']],[0,0,0,0,7,0])
        self.assertEqual(r['rows'][4]['f'],[15,23,33])
        self.assertIn('七等奖',a.message(r))
    def test_notice(self):
        r=l.read(s.OUT/'awards.json')[0]
        with TemporaryDirectory() as tmp, patch.object(a.sys,'platform','darwin'),patch.object(a.subprocess,'run') as call:
            a.notify(Path(tmp),[dict(r,total=None)])
            call.assert_not_called()
            a.notify(Path(tmp),[r])
            a.notify(Path(tmp),[r])
            call.assert_called_once()
    def test_unverified_awards(self):
        d=l.load(s.OUT)
        with TemporaryDirectory() as tmp:
            r=a.inspect(Path(tmp),d,l.logs(s.OUT,d))[0]
            self.assertIsNone(r['total'])
            self.assertIn('待核',a.message(r))

if __name__=='__main__':unittest.main()
