"""Offline numerical checks and end-to-end smoke tests. Run python test_pipeline.py."""
import os
os.environ.setdefault('LOKY_MAX_CPU_COUNT','1')
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import fowlkes_mallows_score,normalized_mutual_info_score
from sklearn.cluster import AffinityPropagation
from src.dataset import distances, scores, load
from src.model import sweep,direct,decode,MEGA
from src.train import fit_saved,preflight
from src.evaluate import metrics
from src.baselines import ap


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=yaml.safe_load(Path('config.yaml').read_text())
        x,cls.y,_=load('zkc',cls.cfg)
        cls.s=scores(distances(x,'jaccard'))

    def test_inputs(self):
        for name,spec in self.cfg['datasets'].items():
            x,y,ids=load(name,self.cfg,True)
            self.assertEqual(x.shape,(len(ids),spec['width']))
            self.assertEqual(len(np.unique(y)),spec['classes'])
            if name=='zkc':
                self.assertEqual(x.sum(),156)
        for metric in ['jaccard','cosine']:
            d=distances(np.array([[0.,0],[0.,0],[1.,0]]),metric)
            np.testing.assert_equal(d,[[0,0,1],[0,0,1],[1,1,0]])
        with self.assertRaises(MemoryError):
            preflight(100000,self.cfg)

    def test_raw_loaders(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            cfg=dict(self.cfg,data_dir=folder)
            (root/'diabetic_data.csv').write_text(
                'readmitted,encounter_id,patient_nbr,race,age,num\nNO,12,34,?,adult,3\n<30,14,42,B,adult,?\n')
            x,y,_=load('diabetes',cfg)
            self.assertEqual(x.shape,(2,4))
            self.assertEqual(len(set(y)),2)
            (root/'sensor_readings_24.data').write_text(('1,'*24+'Forward\n')*3)
            self.assertEqual(load('wfrn',cfg)[0].shape,(3,24))
            for part in ('train','test'):
                sub=root/'UCI HAR Dataset'/part
                sub.mkdir(parents=True)
                np.savetxt(sub/f'X_{part}.txt',np.ones((2,561)))
                np.savetxt(sub/f'y_{part}.txt',[1,2])
            self.assertEqual(load('har',cfg)[0].shape,(4,561))

    def test_updates(self):
        rng=np.random.default_rng(7)
        for mode in ['frozen','inplace']+(['native'] if Path('src/mega_fast.so').is_file() else []):
            b=np.full((2,2),.5)
            np.testing.assert_allclose(
                sweep(b,np.array([[0,.5],[.5,0]]),mode),b)
            for n in [2,3,7,21]:
                for z in [rng.random((n,n)),rng.choice([0,.2,.7,1.],size=(n,n))]:
                    s=rng.random(z.shape)
                    for _ in range(3):
                        new=sweep(z,s,mode)
                        np.testing.assert_allclose(new,direct(z,s,'inplace' if mode=='native' else mode),atol=2e-14,rtol=0)
                        z=new
            with self.assertRaises(ValueError):
                sweep(b,np.full((2,2),-10.),mode)

    def test_decode(self):
        b=np.full((4,4),.5)
        np.testing.assert_equal(decode(b)[1],np.arange(4))
        np.testing.assert_equal(decode(b,k=2)[1],[0,1,0,0])
        np.testing.assert_equal(decode(b,.6)[1],[-1]*4)
        self.assertTrue(np.isnan(metrics(np.arange(4),decode(b,.6)[1])['f1']))

    def test_metrics(self):
        y=np.array([0,0,0,1])
        z=np.array([0,0,1,1])
        m=metrics(y,z)
        self.assertAlmostEqual(m['f1'],23/30)
        self.assertAlmostEqual(m['fmi'],1/np.sqrt(6))
        self.assertAlmostEqual(m['fmi'],fowlkes_mallows_score(y,z))
        self.assertAlmostEqual(m['nmi'],normalized_mutual_info_score(y,z))
        for value in metrics(y,1-y).values():
            self.assertAlmostEqual(value,1.)

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            fit_saved(self.s,MEGA(max_iter=1,init='random'),out)
            a=fit_saved(self.s,MEGA(max_iter=8,init='random'),out,True)
            b=MEGA(max_iter=8,init='random').fit(self.s)
            np.testing.assert_equal(a.marginals_,b.marginals_)
            self.assertEqual(a.n_iter_,b.n_iter_)
            with self.assertRaises(ValueError):
                fit_saved(self.s+1,MEGA(init='random'),out,True)

    def test_ap(self):
        x=np.array([[0.],[.1],[.35],[5.],[5.15],[5.42]])
        s=-distances(x,'euclidean')**2
        for z in ap(s,-1.,.7,150):
            pass
        ref=AffinityPropagation(affinity='precomputed',preference=-1.,
                                damping=.7,random_state=42).fit_predict(s)
        self.assertEqual(len(set(z)),2)
        np.testing.assert_equal(z[:,None]==z,ref[:,None]==ref)

    def test_experiments(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            subprocess.run([sys.executable,'-m','src.evaluate','--quick','--dummy',
                            '--dataset','all','--out',folder],check=True)
            df=pd.read_csv(out/'scores.csv')
            self.assertEqual(set(df.dataset),set(self.cfg['datasets']))
            self.assertEqual(set(df.experiment),set(range(1,6)))
            for v in ['f1','fmi','nmi']:
                self.assertTrue(df[v].dropna().between(-1e-10,1+1e-10).all())
            for num in range(5,10):
                self.assertGreater((out/f'figure_{num}.png').stat().st_size,5000)


if __name__=='__main__':
    unittest.main(verbosity=2)
