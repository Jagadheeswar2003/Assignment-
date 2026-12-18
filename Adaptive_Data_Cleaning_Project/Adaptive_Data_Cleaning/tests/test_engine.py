import unittest
import numpy as np
import pandas as pd
from src.engine import Cleaner, STRATEGIES, normalize, prepare, optimize, corrupt, build_pipeline

class EngineTests(unittest.TestCase):
    def test_normalization(self):
        d=normalize(pd.DataFrame({"TotalCharges":["  ","123.4"],"category":[" yes ",""]}))
        self.assertTrue(pd.isna(d.iloc[0,0]))
        self.assertEqual(d.iloc[1,0],123.4)
        self.assertEqual(d.iloc[0,1],"yes")
    def test_fit_only_statistics(self):
        clean=Cleaner().fit(pd.DataFrame({"x":[1.,3.,np.nan],"c":["a","a",None]}))
        t=clean.transform(pd.DataFrame({"x":[np.nan,5000.],"c":[None,"new"]}))
        self.assertEqual(t.iloc[0,0],2.)
        self.assertEqual(t.iloc[0,1],"a")
        self.assertEqual(t.iloc[1,0],5000.)
    def test_clipping(self):
        t=pd.DataFrame({"x":np.arange(100,dtype=float)})
        c=Cleaner(clip=True).fit(t)
        self.assertLess(c.transform(pd.DataFrame({"x":[10000.]})).iloc[0,0],100)
    def test_prepare(self):
        d=pd.DataFrame({"id":range(40),"x":range(40),"y":["No","Yes"]*20})
        d=pd.concat([d,d.iloc[:1]],ignore_index=True)
        X,y,m=prepare(d,"y",["id"])
        self.assertEqual(len(X),40);self.assertEqual(m["duplicates"],1)
        self.assertNotIn("id",X);self.assertEqual(y.sum(),20)
    def test_unseen_categories(self):
        X=pd.DataFrame({"n":range(20),"c":["a","b"]*10})
        y=np.array([0,1]*10)
        m=build_pipeline(STRATEGIES[0]).fit(X,y)
        self.assertEqual(m.predict(pd.DataFrame({"n":[22],"c":["unseen"]})).shape,(1,))
    def test_optimization(self):
        X=pd.DataFrame({"n":np.arange(80,dtype=float),"c":["a","b"]*40})
        y=pd.Series([0,1]*40)
        X=corrupt(X,.10,.02)
        r=optimize(X,y,strategies=STRATEGIES[:2])
        self.assertEqual(len(r["ranking"]),2)
        self.assertEqual(r["train_n"]+r["test_n"],80)
        self.assertFalse(r["cleaned"].isna().any().any())
        self.assertEqual(r["matrix"].sum(),r["test_n"])
if __name__=="__main__": unittest.main()
