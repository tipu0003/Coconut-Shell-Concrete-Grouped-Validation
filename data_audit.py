from pathlib import Path
import pandas as pd,numpy as np
O=Path(__file__).resolve().parent
def audit():
    D=pd.read_csv(O/'experimental_means_sd.csv')
    E=pd.read_csv(O/'external_reported_means.csv')
    r=[]
    for name,d in [('Experimental',D),('Yerramala and Ramachandrudu (2012)',E)]:
        x=d[['nominal_replacement_pct','age_days']].to_numpy()
        pairs=np.triu((abs(x[:,None,0]-x[None,:,0])<=.5)&(abs(x[:,None,1]-x[None,:,1])<=.5),1)
        r.append(dict(source=name,records=len(d),distinct_mix_age_keys=len(d.drop_duplicates(['mix','age_days'])),exact_duplicate_keys=int(d.duplicated(['mix','age_days']).sum()),near_duplicate_pairs_within_source=int(pairs.sum())))
    a=pd.DataFrame(r);a.to_csv(O/'data_audit.csv',index=False)
    m=D.merge(E,on=['nominal_replacement_pct','age_days']);print(a.to_string(index=False));print('Cross-source matched nominal predictors:',len(m))
    assert len(m)==6 and (a.exact_duplicate_keys==0).all() and (a.near_duplicate_pairs_within_source==0).all()
if __name__=='__main__':audit()
