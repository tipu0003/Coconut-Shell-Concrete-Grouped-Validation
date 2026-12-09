"""Reproduce the grouped within-programme and independent-study evaluations.
Source data are reported mix-age MEANS, not reconstructed specimen observations.
Run with the pinned packages in requirements.txt.
"""
from pathlib import Path
import json, warnings
import numpy as np
import pandas as pd
from scipy.stats import f
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score
from sklearn.exceptions import ConvergenceWarning
from xgboost import XGBRegressor, DMatrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
warnings.filterwarnings('ignore',category=ConvergenceWarning)
O=Path(__file__).resolve().parent
targets=['CS','FS','STS']
ages=[7,14,28]; repl=[0,10,20,30]
means={'CS':[[17.30,20.70,25.23],[13.23,21.77,26.23],[11.20,15.77,22.77],[10.53,13.40,16.90]],'FS':[[1.37,2.44,2.94],[1.60,2.72,3.15],[1.52,2.55,2.77],[1.33,1.80,2.22]],'STS':[[1.44,1.73,2.49],[1.53,1.66,2.46],[1.11,1.24,2.33],[.89,1.13,1.78]]}
sds={'CS':[[.42,.36,.50],[.45,.80,.21],[.46,.55,.21],[.21,.20,.26]],'FS':[[.06,.03,.06],[.03,.05,.05],[.04,.05,.01],[.03,.04,.06]],'STS':[[.03,.06,.03],[.03,.02,.02],[.02,.06,.04],[.06,.04,.02]]}
D=pd.DataFrame([dict(mix=f'CS{r}',nominal_replacement_pct=r,age_days=a,**{t:means[t][i][j] for t in targets},**{t+'_SD':sds[t][i][j] for t in targets}) for i,r in enumerate(repl) for j,a in enumerate(ages)])
D.to_csv(O/'experimental_means_sd.csv',index=False)
# Yerramala & Ramachandrudu (2012), Tables 3 and 4, pp. 30–31.
# OPC-only M1–M4, 7 and 28 days; FS not reported.
E=pd.DataFrame([dict(source='Yerramala and Ramachandrudu (2012)',source_table='Tables 3 and 4, pp. 30–31',mix=f'M{i+1}',nominal_replacement_pct=r,age_days=a,CS=cs[j],FS=np.nan,STS=sts[j],CA_kg_m3=1170*(1-r/100),shell_kg_m3=1170*r/100,cement_kg_m3=300,fine_aggregate_kg_m3=750,free_wc=.6) for i,(r,cs,sts) in enumerate([(0,[11.11,22.33],[.76,2.39]),(10,[5.16,13.56],[.95,1.51]),(15,[7.29,12.56],[.95,1.35]),(20,[7.82,9.33],[.76,1.15])]) for j,a in enumerate([7,28])])
E.to_csv(O/'external_reported_means.csv',index=False)
F=['nominal_replacement_pct','age_days'];X=D[F];groups=D.mix
assert not D.duplicated(['mix','age_days']).any() and not E.duplicated(['mix','age_days']).any()
models={'LR':(LinearRegression(),{}),'SVM':(SVR(kernel='rbf'),{'C':[1,10,100],'gamma':['scale',.1],'epsilon':[.01,.1]}),'DT':(DecisionTreeRegressor(random_state=42),{'max_depth':[1,2,3],'min_samples_leaf':[1,2]}),'RF':(RandomForestRegressor(random_state=42,n_jobs=1,n_estimators=50),{'max_depth':[2,4],'min_samples_leaf':[1,2]}),'GB':(GradientBoostingRegressor(random_state=42,n_estimators=50),{'learning_rate':[.05,.1],'max_depth':[1,2]}),'XGBoost':(XGBRegressor(random_state=42,n_jobs=1,objective='reg:squarederror',verbosity=0,n_estimators=50),{'learning_rate':[.05,.1],'max_depth':[1,2]}),'MLP':(MLPRegressor(random_state=42,solver='lbfgs',max_iter=1000),{'hidden_layer_sizes':[(8,),(16,),(8,8)],'alpha':[.01,.1]})}
(O/'hyperparameter_grids.json').write_text(json.dumps({k:v[1] for k,v in models.items()},indent=2))
def search(name,k):
    model,grid=models[name]
    return GridSearchCV(Pipeline([('scale',MinMaxScaler()),('model',model)]),{'model__'+k:v for k,v in grid.items()},cv=GroupKFold(n_splits=k),scoring='neg_mean_squared_error',n_jobs=1,error_score='raise')
def score(y,p,t,n):
    e=p-np.asarray(y);mse=np.mean(e**2)
    return dict(target=t,model=n,n=len(e),R2=r2_score(y,p),MSE=mse,RMSE=np.sqrt(mse),MAE=np.mean(abs(e)),MAPE_pct=100*np.mean(abs(e/np.asarray(y))),bias=np.mean(e))
def rows(d,t,n,p):
    return [dict(target=t,model=n,mix=d.mix.iloc[i],age_days=d.age_days.iloc[i],nominal_replacement_pct=d.nominal_replacement_pct.iloc[i],actual=y,predicted=yh,residual=yh-y) for i,(y,yh) in enumerate(zip(d[t],p))]
metrics=[];pred=[];params=[];shap=[]
for t in targets:
    for n in models:
        p=np.zeros(len(D))
        for tr,te in LeaveOneGroupOut().split(X,D[t],groups):
            assert not set(groups.iloc[tr])&set(groups.iloc[te])
            cv=search(n,3);cv.fit(X.iloc[tr],D[t].iloc[tr],groups=groups.iloc[tr]);p[te]=cv.predict(X.iloc[te])
            params.append(dict(target=t,model=n,held_out_mix=groups.iloc[te[0]],best_params=json.dumps(cv.best_params_),inner_cv_mse=-cv.best_score_))
            if n=='XGBoost':
                fit=cv.best_estimator_;s=fit.named_steps['model'].get_booster().predict(DMatrix(fit.named_steps['scale'].transform(X.iloc[te])),pred_contribs=True)
                assert np.allclose(s.sum(axis=1),p[te],atol=1e-4)
                for idx,row in zip(te,s):shap.append(dict(target=t,mix=groups.iloc[idx],age_days=D.age_days.iloc[idx],replacement_shap=row[0],age_shap=row[1],bias=row[2]))
        metrics.append(score(D[t],p,t,n));pred.extend(rows(D,t,n,p))
    print('Completed within-programme:',t,flush=True)
M=pd.DataFrame(metrics)
for t,g in M.groupby('target'):
    v=g[['R2','MSE','RMSE','MAE','MAPE_pct']].copy();v['R2']=1-v['R2'];z=(v-v.min()).div((v.max()-v.min()).replace(0,np.nan)).fillna(0);M.loc[g.index,'CPI']=z.mean(axis=1)
M.to_csv(O/'grouped_metrics.csv',index=False);P=pd.DataFrame(pred);P.to_csv(O/'grouped_predictions.csv',index=False);pd.DataFrame(params).to_csv(O/'grouped_selected_parameters.csv',index=False)
S=pd.DataFrame(shap);S.to_csv(O/'heldout_xgboost_shap.csv',index=False);S.groupby('target')[['replacement_shap','age_shap']].agg(lambda v:abs(v).mean()).to_csv(O/'mean_absolute_shap.csv')
P['replacement_band']=np.where(P.nominal_replacement_pct<=10,'0–10%','20–30%');P.groupby(['target','model','replacement_band']).residual.agg(n='count',bias='mean',MAE=lambda x:abs(x).mean(),RMSE=lambda x:np.sqrt(np.mean(x*x))).to_csv(O/'replacement_band_errors.csv')
em=[];ep=[];ec=[]
for t in ['CS','STS']:
    for n in models:
        cv=search(n,4);cv.fit(X,D[t],groups=groups);p=cv.predict(E[F]);em.append(score(E[t],p,t,n));ep.extend(rows(E,t,n,p));ec.append(dict(target=t,model=n,best_params=json.dumps(cv.best_params_),inner_cv_mse=-cv.best_score_))
EM=pd.DataFrame(em);EP=pd.DataFrame(ep);EM.to_csv(O/'external_metrics.csv',index=False);EP.to_csv(O/'external_predictions.csv',index=False);pd.DataFrame(ec).to_csv(O/'external_selected_parameters.csv',index=False)
an=[]
for t in targets:
    y=D[t].values.reshape(4,3);g=y.mean();sse=2*np.sum(np.array(sds[t])**2)
    for effect,df,ss in [('Replacement',3,9*np.sum((y.mean(axis=1)-g)**2)),('Age',2,12*np.sum((y.mean(axis=0)-g)**2)),('Replacement × age',6,3*np.sum((y-y.mean(axis=1)[:,None]-y.mean(axis=0)+g)**2))]:
        ff=(ss/df)/(sse/24);an.append(dict(target=t,effect=effect,df=df,F=ff,p=f.sf(ff,df,24)))
pd.DataFrame(an).to_csv(O/'summary_anova.csv',index=False)
assert np.allclose(M.RMSE**2,M.MSE) and np.allclose(EM.RMSE**2,EM.MSE)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
colors=['#21618C','#D68D36','#438C77','#9B5988'];names={'CS':'Compressive strength','FS':'Flexural strength','STS':'Split tensile strength'}
def save(fig,name):
    fig.savefig(O/name,dpi=300,bbox_inches='tight',facecolor='white');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,3.2));ax.set(xlim=(0,10),ylim=(0,4));ax.axis('off')
for x,y,w,h,title,sub,c in [(0.15,2.35,2.75,1.28,'Experimental data','4 mixtures × 3 ages\n12 mean records','#E3F0F6'),(3.6,2.35,2.8,1.28,'Nested group validation','Outer: hold one mix out\nInner: 3-fold grouped CV','#E4F2E9'),(7.08,2.35,2.75,1.28,'Out-of-fold evaluation','7 regressors × 3 targets\nMetrics, residuals, SHAP','#F8ECD9'),(0.15,.25,2.75,1.28,'Published test set','Yerramala & Ramachandrudu\n8 records; CS and STS','#E3F0F6'),(3.6,.25,2.8,1.28,'Final model fit','4-fold grouped grid search\n12 experimental records','#E4F2E9'),(7.08,.25,2.75,1.28,'External evaluation','No fitting to literature data\nCS and STS errors','#F8ECD9')]:
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=.12',facecolor=c,edgecolor='#546B79'));ax.text(x+w/2,y+.91,title,ha='center',weight='bold',fontsize=10);ax.text(x+w/2,y+.43,sub,ha='center',va='center',fontsize=8.8)
for x1,x2 in [(2.9,3.6),(6.4,7.08)]:ax.annotate('',xy=(x2-.03,2.99),xytext=(x1+.03,2.99),arrowprops={'arrowstyle':'->','color':'#546B79','lw':1.5})
ax.annotate('',xy=(5,1.57),xytext=(5,2.31),arrowprops={'arrowstyle':'->','color':'#546B79','lw':1.5});ax.annotate('',xy=(7.05,.89),xytext=(6.43,.89),arrowprops={'arrowstyle':'->','color':'#546B79','lw':1.5});ax.plot([1.53,1.53,8.45],[.24,.08,.08],color='#546B79',lw=1.2);ax.annotate('',xy=(8.45,.25),xytext=(8.45,.08),arrowprops={'arrowstyle':'->','color':'#546B79'});save(fig,'Fig08_workflow.png')
fig,ax=plt.subplots(figsize=(8.6,2.8));ax.set(xlim=(0,7.1),ylim=(0,5.3));ax.axis('off')
for j,r in enumerate(repl):ax.text(2+j,4.85,f'CS{r}',ha='center',weight='bold')
for i,r in enumerate(repl):
    y=3.9-i*.83;ax.text(.75,y+.27,f'Outer fold {i+1}',ha='center',va='center',fontsize=9)
    for j in range(4):
        hold=i==j;ax.add_patch(FancyBboxPatch((1.58+j,y),.84,.55,boxstyle='round,pad=.02',facecolor='#D99145' if hold else '#6099B8',edgecolor='white'));ax.text(2+j,y+.275,'Test' if hold else 'Train',ha='center',va='center',color='white',fontsize=9)
    ax.text(6.25,y+.275,'3 inner folds',ha='center',va='center',fontsize=8.5)
ax.text(3.55,.4,'Each mixture contributes all three curing ages to one group.',ha='center',fontsize=9.5);save(fig,'Fig09_nested_groups.png')
for t,num in [('CS',10),('FS',11),('STS',12)]:
    fig,ax=plt.subplots(figsize=(6.5,3.5));x=np.arange(4);w=.23
    for j,age in enumerate(ages):
        z=D[D.age_days==age];ax.bar(x+(j-1)*w,z[t],width=w,yerr=z[t+'_SD'],capsize=3,label=f'{age} days',color=colors[j],edgecolor='white',linewidth=.4)
    ax.set_xticks(x,[f'CS{r}' for r in repl]);ax.set(xlabel='Mixture',ylabel=f'{names[t]} (MPa)');ax.set_ylim(0,1.20*max(D[t]+D[t+'_SD']));ax.legend(frameon=False,ncol=3,loc='upper left');ax.grid(axis='y',alpha=.18);save(fig,f'Fig{num:02d}_{t}_experimental.png')
for t,num in [('STS',13),('FS',14),('CS',15)]:
    fig,axs=plt.subplots(2,4,figsize=(10,5.1),layout='constrained');z=P[P.target==t];lo=min(z.actual.min(),z.predicted.min());hi=max(z.actual.max(),z.predicted.max());d=(hi-lo)*.07;lims=[lo-d,hi+d]
    for ax,n in zip(axs.flat,models):
        v=z[z.model==n];ax.plot(lims,lims,'--',lw=.8,c='#747474')
        for color,(mix,q) in zip(colors,v.groupby('mix')):ax.scatter(q.actual,q.predicted,c=color,s=25,edgecolor='white',linewidth=.25,label=mix)
        ax.set(xlim=lims,ylim=lims,title=f'{n} | R²={M[(M.target==t)&(M.model==n)].R2.iloc[0]:.2f}',xlabel='Measured (MPa)',ylabel='Predicted (MPa)');ax.tick_params(labelsize=8)
    ax=axs.flat[-1];v=z[z.model=='XGBoost'];ax.axhline(0,c='#747474',ls='--',lw=.9)
    for color,(mix,q) in zip(colors,v.groupby('mix')):ax.scatter(q.predicted,q.residual,c=color,s=25,edgecolor='white',linewidth=.25,label=mix)
    ax.set(title='XGBoost residuals',xlabel='Predicted (MPa)',ylabel='Error (MPa)');ax.tick_params(labelsize=8)
    handles,labels=axs.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=4,frameon=False,fontsize=9);save(fig,f'Fig{num:02d}_{t}_parity.png')
fig,axs=plt.subplots(1,2,figsize=(7.5,3.5),layout='constrained')
for ax,t,n in zip(axs,['CS','STS'],['SVM','MLP']):
    v=EP[(EP.target==t)&(EP.model==n)];a0=min(v.actual.min(),v.predicted.min());a1=max(v.actual.max(),v.predicted.max());ax.plot([a0,a1],[a0,a1],'--',c='gray',lw=1)
    for c,(age,q) in zip(colors,v.groupby('age_days')):ax.scatter(q.actual,q.predicted,c=c,s=44,label=f'{age} days')
    ax.set(xlabel='Published strength (MPa)',ylabel='Predicted strength (MPa)',title=f'{t}: {n}');ax.legend(frameon=False);ax.grid(alpha=.15)
save(fig,'Fig16_external_parity.png')
fig,axs=plt.subplots(1,3,figsize=(8.5,3),layout='constrained')
for ax,t in zip(axs,targets):
    v=S[S.target==t];m=[abs(v.replacement_shap).mean(),abs(v.age_shap).mean()];ax.barh([0,1],m,color=[colors[1],colors[0]],height=.48);ax.set_yticks([0,1],['Replacement','Age']);ax.set(title=t,xlabel='Mean |SHAP| (MPa)');ax.set_xlim(0,max(m)*1.25);ax.grid(axis='x',alpha=.17)
    for j,k in enumerate(m):ax.text(k,j,f' {k:.3f}',va='center',fontsize=9)
save(fig,'Fig17_shap.png')
print(M.round(4).to_string(index=False));print(EM.round(4).to_string(index=False));print('ALL CHECKS PASSED',flush=True)
