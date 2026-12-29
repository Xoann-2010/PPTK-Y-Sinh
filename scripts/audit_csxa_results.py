"""Run from the project root with python -B scripts/audit_csxa_results.py.
Check saved predictions and optionally refit table classifiers with --refit.
The image networks are not retrained. No training files are overwritten.
"""
import sys,os
if '--refit' in sys.argv:
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[key]='1' if key!='OMP_NUM_THREADS' else '3'
from pathlib import Path
import numpy as np,pandas as pd,zipfile,json,openpyxl
from scipy.stats import binomtest,linregress,wilcoxon
from sklearn.metrics import f1_score,roc_auc_score
base=Path('data/raw/archives')
d=pd.read_csv('data/processed/full_dataset.csv')
with zipfile.ZipFile(base/'datasets-JSON.zip') as z:
 angles={}
 for j in z.namelist():
  if not j.endswith('.json'): continue
  p=json.loads(z.read(j))['shapes']
  m={s['label']:np.asarray(s['points'][0]) for s in p}
  assert len(m)==23 and 'C2 centroid' in m
  def slope(k):
   x,y=m[k+' bottom right']-m[k+' bottom left']
   return np.degrees(np.arctan2(y,x))
  angles[Path(j).stem+'.png']=slope('C2')-slope('C7')
w=openpyxl.load_workbook(base/'datasets.xlsx',read_only=True,data_only=True).active
rows=list(w.values)[2:]
x={int(r[0]):r for r in rows if r[0] is not None}
a=np.array([angles[i] for i in d.image_file])
y=np.array([x[int(i[:4])][106] for i in d.image_file])
print('max differences JSON vs Excel, JSON vs CSV:',abs(a-y).max(),abs(a-d.cobb_angle).max())
logs=Path('outputs/logs')
t=d[d.split=='test'].set_index('patient_id')
def preds(name):
 m=pd.read_csv(logs/('test_preds_'+name+'.csv'),index_col='patient_id')
 assert m.index.is_unique and set(m.index)==set(t.index)
 m=m.loc[t.index]
 assert (m.y_true==t.cobb_angle).all()
 return m
final=preds('week8_final_master')
assert (final.curvature_gt==t.curvature_type).all()
b=final.y_w8_cascade-final.y_true
r=preds('resnet18_mse').y_pred-final.y_true
u=preds('week7_cascade_full').y_w7_stage2_dual-final.y_true
for v in [r,u,b]:
 x1=v+final.y_true
 x2=final.y_true
 msr=2*((x1+x2)/2).var()
 msc=len(v)*v.mean()**2/2
 mse=v.var()/2
 icc=(msr-mse)/(msr+mse+2*(msc-mse)/len(v))
 print('MAE, median, ICC(2,1), n<=5, p(trend)',abs(v).mean(),abs(v).median(),icc,sum(abs(v)<=5),linregress((x1+x2)/2,v).pvalue)
print('bias LoA',b.mean(),b.mean()+np.array([-1,1])*1.96*b.std())
print('paired counts',pd.crosstab(abs(r)<=5,abs(b)<=5),'Wilcoxon',wilcoxon(abs(u),abs(b)).pvalue)
a1=sum((abs(r)>5)&(abs(b)<=5)); a2=sum((abs(r)<=5)&(abs(b)>5))
print('McNemar',binomtest(a1,a1+a2).pvalue)
labels=['Lordosis','Straight','S-shaped','Kyphosis']
y=np.array([labels.index(v) for v in t.curvature_type])
p=final[['prob_'+s+'_w8' for s in ['lordosis','straight','sshaped','kyphosis']]].values
pred=np.array([labels.index(v) for v in final.curvature_pred_w8])
print('correct, F1, macro AUC',sum(pred==y),f1_score(y,pred,average=None),roc_auc_score(y,p/p.sum(1,keepdims=True),multi_class='ovr'))
print('coverage',sum((final.pi95_mondrian_low<=final.y_true)&(final.y_true<=final.pi95_mondrian_high)))
print('max errors',abs(b).nlargest(2))

# Same fitting procedure as scripts/run_bonus_shap_ablation.py, with a G1+G6 arm.
def run_morphology_shap_and_group_ablation(tr_b: dict, vt_b: dict, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """
    Part B: Exact Multi-Class SHAP cho 26 đặc trưng cơ sinh học & Re-run HGB+MLP khi loại bỏ từng nhóm biến.
    Huấn luyện 100% trên Train (N=3.471 x 3 jitter), đánh giá mù trên Test (N=748).
    """
    y_tr = np.array([CURV_TO_IDX[str(c)] for c in train_df["curvature_type"]], dtype=np.int64)
    y_test = np.array([CURV_TO_IDX[str(c)] for c in test_df["curvature_type"]], dtype=np.int64)

    tr_coords = 0.40 * tr_b["cnx_coords_384"].astype(np.float64) + 0.60 * tr_b["r34_coords_384"].astype(np.float64)
    test_coords = (
        0.0136 * vt_b["test_s1_r34_coords"]
        + 0.5709 * vt_b["test_s2_r34_coords"]
        + 0.4155 * vt_b["test_s2_cnx_coords"]
    ).astype(np.float64)

    tr_cobb = 0.568 * tr_b["cnx_y_fus"] + 0.432 * tr_b["r34_y_fus"]
    test_cobb = 0.568 * vt_b["test_s2_cnx_fus"] + 0.432 * vt_b["test_s2_r34_fus"]
    tr_c26 = 0.568 * tr_b["cnx_y_c2c6"] + 0.432 * tr_b["r34_y_c2c6"]
    test_c26 = 0.568 * vt_b["test_s2_cnx_c2c6"] + 0.432 * vt_b["test_s2_r34_c2c6"]

    X_tr_clean, _ = extract_rich_biomech_features(tr_coords, tr_cobb, tr_c26)
    X_test, _ = extract_rich_biomech_features(test_coords, test_cobb, test_c26)

    rng = np.random.default_rng(42)
    aug_X, aug_y = [X_tr_clean], [y_tr]
    for _ in range(2):
        noisy_c = tr_coords + rng.normal(0.0, 0.50, size=tr_coords.shape)
        xa, _ = extract_rich_biomech_features(noisy_c, tr_cobb, tr_c26)
        aug_X.append(xa)
        aug_y.append(y_tr)
    X_tr_aug = np.vstack(aug_X)
    y_tr_aug = np.concatenate(aug_y)

    def _eval_feature_subset(idx_keep: list):
        Xtr_s = X_tr_aug[:, idx_keep]
        Xte_s = X_test[:, idx_keep]
        sc = StandardScaler().fit(Xtr_s)

        hgb = HistGradientBoostingClassifier(
            max_iter=260, max_depth=4, learning_rate=0.045, l2_regularization=2.5,
            min_samples_leaf=24, random_state=42,
        ).fit(Xtr_s, y_tr_aug)
        mlp = MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=0.8, max_iter=500,
            early_stopping=True, n_iter_no_change=20, random_state=42,
        ).fit(sc.transform(Xtr_s), y_tr_aug)

        p_te = 0.225 * hgb.predict_proba(Xte_s) + 0.775 * mlp.predict_proba(sc.transform(Xte_s))
        pred = np.argmax(p_te, axis=1)
        acc = float(accuracy_score(y_test, pred) * 100.0)
        f1_per = f1_score(y_test, pred, average=None, labels=[0, 1, 2, 3]) * 100.0
        auc = float(roc_auc_score(y_test, p_te, multi_class="ovr", average="macro") * 100.0)
        return {
            "acc": acc,
            "mf1": float(f1_per.mean()),
            "kappa": float(cohen_kappa_score(y_test, pred)),
            "auc": auc,
            "f1_lor": float(f1_per[0]),
            "f1_str": float(f1_per[1]),
            "f1_s": float(f1_per[2]),
            "f1_kyp": float(f1_per[3]),
        }
    return _eval_feature_subset

if '--refit' in sys.argv:
    sys.path.insert(0,str(Path.cwd()))
    from scripts.run_bonus_shap_ablation import (CURV_TO_IDX,extract_rich_biomech_features,
        HistGradientBoostingClassifier,MLPClassifier,StandardScaler,accuracy_score,cohen_kappa_score)
    tr,va,te=[pd.read_csv(f"data/processed/{i}.csv") for i in ("train","val","test")]
    a,b=[np.load(f"data/raw/cache_roi_week7/stage2_{i}_week8.npz") for i in ("train_morph","val_test_tta3")]
    import pickletools
    with zipfile.ZipFile('data/raw/cache_roi_week7/stage2_train_morph_week8.npz') as archive:
        raw=archive.read('patient_ids.npy').split(b'\n',1)[1]
    ids=[v for op,v,_ in pickletools.genops(raw) if isinstance(v,str) and v.startswith('P_')]
    assert ids==list(tr.patient_id)
    run=run_morphology_shap_and_group_ablation(a,b,tr,va,te)
    res=[]
    for name,ids in [('G1+G6',[0,2,20,21,22,23,24,25]),('Full',list(range(26))),('Drop G5',list(range(15))+list(range(20,26))),('Drop G6',list(range(20)))]:
        r=dict(model=name,**run(ids))
        print(r,flush=True)
        res.append(r)
    pd.DataFrame(res).to_csv("reports/TongKet/Doi_chieu_G1_G6.csv",index=False)
