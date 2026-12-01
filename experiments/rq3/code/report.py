import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, confusion_matrix
from common import ROOT, config, rows, save_json
from metrics import METRICS, threshold, metrics, bootstrap, paired_compare
from export_word import export


def report():
    cfg = config()
    expected = {(n,s) for n in cfg['encoders'] for s in cfg['seeds']}
    out = ROOT / 'reports'
    out.mkdir(exist_ok=True)
    records, predictions = [], {}
    truth = rows()
    for name,seed in sorted(expected):
        folder = ROOT / f'runs/{name}_s{seed}'
        done = json.loads((folder/'complete.json').read_text())
        assert done['complete'] and not done['smoke_test']
        val = pd.read_csv(folder/'val.csv',dtype={'wsi_id':str})
        test = pd.read_csv(folder/'test.csv',dtype={'wsi_id':str})
        for split,df in [('val',val),('test',test)]:
            ref = truth[truth.split==split].set_index('roi_id').loc[df.roi_id]
            assert df.roi_id.is_unique and set(df.roi_id)==set(truth[truth.split==split].roi_id)
            assert np.array_equal(ref.label,df.label) and np.array_equal(ref.wsi_id,df.wsi_id)
            assert np.isfinite(df.probability).all() and df.probability.between(0,1).all()
        cut = threshold(val)
        score = metrics(test.label.to_numpy(),test.probability.to_numpy(),cut)
        ci = bootstrap(test,cut)
        save_json(folder/'metrics.json',dict(threshold=cut,test=score,CI95_WSI_bootstrap=ci))
        records.append(dict(encoder=name,seed=seed,val_AUROC=roc_auc_score(val.label,val.probability),threshold=cut,**score,training_s=done['training_s']))
        predictions[name,seed] = test
        test['prediction'] = (test.probability>=cut).astype(int)
        test[test.prediction!=test.label].to_csv(folder/'errors.csv',index=False)
        pd.DataFrame(confusion_matrix(test.label,test.prediction,labels=[0,1])).to_csv(folder/'confusion.csv',index=False)
        history = pd.read_csv(folder/'history.csv')
        fig,ax=plt.subplots();ax.plot(history.epoch,history.val_auroc);ax.set(xlabel='Epoch',ylabel='Validation AUROC');fig.tight_layout();fig.savefig(folder/'learning.png');plt.close(fig)
    table = pd.DataFrame(records)
    assert len(table)==35 and len(table[['encoder','seed']].drop_duplicates())==35
    table.to_csv(out/'metrics_per_seed.csv',index=False)
    summary = table.groupby('encoder')[['val_AUROC']+METRICS].agg(['mean','std'])
    summary.to_csv(out/'metrics_summary.csv')
    ranked = summary[('val_AUROC','mean')].sort_values(ascending=False).index.tolist()
    pairs = {f'{n}_minus_resnet50_s{s}':paired_compare(predictions[n,s],predictions['resnet50',s])
             for n in cfg['encoders'] if n!='resnet50' for s in cfg['seeds']}
    save_json(out/'comparisons.json',pairs)
    for curve in ['roc','pr']:
        fig,ax=plt.subplots(figsize=(8,6))
        for i,name in enumerate(ranked):
            for j,seed in enumerate(cfg['seeds']):
                df=predictions[name,seed]
                if curve=='roc': x,y,_=roc_curve(df.label,df.probability)
                else: y,x,_=precision_recall_curve(df.label,df.probability)
                ax.plot(x,y,color=f'C{i}',alpha=.45,label=name if j==0 else None)
        ax.set(xlabel='FPR' if curve=='roc' else 'Recall',ylabel='TPR' if curve=='roc' else 'Precision');ax.legend();fig.tight_layout();fig.savefig(out/f'{curve}.png',dpi=160);plt.close(fig)
    lines=['# Báo cáo RQ3','','## 1. Thí nghiệm','','7 frozen encoder, native inference preprocessing, corrected TransMIL; 5 seed 42–46. Giữ split v2 và đủ 25 patch. Không augmentation, stain normalization hoặc tissue filtering. FP32, không AMP.','','So sánh encoder kèm preprocessing riêng của checkpoint; không tách riêng ảnh hưởng kiến trúc. ResNet-50 được encode/train lại theo native preprocessing.','','## 2. Kết quả test','','Mean ± sample SD của 5 seed. AUPRC dùng average precision.','','| Encoder | '+' | '.join(METRICS)+' |','|---|'+'---:|'*len(METRICS)]
    for name in ranked:
        lines.append('| '+name+' | '+' | '.join(f'{summary.loc[name,(m,"mean")]:.4f} ± {summary.loc[name,(m,"std")]:.4f}' for m in METRICS)+' |')
    lines += ['','## 3. So sánh','','So sánh từng encoder với native ResNet-50 được định trước; CI 95% dùng 2.000 WSI-cluster bootstrap samples mỗi seed, xem comparisons.json. DeLong và p-value chỉ thăm dò, chưa điều chỉnh multiple comparisons. Không suy diễn superiority chỉ từ thứ hạng mean. SD giữa seed và CI theo WSI phản ánh hai nguồn biến thiên khác nhau.','','## 4. Kết luận','',f'Chọn **{ranked[0]}** theo mean validation AUROC. Test chỉ báo cáo sau khi chọn checkpoint và threshold trên validation.','','Kết luận giới hạn ở CAMEL/split v2. Chưa xác minh độc lập theo patient hoặc trên dataset ngoài.']
    (out/'RQ3_REPORT.md').write_text('\n'.join(lines),encoding='utf-8-sig')
    export(out/'RQ3_REPORT.md')
    save_json(out/'status.json',dict(complete=True,runs=35,selected_by_validation=ranked[0]))


if __name__=='__main__':
    report()
