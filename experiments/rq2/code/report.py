import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve,roc_auc_score,confusion_matrix
from common import ROOT,save_json
from rq1_evaluate import threshold,metrics,bootstrap,paired_compare,METRICS
import mlflow


def report():
    out=ROOT/'reports';out.mkdir(exist_ok=True)
    scores=[];predictions={};configs={}
    for marker in sorted((ROOT/'runs').glob('*/complete.json')):
        folder=marker.parent
        cfg=json.loads((folder/'config.json').read_text())
        val=pd.read_csv(folder/'val.csv',dtype={'wsi_id':str})
        test=pd.read_csv(folder/'test.csv',dtype={'wsi_id':str})
        cut=threshold(val);score=metrics(test.label.to_numpy(),test.probability.to_numpy(),cut)
        ci=bootstrap(test,cut)
        save_json(folder/'metrics.json',dict(threshold=cut,test=score,CI95_WSI_bootstrap=ci))
        done=json.loads(marker.read_text())
        row=dict(model=cfg['branch'],seed=cfg['seed'],val_AUROC=roc_auc_score(val.label,val.probability),threshold=cut,**score,
                 training_s=done['training_s'],peak_vram_mib=done['peak_vram_mib'])
        for k in METRICS:row[k+'_CI_low'],row[k+'_CI_high']=ci[k]
        scores.append(row);predictions[(cfg['branch'],cfg['seed'])]=test;configs[cfg['branch']]=cfg
        test['prediction']=(test.probability>=cut).astype(int)
        test['confidence']=np.maximum(test.probability,1-test.probability)
        test[test.label!=test.prediction].sort_values('confidence',ascending=False).to_csv(folder/'errors.csv',index=False)
        pd.DataFrame(confusion_matrix(test.label,test.prediction,labels=[0,1]),index=['true_normal','true_adenoma'],columns=['pred_normal','pred_adenoma']).to_csv(folder/'confusion.csv')
        hist=pd.read_csv(folder/'history.csv')
        fig,ax=plt.subplots();ax.plot(hist.epoch,hist.val_auroc);ax.set(xlabel='Epoch',ylabel='Validation AUROC');fig.tight_layout();fig.savefig(folder/'learning.png');plt.close(fig)
        mlflow.set_tracking_uri((ROOT/'mlruns').as_uri())
        with mlflow.start_run(run_id=done['mlflow_run_id']):
            mlflow.log_metrics({'test_'+k:v for k,v in score.items()});mlflow.log_metric('decision_threshold',cut)
            mlflow.log_artifact(str(folder/'metrics.json'))
    table=pd.DataFrame(scores);assert len(table)==25
    table.to_csv(out/'metrics_per_seed.csv',index=False)
    summary=table.groupby('model')[['val_AUROC']+METRICS].agg(['mean','std'])
    summary.to_csv(out/'metrics_summary.csv')
    ranked=summary[('val_AUROC','mean')].sort_values(ascending=False).index.tolist()
    comparisons={}
    for model in ['mean','max','clam','transmil']:
        for seed in range(42,47):
            comparisons[f'{model}_minus_abmil_s{seed}']=paired_compare(predictions[(model,seed)],predictions[('abmil',seed)])
    if ranked[0]!='abmil' and ranked[1]!='abmil':
        for seed in range(42,47):comparisons[f'leading_s{seed}']=dict(model_a=ranked[0],model_b=ranked[1],**paired_compare(predictions[(ranked[0],seed)],predictions[(ranked[1],seed)]))
    save_json(out/'comparisons.json',comparisons)
    for curve in ['roc','pr']:
        fig,ax=plt.subplots(figsize=(8,6))
        for i,model in enumerate(ranked):
            for j,seed in enumerate(range(42,47)):
                df=predictions[(model,seed)]
                if curve=='roc':x,y,_=roc_curve(df.label,df.probability)
                else:y,x,_=precision_recall_curve(df.label,df.probability)
                ax.plot(x,y,color=f'C{i}',alpha=.5,label=model if j==0 else None)
        ax.set(xlabel='False positive rate' if curve=='roc' else 'Recall',ylabel='True positive rate' if curve=='roc' else 'Precision');ax.legend();fig.tight_layout();fig.savefig(out/(curve+'.png'),dpi=160);plt.close(fig)
    lines=['# Báo cáo RQ2','','## 1. Thí nghiệm','','So sánh Mean, Max, gated ABMIL, CLAM-SB và TransMIL; mỗi cấu hình 5 seed (42–46). Dùng cùng frozen ResNet-50 features, 25 patch, split v2 và không augmentation/stain normalization/tissue filtering. Ba lượt ABMIL 42–44 tái sử dụng từ E1 sau khi kiểm tra cấu hình; 22 lượt còn lại chạy mới.','','CLAM-SB dùng k=3, bag loss ×0.7 + instance loss ×0.3, không subtyping. TransMIL giữ Nyström attention và PPEG, input 2048 chiều; 16 landmarks cho bag 25 patch + CLS. Mean/Max pooling được áp dụng sau projection 2048→512. Các khác biệt kiến trúc và loss là một phần của phương pháp, không chỉ thay thao tác pooling.','','## 2. Kết quả test','','Mean ± sample standard deviation của 5 seed. Checkpoint và threshold chọn trên validation; test chỉ dùng để báo cáo.','','| Model | AUROC | AUPRC | F1 | Sensitivity | Specificity | Accuracy |','|---|---:|---:|---:|---:|---:|---:|']
    lines[lines.index('## 2. Kết quả test'):lines.index('## 2. Kết quả test')]=['Nyström pinv initialization được tính riêng theo từng bag để giữ đúng hành vi reference khi batch size = 1 và tránh phụ thuộc ROI khác trong batch. Cả 5 seed TransMIL được chạy lại sau khi phát hiện vấn đề số học này. Các lượt trước được lưu riêng, không dùng để chọn kết quả; 20 lượt còn lại giữ nguyên.','']
    for model in ranked:lines.append('| '+model+' | '+' | '.join(f'{summary.loc[model,(k,"mean")]:.4f} ± {summary.loc[model,(k,"std")]:.4f}' for k in METRICS)+' |')
    lines+=['','## 3. So sánh','','So sánh từng phương pháp với ABMIL được định trước; CI 95% dùng 2.000 bootstrap samples theo WSI. Các kiểm định nhiều cặp có tính thăm dò, p-value chưa điều chỉnh multiple comparisons. DeLong chỉ tham khảo vì ROI cùng WSI có thể tương quan. Chi tiết ở comparisons.json.','','## 4. Kết luận','',f'Cấu hình được chọn cho bước tiếp theo theo mean validation AUROC: **{ranked[0]}**. Đây không phải lựa chọn dựa trên test AUROC. Nếu CI của chênh lệch chứa 0, chưa đủ cơ sở khẳng định vượt baseline; thứ hạng trung bình không tự chứng minh superiority.','','Kết quả giới hạn ở CAMEL/split v2, chưa xác minh độc lập theo patient hoặc tổng quát hóa sang dataset khác.']
    details=['| So với ABMIL | Mean ΔAUROC test | Seed có Δ > 0 | Seed có CI hoàn toàn > 0 | Seed có CI hoàn toàn < 0 |',
             '|---|---:|---:|---:|---:|']
    for model in ['mean','max','clam','transmil']:
        values=[comparisons[f'{model}_minus_abmil_s{s}'] for s in range(42,47)]
        delta=np.mean([v['AUROC_difference'] for v in values])
        pos=sum(v['AUROC_difference']>0 for v in values)
        above=sum(v['WSI_bootstrap_CI95'][0]>0 for v in values)
        below=sum(v['WSI_bootstrap_CI95'][1]<0 for v in values)
        details.append(f'| {model} | {delta:+.4f} | {pos}/5 | {above}/5 | {below}/5 |')
    details+=['','Δ dương nghĩa là test AUROC cao hơn ABMIL; CI chứa 0 nghĩa là chưa đủ cơ sở khẳng định chênh lệch ở seed đó. Bảng trên là so sánh thăm dò, không phải CI gộp qua các seed. SD giữa seed phản ánh biến thiên training; CI theo WSI phản ánh biến thiên tập test với mô hình đã được cố định.','']
    position=lines.index('## 4. Kết luận')
    lines[position:position]=details
    (out/'RQ2_REPORT.md').write_text('\n'.join(lines),encoding='utf-8-sig')
    from export_word import export
    export(out/'RQ2_REPORT.md')
    save_json(out/'status.json',dict(complete=True,completed_runs=25,seeds=list(range(42,47)),selected_by_validation=ranked[0]))

if __name__=='__main__':report()
