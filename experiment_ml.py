import os, json, random, csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

OUT = os.path.dirname(__file__)
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)

# Dataset
D = load_digits()
X = D.images.astype(np.float32) / 16.0
y = D.target.astype(np.int64)
# 70/15/15 stratified: first 70/30 then split 30 equally
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)

split_info = {
    'total': len(X), 'train': len(X_train), 'validation': len(X_val), 'test': len(X_test),
    'image_shape': list(X.shape[1:]), 'classes': 10,
    'class_counts_total': np.bincount(y, minlength=10).tolist(),
    'class_counts_train': np.bincount(y_train, minlength=10).tolist(),
    'class_counts_validation': np.bincount(y_val, minlength=10).tolist(),
    'class_counts_test': np.bincount(y_test, minlength=10).tolist()
}
with open(os.path.join(OUT,'dataset_info.json'),'w') as f: json.dump(split_info,f,indent=2)

# Distribution figure
fig, ax = plt.subplots(figsize=(7.2,3.2))
classes=np.arange(10)
ax.bar(classes-0.22, np.bincount(y_train,minlength=10), width=0.22, label='Train')
ax.bar(classes, np.bincount(y_val,minlength=10), width=0.22, label='Validation')
ax.bar(classes+0.22, np.bincount(y_test,minlength=10), width=0.22, label='Test')
ax.set_xlabel('Digit class'); ax.set_ylabel('Number of samples'); ax.set_xticks(classes); ax.legend(ncol=3, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT,'class_distribution.png'), dpi=220); plt.close(fig)

# Utility metrics
def metrics(y_true, y_pred):
    p,r,f,_=precision_recall_fscore_support(y_true,y_pred,average='macro',zero_division=0)
    return {'accuracy': accuracy_score(y_true,y_pred), 'precision_macro': p, 'recall_macro': r, 'f1_macro': f}

results=[]
# Baseline Logistic Regression
base = LogisticRegression(max_iter=2000, solver='lbfgs', random_state=SEED)
base.fit(X_train.reshape(len(X_train),-1), y_train)
base_pred=base.predict(X_test.reshape(len(X_test),-1))
base_m=metrics(y_test,base_pred); base_m.update({'experiment':'E1','model':'Logistic Regression','learning_rate':'-','dropout':'-','optimizer':'LBFGS','epochs':'-'})
results.append(base_m)

class SmallCNN(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(1,16,kernel_size=3,padding=1), nn.ReLU(),
            nn.Conv2d(16,32,kernel_size=3,padding=1), nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier=nn.Sequential(
            nn.Flatten(), nn.Linear(32*4*4,64), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(64,10)
        )
    def forward(self,x): return self.classifier(self.features(x))

def make_loader(X,y,shuffle=False,seed=SEED):
    tx=torch.tensor(X[:,None,:,:],dtype=torch.float32); ty=torch.tensor(y,dtype=torch.long)
    gen=torch.Generator(); gen.manual_seed(seed)
    return DataLoader(TensorDataset(tx,ty),batch_size=64,shuffle=shuffle,generator=gen,num_workers=0)

def eval_model(model, loader, loss_fn):
    model.eval(); total_loss=0; preds=[]; ys=[]
    with torch.no_grad():
        for xb,yb in loader:
            out=model(xb); loss=loss_fn(out,yb); total_loss += loss.item()*len(yb)
            preds.extend(out.argmax(1).cpu().numpy().tolist()); ys.extend(yb.cpu().numpy().tolist())
    return total_loss/len(loader.dataset), np.array(ys), np.array(preds)

def train_cnn(exp_name, dropout, lr, epochs=35):
    torch.manual_seed(SEED)
    model=SmallCNN(dropout=dropout)
    opt=torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn=nn.CrossEntropyLoss()
    tr_loader=make_loader(X_train,y_train,shuffle=True,seed=SEED)
    va_loader=make_loader(X_val,y_val,shuffle=False)
    te_loader=make_loader(X_test,y_test,shuffle=False)
    hist={'train_loss':[],'val_loss':[],'train_acc':[],'val_acc':[]}
    best_state=None; best_val_loss=float('inf'); best_epoch=0
    for epoch in range(1,epochs+1):
        model.train(); total_loss=0; correct=0; total=0
        for xb,yb in tr_loader:
            opt.zero_grad(); out=model(xb); loss=loss_fn(out,yb); loss.backward(); opt.step()
            total_loss += loss.item()*len(yb); correct += (out.argmax(1)==yb).sum().item(); total += len(yb)
        train_loss=total_loss/total; train_acc=correct/total
        val_loss, vy, vp = eval_model(model,va_loader,loss_fn); val_acc=accuracy_score(vy,vp)
        hist['train_loss'].append(train_loss); hist['val_loss'].append(val_loss); hist['train_acc'].append(train_acc); hist['val_acc'].append(val_acc)
        if val_loss < best_val_loss:
            best_val_loss=val_loss; best_epoch=epoch
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test_loss, ty, tp = eval_model(model,te_loader,loss_fn)
    m=metrics(ty,tp); m.update({'experiment':exp_name,'model':'CNN','learning_rate':lr,'dropout':dropout,'optimizer':'Adam','epochs':epochs,'best_epoch':best_epoch,'best_val_loss':best_val_loss,'test_loss':test_loss})
    with open(os.path.join(OUT,f'history_{exp_name}.json'),'w') as f: json.dump(hist,f,indent=2)
    np.save(os.path.join(OUT,f'pred_{exp_name}.npy'),tp)
    return model,hist,m,ty,tp

configs=[('E2',0.0,1e-3),('E3',0.30,1e-3),('E4',0.30,5e-4)]
cnn_runs={}
for c in configs:
    model,hist,m,ty,tp=train_cnn(*c)
    results.append(m); cnn_runs[c[0]]=(model,hist,ty,tp)

# Results CSV
keys=['experiment','model','learning_rate','dropout','optimizer','epochs','accuracy','precision_macro','recall_macro','f1_macro','best_epoch','best_val_loss','test_loss']
with open(os.path.join(OUT,'metrics_ml.csv'),'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=keys); w.writeheader()
    for r in results: w.writerow({k:r.get(k,'') for k in keys})

# Determine best DL by F1
best = max(results[1:], key=lambda z:z['f1_macro']); best_exp=best['experiment']
best_model,best_hist,ty,tp=cnn_runs[best_exp]

# Training curves all CNN
fig, axes=plt.subplots(1,2,figsize=(8.0,3.1))
for exp,(_,hist,_,_) in cnn_runs.items():
    axes[0].plot(hist['train_loss'],label=f'{exp} train'); axes[0].plot(hist['val_loss'],'--',label=f'{exp} val')
    axes[1].plot(hist['train_acc'],label=f'{exp} train'); axes[1].plot(hist['val_acc'],'--',label=f'{exp} val')
axes[0].set_title('Loss'); axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Cross-entropy')
axes[1].set_title('Accuracy'); axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
for ax in axes: ax.grid(alpha=.25); ax.legend(fontsize=6,ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(OUT,'training_curves.png'),dpi=220); plt.close(fig)

# Confusion matrix best model
cm=confusion_matrix(ty,tp,labels=np.arange(10))
fig,ax=plt.subplots(figsize=(4.2,3.8)); im=ax.imshow(cm,cmap='Blues')
ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_xticks(np.arange(10)); ax.set_yticks(np.arange(10)); ax.set_title(f'Confusion Matrix - {best_exp}')
for i in range(10):
    for j in range(10):
        if cm[i,j]>0: ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=6,color='white' if cm[i,j] > cm.max()/2 else 'black')
fig.colorbar(im,ax=ax,fraction=.046,pad=.04); fig.tight_layout(); fig.savefig(os.path.join(OUT,'confusion_matrix.png'),dpi=220); plt.close(fig)

# Misclassified examples
mis=np.where(ty!=tp)[0]
fig,axes=plt.subplots(2,5,figsize=(7.0,3.1)); axes=axes.ravel()
for ax in axes: ax.axis('off')
for k,idx in enumerate(mis[:10]):
    axes[k].imshow(X_test[idx],cmap='gray',vmin=0,vmax=1); axes[k].set_title(f'T:{ty[idx]} P:{tp[idx]}',fontsize=8); axes[k].axis('off')
fig.suptitle(f'Misclassified test samples - {best_exp}',fontsize=10); fig.tight_layout(); fig.savefig(os.path.join(OUT,'misclassified_examples.png'),dpi=220); plt.close(fig)

# Per-class error analysis
report=classification_report(ty,tp,labels=np.arange(10),output_dict=True,zero_division=0)
per_class=[]
for c in range(10):
    per_class.append({'class':c,'precision':report[str(c)]['precision'],'recall':report[str(c)]['recall'],'f1':report[str(c)]['f1-score'],'support':int(report[str(c)]['support']),'errors':int(cm[c].sum()-cm[c,c])})
with open(os.path.join(OUT,'per_class_metrics.csv'),'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=per_class[0].keys()); w.writeheader(); w.writerows(per_class)

# top confusions off diagonal
pairs=[]
for i in range(10):
    for j in range(10):
        if i!=j and cm[i,j]>0: pairs.append((int(cm[i,j]),i,j))
pairs=sorted(pairs,reverse=True)
summary={'best_experiment':best_exp,'results':results,'top_confusions':pairs[:10], 'misclassified_count':int(len(mis))}
with open(os.path.join(OUT,'summary.json'),'w') as f: json.dump(summary,f,indent=2)
print(json.dumps(summary,indent=2))
