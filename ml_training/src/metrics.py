import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
def compute_metrics(y, p, labels):
    pr,re,f1,s=precision_recall_fscore_support(y,p,labels=range(len(labels)),zero_division=0)
    macro=precision_recall_fscore_support(y,p,average='macro',zero_division=0); weighted=precision_recall_fscore_support(y,p,average='weighted',zero_division=0)
    return {'accuracy':accuracy_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,p),'macro_precision':macro[0],'macro_recall':macro[1],'macro_f1':macro[2],'weighted_f1':weighted[2], 'per_class':{n:{'precision':float(pr[i]),'recall':float(re[i]),'f1':float(f1[i]),'support':int(s[i])} for i,n in enumerate(labels)}}
def report(y,p,labels): return classification_report(y,p,labels=range(len(labels)),target_names=labels,zero_division=0)
def matrix(y,p,labels): return confusion_matrix(y,p,labels=range(len(labels)))
