from sklearn.datasets import load_files
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn import metrics
import numpy as np
import scipy.sparse as sp
import pickle

# ============================================================
# !! TODO - 팀 번호를 수정하세요 !!
# ============================================================
TEAM = 1

# 데이터 설정
categories = ['AnnStat', 'Biometrika', 'JASA', 'JMLR']

train_data = load_files(container_path='text/train', categories=categories,
                        shuffle=True, encoding='utf-8', decode_error='replace')


# ------------------------------------------------------------
# 지도(supervised) 특징 가중 변환기.
#   - 학습 라벨로 각 특징의 chi2(특징↔클래스 의존성)를 계산하여, 상위 k개만 남기고
#     그 점수로 특징을 곱해 변별력 있는 특징을 강조한다. (SelectKBest(chi2)가 '선택'만
#     하는 것을 '가중'으로 일반화한 것 — 둘 다 학습 데이터만 사용하는 정상 지도학습.)
#   - fit은 train fold에서만 호출되므로 test 정보 누수가 없다(5-fold CV로 검증).
# ------------------------------------------------------------
class Chi2Weight(BaseEstimator, TransformerMixin):
    def __init__(self, k=8000):
        self.k = k

    def fit(self, X, y):
        score, _ = chi2(X, y)
        score = np.nan_to_num(score)
        if self.k < X.shape[1]:
            thr = np.partition(score, -self.k)[-self.k]
            score = np.where(score >= thr, score, 0.0)
        self.weight_ = score
        return self

    def transform(self, X):
        return X.multiply(sp.csr_matrix(self.weight_))


# 공통 특징: word (1,2)-gram + char_wb (1,3)-gram TF-IDF FeatureUnion.
#   저널 어휘가 겹쳐 단어 특징만으로는 한계 → 문자 n-gram 결합으로 형태/문체 차이를 포착.
def make_features():
    return FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.5,
                                 sublinear_tf=True, stop_words='english')),
        ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 3),
                                 min_df=2, sublinear_tf=True)),
    ])

# ============================================================
# 2-1-1. Naive Bayes Classifier
#   특징 → chi2 가중(k=8000) → ComplementNB(alpha=0.3)
#   (ComplementNB: 텍스트 분류에 강한 Naive Bayes 변형)
# ============================================================
clf_nb = Pipeline([
    ('features', make_features()),
    ('weight', Chi2Weight(k=8000)),
    ('clf', ComplementNB(alpha=0.3)),
])
clf_nb.fit(train_data.data, train_data.target)

# ============================================================
# 2-1-2. SVM Classifier
#   특징 → chi2 가중(k=8000) → LinearSVC(C=1.0)
# ============================================================
clf_svm = Pipeline([
    ('features', make_features()),
    ('weight', Chi2Weight(k=8000)),
    ('clf', LinearSVC(C=1.0, random_state=0)),
])
clf_svm.fit(train_data.data, train_data.target)

# ╔════════════════════════════════════════════════════════════╗
# ║  DO NOT MODIFY BELOW - 평가 및 모델 저장                  ║
# ╚════════════════════════════════════════════════════════════╝
test_data = load_files(container_path='text/test', categories=categories,
                       shuffle=True, encoding='utf-8', decode_error='replace')
docs_test = test_data.data

# Evaluate Naive Bayes
predicted = clf_nb.predict(docs_test)
print("NB accuracy : %d / %d" % (np.sum(predicted==test_data.target), len(test_data.target)))
print(metrics.classification_report(test_data.target, predicted, target_names=test_data.target_names))
print(metrics.confusion_matrix(test_data.target, predicted))

# Evaluate SVM
predicted = clf_svm.predict(docs_test)
print("\nSVM accuracy : %d / %d" % (np.sum(predicted==test_data.target), len(test_data.target)))
print(metrics.classification_report(test_data.target, predicted, target_names=test_data.target_names))
print(metrics.confusion_matrix(test_data.target, predicted))

# Save models
with open('DMA_project2_team%02d_nb.pkl' % TEAM, 'wb') as f1:
    pickle.dump(clf_nb, f1)

with open('DMA_project2_team%02d_svm.pkl' % TEAM, 'wb') as f2:
    pickle.dump(clf_svm, f2)
