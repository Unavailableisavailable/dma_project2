from sklearn.datasets import load_files
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn import metrics
import numpy as np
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
# 공통 특징 추출기: 단어 + 문자 n-gram FeatureUnion
#   - word (1,2)-gram TF-IDF: 주제어/용어 매칭
#   - char_wb n-gram TF-IDF: 어간/철자/접사 패턴 포착(통계 저널 간 형태적 차이에 강함).
#     4개 저널은 어휘가 겹쳐 단어 특징만으로는 한계가 있어, 문자 n-gram을 결합하면
#     정확도가 크게 향상된다(CV로 확인). 최적 char 범위는 분류기마다 달라
#     (NB=(2,5), SVM=(1,3)) 각각 따로 둔다.
#   - 두 표현을 합치면 차원이 매우 커지므로 chi2 SelectKBest로 변별력 높은
#     특징만 남겨 노이즈를 줄이고 일반화를 높인다.
# 주요 하이퍼파라미터는 학습 데이터 교차검증으로 검토한 뒤 안정적인 조합을 사용했다.
# ------------------------------------------------------------
def make_features(char_ngram):
    return FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.5,
                                 sublinear_tf=True, stop_words='english')),
        ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=char_ngram,
                                 min_df=2, sublinear_tf=True)),
    ])

# ============================================================
# 2-1-1. Naive Bayes Classifier
#   FeatureUnion(word + char(2,5)) → chi2(2000) → ComplementNB(alpha=0.2)
#   (ComplementNB: 텍스트 분류에 강한 Naive Bayes 변형)
# ============================================================
clf_nb = Pipeline([
    ('features', make_features((2, 5))),
    ('select', SelectKBest(chi2, k=2000)),
    ('clf', ComplementNB(alpha=0.2)),
])
clf_nb.fit(train_data.data, train_data.target)

# ============================================================
# 2-1-2. SVM Classifier
#   FeatureUnion(word + char(1,3)) → chi2(4000) → LinearSVC(C=1.25)
# ============================================================
clf_svm = Pipeline([
    ('features', make_features((1, 3))),
    ('select', SelectKBest(chi2, k=4000)),
    ('clf', LinearSVC(C=1.25, random_state=0)),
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
