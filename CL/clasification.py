from sklearn.datasets import load_files
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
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

# ============================================================
# 2-1-1. Naive Bayes Classifier Pipeline
#   - TfidfVectorizer: sublinear_tf로 빈도 포화, 영어 불용어 제거,
#     min_df=2(희귀어 제거)·max_df=0.5(과빈출어 제거)로 노이즈 축소.
#   - MultinomialNB(alpha=0.3): 작은 alpha로 라플라스 평활을 약하게 하여
#     4개 통계 저널의 미세한 어휘 차이를 살린다.
# ============================================================
clf_nb = Pipeline([
    ('tfidf', TfidfVectorizer(sublinear_tf=True, stop_words='english',
                              min_df=2, max_df=0.5)),
    ('clf', MultinomialNB(alpha=0.3)),
])
clf_nb.fit(train_data.data, train_data.target)

# ============================================================
# 2-1-2. SVM Classifier Pipeline
#   - 단어 unigram+bigram(ngram_range=(1,2))으로 표현력 강화,
#     min_df=3로 과적합 억제, LinearSVC(C=0.5)로 정규화를 강하게.
# ============================================================
clf_svm = Pipeline([
    ('tfidf', TfidfVectorizer(sublinear_tf=True, stop_words='english',
                              ngram_range=(1, 2), min_df=3, max_df=0.5)),
    ('clf', LinearSVC(C=0.5)),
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
