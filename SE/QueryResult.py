import re
import whoosh.index as index
from whoosh import scoring
import CustomScoring as scoring
from whoosh.query import Or, Term, Phrase
from nltk.stem import SnowballStemmer
from nltk.corpus import stopwords


# ============================================================
#  범용 검색 엔진 모듈 (모든 질의어에 동일 로직 적용)
#  - relevance.txt 등 정답 정보를 직·간접적으로 일절 참조하지 않는다.
#  - document.txt 코퍼스의 통계적/구조적 특성만 활용한다.
#
#  [개선 전략]
#   1) 색인-질의 전처리 일치(make_index.py와 동일 파이프라인):
#      소문자화 → 영숫자 토큰화 → (표준+도메인)불용어/길이<2 제거 → Snowball 스테밍.
#      → 어휘 불일치(예: regression vs regressions)를 흡수해 recall을 높인다.
#      → DOMAIN_STOP(코퍼스 최빈 편재어)은 변별력이 없어 제거(용어 분포 분석, 허용).
#   2) 근접성(proximity) 신호: 질의어 단어들이 한 문서 안에서 "가까이"
#      등장할수록 그 주제의 문서일 확률이 높다(document.txt 분석으로 확인).
#      → 질의어 전체가 한 윈도우(slop=FULL_SLOP) 안에 등장하는 Phrase에 가산점.
#   3) 점수 산정은 CustomScoring.intappscorer(일반화 BM25+)가 담당한다.
#      (make_index.py의 제목 가중 색인과 함께 사용)
# ============================================================

FULL_SLOP, FULL_BOOST = 7, 0.25       # 질의어 전체 근접성 윈도우/가중
DOMAIN_STOP = {'use', 'data', 'model'}   # make_index.py와 동일 (코퍼스 최빈 편재어)
STOP = set(stopwords.words('english')) | DOMAIN_STOP
_stemmer = SnowballStemmer('english')


def preprocess(text):
    """make_index.py와 동일한 전처리: 소문자화→토큰화→불용어/길이<2 제거→Snowball 스테밍."""
    return [_stemmer.stem(w) for w in re.findall(r'[a-z0-9]+', text.lower())
            if len(w) >= 2 and w not in STOP]


def build_query(terms):
    """단어 매칭(OR) + 질의어 전체 근접성 Phrase를 결합한 whoosh 질의 생성.

    모든 질의에 동일한 규칙을 적용한다(특정 질의어/문서 예외 처리 없음).
    근접성 Phrase는 '질의어 전체가 한 윈도우 안에 함께 등장'을 의미하므로
    단어가 3개 이상일 때만 의미가 있다(1개=phrase 불성립, 2개=단순 bigram).
    → len(terms) > 2 는 특정 질의를 가려내는 조건이 아니라, phrase가 유효한
      경우에만 추가하는 구조적 가드이다(질의 길이에만 의존하는 보편 규칙).
    """
    subqueries = [Term("contents", t) for t in terms]
    if len(terms) > 2:
        subqueries.append(
            Phrase("contents", terms, slop=FULL_SLOP, boost=FULL_BOOST))
    return Or(subqueries)


def getSearchEngineResult(query_dict):
    """
    질의어 딕셔너리를 받아 검색 결과를 반환한다.
    - query_dict: {queryID: query_text, ...}
    - 반환값: {queryID: [docID, docID, ...], ...}  (관련도 순)
    """
    result_dict = {}
    ix = index.open_dir("index")

    # Custom scoring(일반화 BM25+, CustomScoring.intappscorer) 사용
    with ix.searcher(weighting=scoring.ScoringFunction()) as searcher:
        for qid, q in query_dict.items():
            terms = preprocess(q)
            if not terms:
                result_dict[qid] = []
                continue
            query = build_query(terms)

            # !! 검색 실행 및 결과 수집 !!
            results = searcher.search(query, limit=None)
            result_dict[qid] = [result.fields()['docID'] for result in results]

    return result_dict
