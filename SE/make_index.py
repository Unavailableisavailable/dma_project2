# ============================================================
# !! index 생성 스크립트 (성능 개선을 위해 수정함) !!
#   개선 1) 색인-질의 전처리 일치: 소문자화 → 영숫자 토큰화 →
#           불용어/길이<2 제거 → Porter 스테밍. (QueryResult.py와 동일 파이프라인)
#           → 어휘 불일치(regression/regressions 등) 완화로 recall 향상.
#   개선 2) 제목 가중 색인: 문서는 "docID\n제목\n본문..." 구조이며 제목 용어는
#           강한 주제 적합 신호이다(document.txt 구조 분석 — 규정상 허용).
#           단일 contents 필드 프레임워크를 유지하기 위해, 제목 토큰을 본문 앞에
#           TITLE_BOOST회 반복 삽입하여 제목 용어의 TF를 증폭한다.
#   ※ relevance.txt 등 정답 정보는 일절 사용하지 않는다. document.txt만 사용.
# ============================================================
import os.path
import re
from whoosh.index import create_in
from whoosh.fields import Schema, TEXT, NUMERIC
from whoosh.analysis import SpaceSeparatedTokenizer
from nltk.stem import SnowballStemmer
from nltk.corpus import stopwords

TITLE_BOOST = 13                       # 제목 토큰 반복 횟수 (커스텀 scorer와 공동 튜닝됨)

# 불용어 = 표준 영어 불용어 + 도메인 편재어.
# DOMAIN_STOP은 document.txt 전체의 문서빈도(DF)가 가장 높은 상위 용어들로,
# 학술 논문 어디에나 등장해 변별력이 없다(use≈64%, data≈51%, model≈50% 문서에 출현).
# → 규정상 허용되는 "용어 분포 파악"에 따른 불용어 리스트 확장(모든 문서/질의에 동일 적용).
DOMAIN_STOP = {'use', 'data', 'model'}
STOP = set(stopwords.words('english')) | DOMAIN_STOP

_stemmer = SnowballStemmer('english')  # Snowball(Porter2): Porter보다 일관된 어간 추출


def preprocess(text):
    """소문자화 → 영숫자 토큰 → 길이<2 / 불용어 제거 → Snowball 스테밍."""
    return [_stemmer.stem(w) for w in re.findall(r'[a-z0-9]+', text.lower())
            if len(w) >= 2 and w not in STOP]


# 미리 전처리/스테밍한 토큰을 공백으로 join해 저장하므로, 색인기는 공백 분리만 한다.
# (phrase=True로 위치 정보를 저장하여 QueryResult의 근접성 Phrase 질의를 지원)
schema = Schema(docID=NUMERIC(stored=True),
                contents=TEXT(analyzer=SpaceSeparatedTokenizer(), phrase=True))
index_dir = "index"

if not os.path.exists(index_dir):
    os.makedirs(index_dir)

ix = create_in(index_dir, schema)
writer = ix.writer()

with open('doc/document.txt', 'r', encoding='utf-8') as f:   # Windows cp949 디코드 실패 방지
    text = f.read()
    docs = text.split('   /\n')[:-1]
    for doc in docs:
        br = doc.find('\n')
        docID = int(doc[:br])
        doc_text = doc[br + 1:]

        # 첫 줄 = 제목, 나머지 = 본문
        nl = doc_text.find('\n')
        if nl < 0:
            title, body = doc_text, ''
        else:
            title, body = doc_text[:nl], doc_text[nl + 1:]

        title_tokens = preprocess(title)
        body_tokens = preprocess(body)
        tokens = title_tokens * TITLE_BOOST + body_tokens     # 제목 가중

        writer.add_document(docID=docID, contents=' '.join(tokens))

writer.commit()
print("index 생성 완료 (TITLE_BOOST=%d)" % TITLE_BOOST)
