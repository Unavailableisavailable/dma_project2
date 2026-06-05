# DMA Project #2 — DB Mining & Document Search Engine & Classification

데이터마이닝및분석 Project 2 팀 작업 저장소입니다. 세 파트로 구성됩니다.

| 파트 | 폴더 | 내용 | 배점 |
|------|------|------|------|
| PART I | `AA/` | 연관 분석 (Q&A 태그 frequent itemset / association rules) | 30% |
| PART II | `SE/` | 문서 검색 엔진 (whoosh, BPREF 평가) | 35% |
| PART III | `CL/` | 문서 분류 (4개 학술 저널 NB / SVM) | 20% |

> ⚠️ **제출 전 필수**: 모든 코드의 `TEAM = 0` 을 **팀 번호**로 수정하세요. (현재 `TEAM = 1` 로 설정됨 — 팀 번호가 다르면 수정)

---

## 0. 환경 설정

```bash
pip install -r requirements.txt
```

NLTK 데이터(불용어)가 필요합니다. 최초 1회 실행:

```bash
python -c "import nltk; nltk.download('stopwords')"
```

### 데이터 배치 (저장소에는 코드만 포함 — 데이터는 각자 로컬에 둡니다)

`.gitignore` 로 대용량 데이터는 추적하지 않습니다. 아래 위치에 강의에서 받은 데이터를 둡니다.

```
AA/DMA_project_UBR.csv          # PART I 입력
SE/doc/document.txt             # PART II 문서 2,772개
SE/doc/query.txt                # PART II 질의 80개
SE/doc/relevance.txt            # PART II 평가용 정답 (evaluate.py만 사용)
CL/text/train/<카테고리>/*.txt  # PART III 학습 (카테고리당 200개)
CL/text/test/<카테고리>/*.txt   # PART III 평가 (카테고리당 50개)
```

---

## 1. PART I — 연관 분석 (`AA/`)

```bash
cd AA
python part1.py
```

- `DMA_project_UBR.csv`(question, tag long-format)를 `pd.crosstab` 으로 horizontal 0/1 table 변환.
- `mlxtend` apriori(min_support=0.005) → association_rules(metric='lift', min_threshold=2.0).
- 산출: `DMA_project2_team01_part1_horizontal.pkl`, `..._association.pkl` (28개 규칙).

**참고**: pkl은 생성 환경의 pandas 버전에 민감합니다. 제출 채점 환경과 동일한 pandas로 재생성하길 권장합니다(코드 재실행으로 항상 재현 가능).

---

## 2. PART II — 문서 검색 엔진 (`SE/`) ⭐ 핵심

```bash
cd SE
python make_index.py     # 색인 생성 (index/ 폴더)
python evaluate.py       # 평균 BPREF 출력
```

**현재 성능: 평균 BPREF = 0.30472** (기본 제공 baseline 0.24972).
점수 = (BPREF − 0.24972) × 300, 최대 30점 → **약 16.5점**.

### 네 가지 개선 (모두 범용·규정 준수, `relevance.txt` 미참조)

1. **색인–질의 전처리 일치** (`make_index.py` + `QueryResult.py`)
   소문자화 → 영숫자 토큰화 → (표준+도메인)불용어/길이<2 제거 → **Snowball 스테밍**.
   색인과 질의의 term 공간을 일치시켜 어휘 불일치(regression/regressions 등) 해소.
   `DOMAIN_STOP = {use, data, model}` — 코퍼스 문서빈도 최상위 편재어(변별력 없음)를
   추가 제거(document.txt 용어 분포 분석 기반, 허용).

2. **제목 가중 색인** (`make_index.py`, `TITLE_BOOST = 13`)
   문서 구조 `docID\n제목\n본문...` 에서 제목 토큰을 본문 앞에 13회 반복 삽입 →
   제목 용어 TF 증폭(단일 contents 필드 유지). document.txt 구조 분석 기반(허용).

3. **일반화 BM25+ scorer** (`CustomScoring.py`의 `intappscorer`)
   BM25+ 에 δ(하한 보정)·α(tf 지수)·β(idf 계수)·γ(길이항 지수)를 추가한 7-파라미터 모델.

4. **근접성 신호** (`QueryResult.py`)
   질의어 전체가 한 윈도우(slop=7) 안에 등장하는 문서에 가산점(boost=0.25).

> **규정 준수**: 세 모듈 어디에서도 `relevance.txt` 를 읽거나 정답 ID를 사용하지 않습니다.
> 파라미터는 모든 질의에 동일 적용되는 데이터셋 전체 통계 기반 상수이며, 성능 측정은
> 조교 제공 `evaluate.py`(정상 평가 도구)로만 수행했습니다.

### 제출 파일
`SE/index/`(생성된 색인) + `make_index.py` + `QueryResult.py` + `CustomScoring.py`.
(`evaluate.py` 는 수정 금지 평가 스크립트)

---

## 3. PART III — 문서 분류 (`CL/`)

```bash
cd CL
python clasification.py
```

- 4개 통계 저널(AnnStat, Biometrika, JASA, JMLR) 분류.
- 공통 특징: **FeatureUnion(word (1,2)-gram + char_wb (1,3)-gram TF-IDF)** → **chi2 지도 가중**.
  저널 어휘가 겹쳐 단어 특징만으로는 한계 → 문자 n-gram 결합 + 학습 라벨 기반 chi2 가중
  (변별력 높은 특징 강조; SelectKBest의 '선택'을 '가중'으로 일반화)으로 정확도 상승(5-fold CV로 선정).
- **NB**: 위 특징 + Chi2Weight(k=8000) + ComplementNB(alpha=0.3) → **정확도 ≈ 0.80** (160/200)
- **SVM**: 위 특징 + Chi2Weight(k=8000) + LinearSVC(C=1.0) → **정확도 ≈ 0.855** (171/200)
- 점수 = accuracy×10 each → 약 **8.0 + 8.55 = 16.55 / 20**.
- `Chi2Weight`는 fit이 train에서만 호출되어 test 누수 없음(CV로 검증). 산출: `..._nb.pkl`, `..._svm.pkl`. (재현성 확인)

---

## 협업 메모

- 브랜치를 나눠 작업 후 PR로 합치는 것을 권장합니다.
- 데이터/생성물(pkl, index)은 `.gitignore` 처리되어 커밋되지 않습니다.
- PART II 파라미터(TITLE_BOOST, BM25+ 상수, 근접성 slop/boost)는 `make_index.py`,
  `CustomScoring.py`, `QueryResult.py` 상단 상수로 노출되어 있어 재튜닝이 쉽습니다.
