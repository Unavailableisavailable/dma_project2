import pandas as pd
import pickle
from mlxtend.frequent_patterns import apriori, association_rules

# ============================================================
# !! TODO - 팀 번호를 수정하세요 !!
# ============================================================
TEAM = 1

# ============================================================
# !! TODO - R1-1. 데이터 로드 및 horizontal table 생성 !!
# DMA_project_UBR.csv를 pandas로 로드하고,
# question을 index, tag을 column으로 하는 horizontal table을 생성하세요.
# 필요한 import를 파일 상단에 추가하세요.
# ============================================================
df = pd.read_csv('DMA_project_UBR.csv')
# question = transaction(index), tag = item(column), 값은 등장 여부 0/1
horizontal = pd.crosstab(df['question'], df['tag'])
# 한 질문에 같은 태그가 중복 입력된 경우를 대비해 0/1로 클리핑
# (값은 0/1뿐이므로 int8로 저장하여 파일 용량을 절약)
horizontal = (horizontal > 0).astype('int8')


# ╔════════════════════════════════════════════════════════════╗
# ║  DO NOT MODIFY BELOW - R1-1 결과 저장                     ║
# ╚════════════════════════════════════════════════════════════╝
horizontal.to_pickle('DMA_project2_team%02d_part1_horizontal.pkl' % TEAM)
print(f"DMA_project2_team{TEAM:02d}_part1_horizontal.pkl 저장 완료")

# ============================================================
# !! TODO - R1-2. Frequent Itemsets & Association Rules !!
# R1-1에서 만든 horizontal table을 사용하여
# frequent itemset을 만들고 연관분석을 수행하세요.
# - min_support=0.005
# - metric='lift', min_threshold=2.0
# 필요한 import를 파일 상단에 추가하세요.
# ============================================================
# apriori는 boolean one-hot 입력을 권장하므로 bool로 변환
frequent_itemsets = apriori(horizontal.astype(bool),
                            min_support=0.005,
                            use_colnames=True)
rules = association_rules(frequent_itemsets,
                          metric='lift',
                          min_threshold=2.0)

# 가독성을 위해 antecedents/consequents의 문자열 컬럼 추가
rules['antecedents_str'] = rules['antecedents'].apply(lambda x: ', '.join(sorted(x)))
rules['consequents_str'] = rules['consequents'].apply(lambda x: ', '.join(sorted(x)))

# 실행 환경과 무관하게 동일한 결과를 보장하는 결정적 정렬
rules = rules.sort_values(
    by=['lift', 'confidence', 'support', 'antecedents_str', 'consequents_str'],
    ascending=[False, False, False, True, True]
).reset_index(drop=True)


# ╔════════════════════════════════════════════════════════════╗
# ║  DO NOT MODIFY BELOW - R1-2 결과 저장                     ║
# ╚════════════════════════════════════════════════════════════╝
rules.to_pickle('DMA_project2_team%02d_part1_association.pkl' % TEAM)
print(f"DMA_project2_team{TEAM:02d}_part1_association.pkl 저장 완료")

print("\nPart I 완료!")
