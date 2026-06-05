'''
 Vector DB 데이터 구축
'''

# RAG, VectorDB에 자연어를 토큰화하여 저장 -> 검색(유사도 기반)

# 1. 모듈 가져오기
from langchain_community.vectorstores import FAISS # 벡터디비
from langchain_aws import BedrockEmbeddings # 토크나이저
import boto3
from dotenv import load_dotenv
import os

# 2. 환경변수 로드
load_dotenv()

# 3. 데이터 임시 편성 (LLM이 모르는/학습하지 않은 최신 데이터 or 사내데이터라고 가정)
data = [
    "맥도날드의 대표 제품은 빅맥이다.",
    "삼성은 한국의 최대 기업이다.",
    "6월 3일에 선거가 예정되어 있다.",
    "서브노티카2가 최근 OBT를 시작하였다."
]

# 4. 임베딩 (임베딩 모델 사용 -> 학습 종료된 상대임. 학습 시 사용된 다국어의 양은 표현의 양으로 이해)
# 자연어 -> 토큰화(분절 -> 벡터화 -> 패딩)
tokenizer = BedrockEmbeddings(
    model_id="amazon.titan-embed-text-v2:0",
    region_name=os.getenv('AWS_REGION')
)

# 5. VectorDB에 토큰화된 내용 입력
vector_db = FAISS.from_texts(data, tokenizer) # 메모리 기반, DB를 메모리에 로드

# 6 검색은 유사도를 활용함
docs = vector_db.similarity_search("요즘 OBT를 시작한 게임이 뭐였지")

# 7. 결과 확인
print(docs[0].page_content)