'''
- 대량의 말뭉치를 VectorDB에 세팅, 구성
- 말뭉치 -> 특정 크기 단위로 분할해서 처리 -> 이때 단위를 청크라고 표현함.(이걸 어느정도 크기로 잡을지도 관건임. -> 성능에 영향을 미침.) -> 토큰 제한
'''

# RAG, VectorDB에 자연어를 토큰화하여 저장 -> 검색(유사도 기반)

# 1. 모듈 가져오기
from langchain_community.vectorstores import FAISS # 벡터디비
from langchain_aws import BedrockEmbeddings # 토크나이저
import boto3
from dotenv import load_dotenv
import os
# 대량의 문서 처리 기능 제공
from langchain_community.document_loaders import TextLoader # 텍스트로부터 로드하는 기능
from langchain_text_splitters import RecursiveCharacterTextSplitter # 청크 단위로 구분

# 2. 환경변수 로드
load_dotenv()

# 3. ./rag/data/*.txt -> TextLoader를 통해서 로드함.
#    -> [[Document, Document, Document, Document, Document, Document, Document]]
import glob
files = glob.glob('./rag/data/*.txt')
raw_docs = [TextLoader(file, encoding='utf-8').load()[0] for file in files]
print(type(raw_docs[0]))

# 4. 텍스트 분할(특정 크기 단위(청크)) -> 성능 고려하여 여러 차례 시도 -> 최적의 크기를 찾을 필요가 있음.
splitter = RecursiveCharacterTextSplitter(
    chunk_size      =512,   # 원 텍스트에서 자르는 단위 (512토큰이면 자른다.)
    chunk_overlap   =100,   # 문맥 유지를 위해 겹침을 허용하는 구간
)
splits = splitter.split_documents(raw_docs)
print(f"총 청크 수 : {len(splits)}")
print(f"내용 : {splits[1]}")
data = []


# 4. 임베딩 (임베딩 모델 사용 -> 학습 종료된 상대임. 학습 시 사용된 다국어의 양은 표현의 양으로 이해)
# 자연어 -> 토큰화(분절 -> 벡터화 -> 패딩)
tokenizer = BedrockEmbeddings(
    model_id="amazon.titan-embed-text-v2:0",
    region_name=os.getenv('AWS_REGION')
)

# 5. VectorDB에 토큰화된 내용 입력
vector_db = FAISS.from_documents(splits, tokenizer) # 메모리 기반, DB를 메모리에 로드

# 6. VectorDB에 세팅된 내용을 저장 -> 나중에 DAG를 기반으로 스케쥴 단위 갱신 가능
vector_db.save_local('hp-story')

# 7. 유사성이 높은 청크 도출
docs = vector_db.similarity_search("해리포터의 친구")

# 8. 결과 확인
print(docs[0].page_content)
# docs -> 유사도순으로 나열된 데이터