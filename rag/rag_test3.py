'''
- 저장된 VectorDB 로드
- LLM을 이용하여 추론 - 프롬프트에서 RAG를 이용한 검색 증강용 데이터를 추가하여 추론 진행 -> 프롬프트는 (질의 + RAG 검색결과) 모양으로 나오겠음.
- 랭체인의 체인 구성도 동일하게 구성
'''


# 1. 모듈 가져오기
from langchain_community.vectorstores import FAISS # 벡터디비
from langchain_aws import BedrockEmbeddings # 토크나이저
import boto3
from dotenv import load_dotenv
import os
from langchain_aws import ChatBedrock
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough  # 질문 검색과 사용자 질문 세팅 등의 동시작업을 담당
from langchain_core.output_parsers import StrOutputParser # LLM의 응답을 파싱해서 문자열만 추출하는 파서

# 2. 환경변수 로드
load_dotenv()

# 3. 임베딩 모델 로드
tokenizer = BedrockEmbeddings(
    model_id="amazon.titan-embed-text-v2:0",
    region_name=os.getenv('AWS_REGION')
)

# 4. 저장된 DB 파일을 기반으로 로드
vector_db = FAISS.load_local('hp-story', tokenizer, allow_dangerous_deserialization=True)

# 5. LLM 클라이언트 생성
bedrock_client = boto3.client(
    service_name='bedrock-runtime',
    region_name = os.getenv('AWS_REGION')
)

# 6. 추론 처리를 하는 함수 구성
llm = ChatBedrock(
      client   = bedrock_client,
      model_id = 'openai.gpt-oss-120b-1:0',  # 편의상 직접 세팅하였음.
      model_kwargs={
        "max_tokens":512,
        "temperature": 0.7
      }
)

# 7. prompt 구성
prompt = ChatPromptTemplate.from_template(
    '''
        다음의 제공된 context(문맥, 참고)를 사용하여 질문에 답변해주세요.
        만약, 문맥에서 답을 찾을 수 없다면, "잘 모르겠음"이라고 답변하세요.

        <context>
        {context}
        </context>

        질문 : {user_input}
    '''
)

# 8. 체인 구성
# 리트리버 (참고 문서 개수 세팅)
retriever = vector_db.as_retriever(search_kwargs={"k":3}) # 유사도가 높은 문서(청크)에서 상위 3개를 참조

# 문서 결합 함수 
def format_docs(docs):
    # 3개의 청크를 1개의 말뭉치로 합치기
    # 결과 모양
    '''
        청크 1 (유사도 1등 문서)

        청크 2 (유사도 2등 문서)

        청크 3 (유사도 3등 문서)
    '''
    return "\n\n".join(doc.page_content for doc in docs)

# 각종 기능 결합 -> langchain의 파이프라인을 구성하는 LCEL 문법 -> | 를 사용해서 열거하면 결합은 알아서 해줌.
rag_chain = (
    {"context":retriever | format_docs, "user_input":RunnablePassthrough()}
    | prompt 
    | llm 
    | StrOutputParser()
)

# 실행
query = '톰 마볼로 리들의 능력은?'
res = rag_chain.invoke(query)
print('====AI 답변====')
print(res)