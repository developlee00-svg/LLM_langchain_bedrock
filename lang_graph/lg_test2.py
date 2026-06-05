'''
TOOL 사용, LLM 적용
'''

# 1. 모듈 가져오기
from langgraph.graph import StateGraph, END, MessagesState, START
# 공유 메모리의 형태를 구정할 때 활용
from typing import TypedDict
from langchain_core.tools import tool # 툴 정의 시 사용 데코데이터용
from langchain_core.messages import HumanMessage # 사용자의 메세지 형태 평하게 구성
from langchain_aws import ChatBedrock, ChatBedrockConverse # AWS bedrock LLM 호출 시 사용
from langgraph.prebuilt import ToolNode, tools_condition # 툴 -> 노드로 변환, 조건부 툴 적용(자율형)
from dotenv import load_dotenv
import os
import boto3

# 2. 환경변수 로드
load_dotenv()

# 3. LLM 추론용 객체 생성(전역변수)
# 모델별로 ChatBedrok or ChatBedrockConverse 교체 적용
# us.anthropic.claude-haiku-4-5-20251001-v1:0
# llm = ChatBedrock(model=os.getenv('MODEL_ID'), client=boto3.client('bedrock-runtime', region_name=os.getenv('AWS_REGION')))
llm = ChatBedrockConverse(model=os.getenv('MODEL_ID'), client=boto3.client('bedrock-runtime', region_name=os.getenv('AWS_REGION')))
# 4. 툴 준비
@tool # LLM이 알수 있는(이해할수 있는) 형식으로 자동 변환됨
def multiply( a: int, b: int ) -> int:
    '''두 수를 곱한 후 반환'''
    print( f'       [TOOL 실행] {a}x{b} 계산중..')
    return a*b
# 프럼프틑 받고 LLM은 직접 추론할것인지? 아니면 도구를 사용하여 해결할것인지 스스로 판단하여 처리함\

# 5. 여러개의 툴(여기서는 1개만 있음)을 모아서 llm에 등록
tools = [ multiply ]
llm_with_tools = llm.bind_tools( tools ) # llm에게 이런 툴도 사용할 수 있다라는 것을 등록(알림)


# 6. 노드 구성 -> 사전에 필요한 것 로드 -> 상태메모리 필요 -> 랭그래프가 정의한 MessagesState(라이브러리에서 준비되어 있음)을 사용
def chatbot_node(state:MessagesState):
    print('[chatbot_node 호출전 상태값]', state)

    # 전달된 내용(사용자의프롬프트)을 LLM에게 전달 -> 추론 요청 -> LLM은 판단은 함, 직접 해결할지 도구를 사용해서 해결할지 -> 수행 -> 응답
    res = llm_with_tools.invoke( state['messages'] ) # messages 키값은 MessagesState 에 정의되어 있음
    new_state = {"messages":[res]} # MessagesState에 형식에 맞춰서 구성했음
    
    print('[chatbot_node 호출후 상태값]', new_state)
    return new_state

# 7. 그래프 구성
workflow = StateGraph(MessagesState)
# 노드 추가
workflow.add_node('chatbot', chatbot_node) # 프롬프트/대화 내용 등 보고 생각을 하고 판단을 하는 판단 노드
workflow.add_node('tools', ToolNode(tools)) # 툴의 목적을 수행하는(여기서 곱하기) 행동 노드
# 시작점 (=set_netry_point())
workflow.add_edge(START, 'chatbot') # 서비스 가동 -> 프롬프트 등 데이터 주입 -> 가장 먼저 작동됨.
# 조건에 따라 행동을 다르게 수행하도록 구성
workflow.add_conditional_edges(
    'chatbot',          # 이전 노드가 텍스트 응답을 했다면 -> END 이동
    tools_condition     # 이전 노드가 도구가 필요하다로 응답 -> 도구 노드로 이동
)
# 도구사용 -> 결과 획득 -> 챗봇으로 전달 -> ...
workflow.add_edge('tools', 'chatbot') # tools -> chatbot

'''
# 사이클 구성
- 질의 -> chatbot -> LLm 호출 -> 응답 -> END
- 질의 -> chatbot -> LLm 호출 -> 응답 -> 부족하다고 생각하여 도구사용의 필요성을 느낌 -> 툴을 사용 -> 결과 도출 -> chatbot -> LLM 호출 -> 응답 -> END
'''
# 그래프 실행가능하도록 구성
app = workflow.compile()


# 테스트
if __name__ =='__main__':
    while True:
        # 1. 질의 획득
        user_input = input('\n유저:').lower()
        # 2. 탈출 코드
        if user_input == 'q':break
        # 3. 프롬프트 구성
        prompt = {"messages":[HumanMessage(content=user_input)]}
        print(prompt)
        # 4. 그래프 작동(invoke: 동기식, stream: 비동기식)
        for evt in app.stream(prompt, stream_mode='values'):
            msg = evt['messages'][-1] # 마지막에 추가된 응답 내용
            print("Agent", msg.content) # 출력(실시간 계속 출력)

'''
OpenAI : LLM에서 직접 추론하여 응답. 도구 사용 X
Claude : 도구 사용함. LLM 2회 추론 행우 있었음
- 현재는 프롬프트 입력 -> 새 채팅창 컨셉 -> 단기기억 X -> 이전 대회 내용을 기억해서 프롬프트에 전달 X
- 메모리 적용 -> 같은 내용에 대해서 반복 작업 X
'''