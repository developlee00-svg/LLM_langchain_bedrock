'''
식사 추천
    - RAG 활용 -> Tool로 차용하여 활용 : @tool -> rag 활용 (VectorDB 활용 예정)
        - 할루시네이션 현상 방지 (존재하지 않는 것을 있는 것처럼 창작하여 답변)
        - 내부 데이터 접근 불가
            - LLM 관점에서 private한 데이터는 모름
            - 보안 이슈
        - 최신 정보 부재 (LLM이 모르는 정보)

    - 전체 의사결정 구조
        - 랭그래프 활용
        - 필요 시 부분적으로 랭체인 고려
            - 프롬프트 -> LLM 추론 : 랭체인으로 묶어서 하나의 단위(노드)로 구성 가능함
        
    - 프롬프트
        - Fewshot 활용
'''

# 1. 모듈 가져오기
from langgraph.graph import StateGraph, END 
from typing import TypedDict, List               # 커스텀 공유메모리(그래프상 노드가 공유하는) [ {}, {}, .. ]
from langchain_core.tools import tool            # 툴 정의할때 사용 데코레이터용
from langchain_core.messages import HumanMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_aws import ChatBedrockConverse
from langgraph.prebuilt import ToolNode, tools_condition
from dotenv import load_dotenv
import os
import boto3
# rag 추가
from tools import rag_search                       # rag 도구를 외부에 구성, 커스텀

# 환경변수 로드
load_dotenv()

# LLM 모델 구성 ChatBedrockConverse
llm = ChatBedrockConverse(model=os.getenv('MODEL_ID'),
                          max_tokens = 1000,
                          temperature = 0.5,
                          region_name= os.getenv('AWS_REGION')
                          )

# 툴 등록한 LLM 모델 획득
tools = [ rag_search ]
llm_with_tools = llm.bind_tools( tools )

# 퓨샷 프롬프트 구성
# 샘플의 형태는 다양할 수 있음
examples = [
    {"input":"비 오는 날 국밥이 땡겨", "output":"국룰이죠. 칼국수와 잔치국수가 좋습니다."},
    {"input":"다이어트를 위해서 오늘 칼로리가 낮은 걸로 추천해줘.", "output":"관리하시는군요. 닭가슴 샐러드 드세요."}
]
examples_prompt = ChatPromptTemplate.from_messages([
    ('human', '{input}'),
    ('ai', '{output}')
])
few_shot_prompt = FewShotChatMessagePromptTemplate(
    examples = examples,
    example_prompt = examples_prompt
)
final_prompt = ChatPromptTemplate.from_messages([
    # 1. 페르소나
    ('system', '당신은 센스있는 식사 메뉴 추천 전문가입니다. 사용자의 상황에 맞춰서 메뉴를 추천하고 필요하면 도구를 사용하여 실제 식당을 찾으세요.'),
    # 2. 퓨샷 샘플
    few_shot_prompt,
    # 3. 사용자 질의
    ('human', '{query}')
])

# 랭그래프 상태 구성
class AgentState(TypedDict):
    messages: List[BaseMessage]

# 노드 정의
# 사용자 질의(대화)를 보고 생각하는 단계 구성 (메뉴 추천, 도구 사용 결정)
def thinking_node(state: AgentState):
    # 사용자의 입력 내용을 추출함.(획득함.)
    msg = state['messages'][-1].content # 사용자가 UI를 통해서 입력하고 엔터를 치면 서버가 받아서 랭그래프객체.invoke(프롬프트) 함. -> 여기서 프롬프트가 state['messages']임.
    # 랭체인 구성(단방향) : 퓨샷 프롬프트(페르소나, 샘플 구성되어 있음)
    chain = final_prompt | llm_with_tools
    # 1차 추론 요청 진행
    res = chain.invoke({"query": msg})
    # 응답 결과 반환
    return {'messages':[res]}
# 툴, 도구를 사용하기로 결정했다면 실제 도구(외부기능, 나아가 MCP 연계를 생각할 수 있겠음)를 제공하는 단계 구성
def tool_node(state: AgentState):
    # RAG를 이용한 검색 증강 -> LLM이 모르는 데이터를 프롬프트에 반영하여 추론을 요청하는 과정
    last_msg = state['messages'][-1]
    print('tool_node 호출 : 툴 사용 LLM이 응답', last_msg.tool_calls)
    if last_msg.tool_calls:
        # 툴 획득
        # 등록된 도구가 1개라는 것을 알기 때문에 0으로 고정 -> 도구가 많아지면 상황에 따른 선택 부여 (용도는 정해져있음)
        tool = last_msg.tool_calls[0]
        # last_msg.tool_calls가 세팅되었을 때 값(아래 샘플)
        '''
        last_msg.tool_calls[
           {
               'name':'rag_search',
               'agrs':{'cate':'가벼운 식사'},
               'id'  :'tooluse-zfwefewfwecvwerfwec',
               'type':'tool_call'
           }
        ]
        '''
        # 툴 사용(RAG 수행)
        result = rag_search.invoke(tool['args'])
        print('RAG 호출 결과 :', result)
        return {"messages":[
            HumanMessage(content=f'[사내데이터 검색결과]: {result}\n 제공된 정보를 기반으로 최종 답변을 해주세요.')
        ]}

# 검색 결과를 바탕으로 최종 답변 추론
# 실제는 다시 thinking_node로 다시 가서 최종 구성해도 됨.
def final_answer_node(state: AgentState):
    msg = state['messages']
    res = llm.invoke(msg)
    return {'messages':[res]}
    pass

# 랭그래프 연결
workflow = StateGraph(AgentState)
workflow.add_node('thinking', thinking_node)
workflow.add_node('tool', tool_node)
workflow.add_node('final_answer', final_answer_node)
workflow.set_entry_point('thinking') # 최초 프롬프트를 가지고 추론 진행(직접 ok, 도구 ok)

# 조건부 엣지 구성
# 조건에 따라 LLM 호출을 통해서 답변 마무리할지 도구를 이용하여 마무리할지 결정
def custom_check_tool_node(state: AgentState) :
    # thinking 작업 마무리 : 답변이 충분하다고 여겨 END할 것인지,
    # 부족하니 도구 이용하여 컨텍스트를 추가할 것인지(검색증강을 통해서 부속적인 내용 추가) -> LLM 추론
    # 마지막 메시지(AI응답)에서 tool_calls 값 체크
    last_msg = state['messages'][-1] 
    # 툴 사용여부 체크
    if last_msg.tool_calls:
        print('툴 사용 필요')
        return 'tool'
    else: # 툴 사용이 필요하지 않을 시 : 답변이 완벽 -> END
        return END
workflow.add_conditional_edges('thinking', custom_check_tool_node)
workflow.add_edge('tool', 'final_answer') # 도구 사용 -> 최종답변노드의 방향성 설정
workflow.add_edge('final_answer', END) # 그래프의 끝 지정
# 흐름에 대한 시나리오
# 프롬프트가 오면 thinking이 돌아감 -> END (베스트 시나리오)
# 프롬프트가 오면 thinking이 돌아감 -> 부족함 -> tool -> rag -> rag 결과값 가지고 다시 thinking -> final_answer -> END

# 랭그래프객체 선언
랭그래프객체 = workflow.compile()

if __name__ == '__main__':
    res = 랭그래프객체.invoke({"messages": [HumanMessage(content="근처에서 점심 추천 식당 세군데 해주고 식단까지 그 식당 메뉴에 맞춰서 짜줘 영등포역이야")]})
    print(res)