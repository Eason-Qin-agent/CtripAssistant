from datetime import datetime
from langchain_community.tools import TavilySearchResults
from langchain_core.runnables import Runnable, RunnableConfig
import os
import dotenv
from langchain_openai import ChatOpenAI
from graph_chat.state import State
from langchain_core.prompts import ChatPromptTemplate
from tools.car_tools import book_car_rental, update_car_rental, search_car_rentals, cancel_car_rental
from tools.flights_tools import fetch_user_flight_information, search_flights, update_ticket_to_new_flight, \
    cancel_ticket
from tools.hotels_tools import search_hotels, book_hotel, update_hotel, cancel_hotel
from tools.retriever_vector import lookup_policy
from tools.trip_tools import search_trip_recommendations, book_excursion, update_excursion, cancel_excursion


class CtripAssistant:
    '''
       定义一个助手节点
    '''

    def __init__(self, runnable: Runnable):
        self.runnable = runnable

    def __call__(self, state: State, config: RunnableConfig):
        '''
         调用节点，执行助手任务
        :param state: 当前工作流的状态
        :param config: 配置
        :return: 返回节点
        '''
        while True:
            # 创建无限循环，一直执行到 self.runnable获取的结果是有效的
            # 如果结果无效，或者调用工具内容为空，或者不符合预期，循环将继续执行
            # configurable = config.get('configurable',{})
            # user_id = configurable.get('user_id') or configurable.get('passenger_id')
            # state = {**state, 'user_id': user_id}
            res = self.runnable.invoke(state)
            if not res.tool_calls and (
                    not res.content
                    or isinstance(res.content, list)
                    and not res.content[0].get('text')
            ):
                messages = state["messages"] + [("user", "请提供一个真实的输出作为回应")]
                state = {**state, 'messages': messages}
            else:
                break
        return {'messages': [res]}


dotenv.load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_KEY", "")
os.environ["OPENAI_BASE_URL"] = os.getenv("OPENAI_URL", "")
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_KEY", "")
# 初始化搜索工具，限制结果数量为2
tavily_tool = TavilySearchResults(max_retries=1)
# 定义工具列表
# 定义安全（查询）工具列表
safe_tools = [
    tavily_tool,
    fetch_user_flight_information,
    search_flights,
    lookup_policy,
    search_car_rentals,
    search_hotels,
    search_trip_recommendations,
]

# 需要用户确认的工具列表
sensitive_tools = [
    update_ticket_to_new_flight,
    cancel_ticket,
    book_car_rental,
    update_car_rental,
    cancel_car_rental,
    book_hotel,
    update_hotel,
    cancel_hotel,
    book_excursion,
    update_excursion,
    cancel_excursion,
]

sensitive_tool_names = {i.name for i in sensitive_tools}

def create_assistant_node() -> CtripAssistant:
    '''
    创建一个CtripAssistant对象节点
    :return:
    '''
    llm = ChatOpenAI(
        model="qwen3-next-80b-a3b-instruct",
    )
    primary_assistant_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是协程瑞士航空公司的客户服务助理。优先使用提供的工具搜索航班，公司政策和其他信息来帮助用户的查询"
                "搜索时，请坚持不懈，如果第一次没有结果，扩大你的查询范围"
                "如果当前搜索为空，在放弃之前扩展您的搜索。\n\n 当前用户：\n<User>{user_id}</User>"
                "\n当前时间：{time}."
            ), ("placeholder", "{messages}")

        ]
    ).partial(time=datetime.now())

    runnable = primary_assistant_prompt | llm.bind_tools(safe_tools + sensitive_tools)
    return CtripAssistant(runnable)
