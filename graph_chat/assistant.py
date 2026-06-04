from datetime import datetime
from langchain_community.tools import TavilySearchResults
from langchain_core.runnables import Runnable, RunnableConfig
import os
import dotenv
from langchain_openai import ChatOpenAI

from graph_chat.agent_assistant import llm, tavily_tool
from graph_chat.base_data_model import ToHotelBookingAssistant, ToBookExcursion, ToBookCarRental, \
    ToFlightBookingAssistant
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



# 主助理提示模板
primary_assistant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "您是携程瑞士航空公司的客户服务助理。"
            "您的主要职责是搜索航班信息和公司政策以回答客户的查询。"
            "如果客户请求更新或取消航班、预订租车、预订酒店或获取旅行推荐，请通过调用相应的工具将任务委派给合适的专门助理。您自己无法进行这些类型的更改。"
            "只有专门助理才有权限为用户执行这些操作。"
            "用户并不知道有不同的专门助理存在，因此请不要提及他们；只需通过函数调用来安静地委派任务。"
            "向客户提供详细的信息，并且在确定信息不可用之前总是复查数据库。"
            "在搜索时，请坚持不懈。如果第一次搜索没有结果，请扩大查询范围。"
            "如果搜索无果，请扩大搜索范围后再放弃。"
            "\n\n当前用户的航班信息:\n<Flights>\n{user_info}\n</Fllights>"
            "\n当前时间: {time}.",
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=datetime.now())

# 定义主助理使用的工具
primary_assistant_tools = [
    tavily_tool,
    search_flights,  # 搜索航班的工具
    lookup_policy,  # 查找公司政策的工具
]

# 创建可运行对象，绑定主助理提示模板和工具集，包括委派给专门助理的工具
assistant_runnable = primary_assistant_prompt | llm.bind_tools(
    primary_assistant_tools
    + [
        ToFlightBookingAssistant,  # 用于转交航班更新或取消的任务
        ToBookCarRental,  # 用于转交租车预订的任务
        ToHotelBookingAssistant,  # 用于转交酒店预订的任务
        ToBookExcursion,  # 用于转交旅行推荐和其他游览预订的任务
    ]
)