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



def create_assistant_node() -> CtripAssistant:



    return CtripAssistant(runnable)
