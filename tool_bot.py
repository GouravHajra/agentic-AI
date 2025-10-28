from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
# from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
# from langchain_community.tools import DuckDuckGoSearchRun
# from ddgs import DDGS
from langchain_core.tools import tool
from dotenv import load_dotenv
import sqlite3
import requests
import pandas as pd
import numpy as np
# from statsmodels.tsa.seasonal import seasonal_decompose
# import matplotlib.pyplot as plt
from typing import Optional

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.1
)

@tool
def revenue_trend_analysis(category: str, store_id: Optional[int]=None) -> str:
    """
    Use the given DataFrame with 'category', 'store_id', 'date', and 'revenue' columns,
    If store_id is provided, filter by store_id and
    perform trend analysis on revenue based on category else perform trend analysis on revenue based on category.
    """
    pd.set_option('display.max_columns', None)
    df = pd.read_csv('cpg_data.csv', parse_dates=['date'])
    filtered_df = df[df["category"] == category][["category", "date", "revenue","store_id"]]
    if store_id:
        filtered_df = filtered_df[filtered_df["store_id"] == store_id]
    
    # Ensure the 'date' column is in datetime format
    filtered_df['date'] = pd.to_datetime(filtered_df['date'])
    
    # Set the date as the index
    filtered_df.set_index('date', inplace=True)
    
    # Resample the data to ensure it's in a regular time series format (e.g., daily)
    ts = filtered_df['revenue'].resample('D').sum().fillna(0)
    
    # Perform seasonal decomposition
    try:
        decomposition = seasonal_decompose(ts, model='additive', period=30)
        trend = decomposition.trend
        seasonal = decomposition.seasonal
        residual = decomposition.resid
        
        # Plot the results
        plt.figure(figsize=(12, 8))
        plt.subplot(411)
        plt.plot(ts, label='Original')
        plt.legend(loc='upper left')
        plt.subplot(412)
        plt.plot(trend, label='Trend', color='orange')
        plt.legend(loc='upper left')
        plt.subplot(413)
        plt.plot(seasonal, label='Seasonality', color='green')
        plt.legend(loc='upper left')
        plt.subplot(414)
        plt.plot(residual, label='Residuals', color='red')
        plt.legend(loc='upper left')
        plt.tight_layout()
        plt.savefig('trend_analysis.png')
        
        return f"Trend analysis completed. The plot has been saved as 'trend_analysis.png'."
    except Exception as e:
        return {"error": str(e)}

@tool
def get_distinct_values(column_name: str) -> list:
    """Fetch data from the URL and return distinct values in the specified column."""
    pd.set_option('display.max_columns', None)
    data = pd.read_csv('cpg_data.csv', parse_dates=['date'])
    distinct_values = data[column_name].dropna().unique().tolist()
    return distinct_values

@tool
def category_with_highest_avg_revenue() -> str:
    """
    Use the given DataFrame with 'category', 'revenue', and 'units_sold' columns,
    return the category with the highest average revenue.
    """
    pd.set_option('display.max_columns', None)
    df = pd.read_csv('cpg_data.csv', parse_dates=['date'])
    avg = df.groupby('store_id').groupby('category').agg(
                avg_revenue=('revenue', 'mean'),
                avg_units=('units_sold', 'mean')
            ).reset_index().sort_values(by='avg_revenue', ascending=False).head(1)
    # return str(avg.category.values[0])
    try:
        return {"category": avg.to_dict(orient='records')[0]['category'], "revenue": avg.to_dict(orient='records')[0]['avg_revenue'], "units_sold": avg.to_dict(orient='records')[0]['avg_units']}
    except Exception as e:
        return {"error": str(e)}
    
@tool
def region_performance(region: str) -> dict:
    """
    Given a region, return the total revenue and total units sold in that region.
    """
    pd.set_option('display.max_columns', None)
    df = pd.read_csv('cpg_data.csv', parse_dates=['date'])
    try:
        region_df = df[df['store_region'] == region]
        total_revenue = region_df['revenue'].sum()
        total_units_sold = region_df['units_sold'].sum()
        return {"region": region, "total_revenue": int(total_revenue), "total_units_sold": int(total_units_sold)}
    except Exception as e:
        return {"error": str(e)}
    
@tool
def store_performance(store_no :int )-> str:
    """
    Use the given DataFrame with 'store_id', 'date', 'revenue', and 'units_sold' columns,
    return the total revenue based on store_id.
    """
    pd.set_option('display.max_columns', None)
    df = pd.read_csv('cpg_data.csv', parse_dates=['date'])
    filtered_df = df[df["store_id"] == store_no][["store_id", "revenue", "units_sold"]]
    total_revenue = filtered_df['revenue'].sum()
    total_units_sold = filtered_df['units_sold'].sum()
    
    try:
        return {"store_id": filtered_df.to_dict(orient='records')[0]['store_id'], "total_revenue":int(total_revenue) , "total_units": int(total_units_sold)}
    except Exception as e:
        return {"error": str(e)}
    
@tool
def category_performance(category: str,store_id: Optional[int]=None,region:  Optional[str]=None) -> str:
    """
    Use the given DataFrame with 'category', 'date', 'revenue', and 'units_sold' columns,
    If region is provided, filter by region or
    If store_id is provided, filter by store_id and
    return the total revenue based on category else return total revenue based on category.
    """
    pd.set_option('display.max_columns', None)
    df = pd.read_csv('cpg_data.csv', parse_dates=['date'])
    filtered_df = df[df["category"] == category][["category", "revenue", "units_sold","store_id"]]
    total_revenue = filtered_df['revenue'].sum()
    total_units_sold = filtered_df['units_sold'].sum()
    if region:
        filtered_df = filtered_df[df["store_region"] == region]
        total_revenue = filtered_df['revenue'].sum()
        total_units_sold = filtered_df['units_sold'].sum()
    if store_id:
        filtered_df = filtered_df[filtered_df["store_id"] == store_id]
        total_revenue = filtered_df['revenue'].sum()
        total_units_sold = filtered_df['units_sold'].sum()
    try:
        if store_id:
            return {"category": filtered_df.to_dict(orient='records')[0]['category'], "store_id": filtered_df.to_dict(orient='records')[0]['store_id'], "total_revenue":int(total_revenue) , "total_units": int(total_units_sold)}
        elif region:
            return {"category": filtered_df.to_dict(orient='records')[0]['category'], "region": region, "total_revenue":int(total_revenue) , "total_units": int(total_units_sold)}
        else:
            return {"category": filtered_df.to_dict(orient='records')[0]['category'], "total_revenue":int(total_revenue) , "total_units": int(total_units_sold)}
    except Exception as e:
        return {"error": str(e)}
    
@tool
def promo_simulation(store_id: int, category: str, discount_percentage: float, duration_days: int) -> str:
    """
    Simulate the impact of a promotional discount on sales for a given store and category.
    Parameters:
    - store_id: The ID of the store where the promotion is applied.
    - category: The product category for which the promotion is applied.
    - discount_percentage: The percentage discount offered during the promotion.
    - duration_days: The duration of the promotion in days.
    
    Returns:
    A summary of the simulated impact on sales and revenue.
    """
    pd.set_option('display.max_columns', None)
    df = pd.read_csv('cpg_data.csv', parse_dates=['date'])
    
    # Filter data for the specified store and category
    filtered_df = df[(df["store_id"] == store_id) & (df["category"] == category)][["date", "revenue", "units_sold"]]
    
    if filtered_df.empty:
        return {"error": "No data found for the specified store and category."}
    
    # Calculate average daily revenue and units sold before promotion
    avg_daily_revenue = filtered_df['revenue'].mean()
    avg_daily_units = filtered_df['units_sold'].mean()
    
    # Simulate the impact of the promotion
    # Assuming a simple model where a discount increases units sold by a factor proportional to the discount percentage
    increase_factor = 1 + (discount_percentage / 100) * 1.5  # 1.5 is an assumed elasticity factor
    simulated_units_sold = avg_daily_units * increase_factor
    simulated_revenue = simulated_units_sold * (avg_daily_revenue / avg_daily_units) * (1 - discount_percentage / 100)
    
    total_simulated_revenue = simulated_revenue * duration_days
    total_simulated_units = simulated_units_sold * duration_days
    
    try:
        return {
            "store_id": store_id,
            "category": category,
            "duration_days": duration_days,
            "discount_percentage": discount_percentage,
            "total_simulated_revenue": int(total_simulated_revenue),
            "total_simulated_units_sold": int(total_simulated_units)
        }
    except Exception as e:
        return {"error": str(e)}
    

tools = [revenue_trend_analysis,store_performance,region_performance,category_performance,promo_simulation,get_distinct_values]
llm_with_tools = llm.bind_tools(tools)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

tool_node = ToolNode(tools)
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node",tools_condition)
graph.add_edge('tools', 'chat_node')

chatbot = graph.compile(checkpointer=checkpointer)

def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)