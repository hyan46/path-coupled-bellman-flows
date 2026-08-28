from agents.c51 import C51Agent
from agents.codac import CODACAgent
from agents.fbrac import FBRACAgent
from agents.fql import FQLAgent
from agents.ifql import IFQLAgent
from agents.iql import IQLAgent
from agents.iqn import IQNAgent
from agents.cc_sw_flow import CCSWFlowAgent
from agents.lambda_flow import LambdaFlowAgent
from agents.rebrac import ReBRACAgent
from agents.value_flows import ValueFlowsAgent

agents = dict(
    c51=C51Agent,
    codac=CODACAgent,
    fbrac=FBRACAgent,
    fql=FQLAgent,
    ifql=IFQLAgent,
    iql=IQLAgent,
    iqn=IQNAgent,
    cc_sw_flow=CCSWFlowAgent,
    lambda_flow=LambdaFlowAgent,
    rebrac=ReBRACAgent,
    value_flows=ValueFlowsAgent,
)