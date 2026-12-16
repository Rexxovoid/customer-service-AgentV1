import pytest

from orderagent.agents.agent_factory import create_order_agent
from orderagent.repositories import JsonOrderRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.settings import Settings
from tests.fake_chat_model import ScriptedChatModel


@pytest.fixture
def build_agent(tmp_path):
    """共用官方执行图，但让每个用例的售后、记忆和经验库留在各自的临时目录。"""

    def build(responses, *, gateway=None, **settings):
        model = ScriptedChatModel(responses=responses)
        config = Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3", **settings)
        return create_order_agent(config, model=model, handoff_gateway=gateway), model

    return build


@pytest.fixture
def order_repository():
    return JsonOrderRepository(Settings().orders_path)


@pytest.fixture
def context():
    return ToolContext(user_id="DEMO-U-001")
