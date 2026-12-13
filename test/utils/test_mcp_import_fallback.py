import importlib
import sys
import types
from unittest.mock import patch


def test_agent_modules_import_without_mcp_streamable_http():
    fake_pydantic_ai = types.ModuleType("pydantic_ai")
    fake_pydantic_ai.Agent = object
    fake_mcp = types.ModuleType("pydantic_ai.mcp")
    fake_oai = types.ModuleType("rdagent.oai.backend.pydantic_ai")
    fake_oai.get_agent_model = lambda *args, **kwargs: None

    fake_nest = types.ModuleType("nest_asyncio")
    fake_prefect = types.ModuleType("prefect")
    fake_prefect.task = lambda *a, **k: (lambda fn: fn)
    fake_cache_policies = types.ModuleType("prefect.cache_policies")
    fake_cache_policies.INPUTS = None

    modules = {
        "nest_asyncio": fake_nest,
        "prefect": fake_prefect,
        "prefect.cache_policies": fake_cache_policies,
        "pydantic_ai": fake_pydantic_ai,
        "pydantic_ai.mcp": fake_mcp,
        "rdagent.oai.backend.pydantic_ai": fake_oai,
    }

    for mod_name in ("rdagent.components.agent.base", "rdagent.components.agent.context7", "rdagent.components.agent.rag"):
        sys.modules.pop(mod_name, None)

    with patch.dict(sys.modules, modules):
        base = importlib.import_module("rdagent.components.agent.base")
        assert base.MCPServerStreamableHTTP is None

        # Also verify fallback to MCPServerHTTP when available
        class _DummyHTTP:
            pass

        fake_mcp.MCPServerHTTP = _DummyHTTP
        sys.modules.pop("rdagent.components.agent.base", None)
        base = importlib.import_module("rdagent.components.agent.base")
        assert base.MCPServerStreamableHTTP is _DummyHTTP
