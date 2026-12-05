"""Unit tests for agy-acpbox multi-provider configuration loading."""

import os
from acpbox.config import Settings, expand_env_vars, load_config


def test_default_config_fallback():
    """Verify load_config without a file creates default agy ACP provider with port 8001."""
    cfg = load_config()
    assert cfg.gateway.port == 8001
    assert cfg.gateway.default_provider == "agy"
    assert len(cfg.acp_providers) == 1
    assert cfg.acp_providers[0].id == "agy"
    assert cfg.acp_providers[0].process_mode == "per_request"
    assert cfg.acp_providers[0].max_concurrency == 4
    assert cfg.acp_providers[0].allow_agent_tools is False
    assert cfg.acp_providers[0].include_default_customizations is False
    assert "--disable-telemetry" in cfg.acp_providers[0].command
    assert "--dangerously-skip-permissions" not in cfg.acp_providers[0].command
    assert len(cfg.openai_providers) == 0
    assert len(cfg.virtual_models) == 0


def test_expand_env_vars():
    """Verify expand_env_vars correctly expands existing, default, and missing env vars."""
    os.environ["TEST_ACP_KEY"] = "sk-test-12345"
    try:
        text = "key: ${TEST_ACP_KEY}, fallback: ${NONEXISTENT_VAR:-my_default}, empty: ${ANOTHER_MISSING}"
        expanded = expand_env_vars(text)
        assert "key: sk-test-12345" in expanded
        assert "fallback: my_default" in expanded
        assert "empty: " in expanded
    finally:
        del os.environ["TEST_ACP_KEY"]


def test_load_yaml_config(tmp_path):
    """Verify loading a complete YAML multi-provider config file."""
    yaml_content = """
gateway:
  host: "0.0.0.0"
  port: 8001
  default_provider: "agy"

acp_providers:
  - id: "agy"
    command: ["agy", "acp", "--stdio"]
    models: ["gemini-3.8-flash-high"]
  - id: "opencode"
    command: ["opencode", "acp"]
    models: ["default"]

openai_providers:
  - id: "wusrouter"
    base_url: "https://wusrouter.com/v1"
    api_key: "sk-ws-test"
    default_model: "wusrouter/qwen3.8-flash:free"
  - id: "logfare"
    base_url: "https://logfare.ai/v1"
    api_key: "lfu-test"
    default_model: "glm-5.3-flash"

virtual_models:
  "fast-free":
    provider: "wusrouter"
    upstream_model: "wusrouter/qwen3.8-flash:free"
"""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml_content, encoding="utf-8")

    cfg = load_config(str(config_file))
    assert cfg.gateway.host == "0.0.0.0"
    assert cfg.gateway.port == 8001
    assert len(cfg.acp_providers) == 2
    assert cfg.acp_providers[0].id == "agy"
    assert cfg.acp_providers[1].id == "opencode"
    assert len(cfg.openai_providers) == 2
    assert cfg.openai_providers[0].id == "wusrouter"
    assert cfg.openai_providers[0].base_url == "https://wusrouter.com/v1"
    assert cfg.openai_providers[1].id == "logfare"
    assert "fast-free" in cfg.virtual_models
    assert cfg.virtual_models["fast-free"].provider == "wusrouter"


def test_load_config_with_custom_settings():
    """Verify load_config honors custom Settings instance when path is None."""
    custom_s = Settings(
        port=9090,
        agent="special-agent",
        disable_telemetry=False,
    )
    cfg = load_config(settings=custom_s)
    assert cfg.gateway.port == 9090
    assert cfg.acp_providers[0].agent == "special-agent"
    assert cfg.acp_providers[0].disable_telemetry is False
    assert "--disable-telemetry" not in cfg.acp_providers[0].command


def test_find_config_file_explicit_and_env(tmp_path, monkeypatch):
    """Verify find_config_file resolves explicit path, env var, or local file."""
    from acpbox.config import find_config_file

    # 1. Explicit path
    test_yaml = tmp_path / "custom.yaml"
    test_yaml.write_text("gateway:\n  port: 7000\n", encoding="utf-8")
    assert find_config_file(str(test_yaml)) == str(test_yaml.resolve())

    # 2. Env variable
    monkeypatch.setenv("AGY_ACPBOX_CONFIG", str(test_yaml))
    assert find_config_file() == str(test_yaml.resolve())

    # 3. Nonexistent explicit path returns None if no env/local
    monkeypatch.delenv("AGY_ACPBOX_CONFIG")
    assert find_config_file("/non/existent/path.yaml") is None


def test_load_config_auto_discover(monkeypatch, tmp_path):
    """Verify load_config(auto_discover=True) loads config via env discovery."""
    cfg_file = tmp_path / "env_discovered.yaml"
    cfg_file.write_text(
        "gateway:\n  port: 8088\nacp_providers:\n  - id: custom-acp\n    command: ['dummy']\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AGY_ACPBOX_CONFIG", str(cfg_file))
    cfg = load_config(auto_discover=True)
    assert cfg.gateway.port == 8088
    assert cfg.acp_providers[0].id == "custom-acp"


def test_load_yaml_acp_lifecycle_and_lockdown_fields(tmp_path):
    """Verify YAML loading parses process_mode, max_concurrency, allow_agent_tools, and include_default_customizations."""
    yaml_content = """
acp_providers:
  - id: "agy"
    command: ["agy", "acp", "--stdio"]
    process_mode: "per_request"
    max_concurrency: 6
    allow_agent_tools: false
    include_default_customizations: false
    disable_telemetry: true
    dangerously_skip_permissions: false
    models: ["gemini-4-hydrogen-high"]
  - id: "legacy"
    command: ["agy", "acp", "--stdio"]
    process_mode: "persistent"
    max_concurrency: 2
    allow_agent_tools: true
    include_default_customizations: true
    dangerously_skip_permissions: true
"""
    cfg_file = tmp_path / "acp_modes.yaml"
    cfg_file.write_text(yaml_content, encoding="utf-8")

    cfg = load_config(str(cfg_file))
    agy_cfg = cfg.acp_providers[0]
    assert agy_cfg.process_mode == "per_request"
    assert agy_cfg.max_concurrency == 6
    assert agy_cfg.allow_agent_tools is False
    assert agy_cfg.include_default_customizations is False
    assert agy_cfg.dangerously_skip_permissions is False

    legacy_cfg = cfg.acp_providers[1]
    assert legacy_cfg.process_mode == "persistent"
    assert legacy_cfg.max_concurrency == 2
    assert legacy_cfg.allow_agent_tools is True
    assert legacy_cfg.include_default_customizations is True
    assert legacy_cfg.dangerously_skip_permissions is True
