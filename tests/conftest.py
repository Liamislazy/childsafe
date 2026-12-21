import pytest


@pytest.fixture
def known_hazards_only(request, monkeypatch):
    """Pin the known-hazard policy (rules.any_object_danger off) for a test module that checks which
    categories may reach DANGER. The any-object rule has its own tests in test_any_object_danger.py."""
    real = request.module.load_config

    def load_config(*args, **kwargs):
        cfg = real(*args, **kwargs)
        cfg['rules']['any_object_danger'] = False
        return cfg
    monkeypatch.setattr(request.module, 'load_config', load_config)
