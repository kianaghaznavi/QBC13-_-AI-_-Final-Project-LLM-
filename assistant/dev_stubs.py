"""DEVELOPMENT ONLY stand-ins; not full-system integrations."""
from assistant.schemas import ModuleResult
def module_stub(module, answer=''):
    return ModuleResult(module=module,answer=answer,warnings=['DEVELOPMENT_ONLY_STUB'])
