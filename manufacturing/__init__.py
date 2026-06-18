"""Connected-factory tab for the Houston AI Tour showcase.

Absorbs the standalone Foundry-Foresight app: 4 simulated machines, a
background sensor thread, on-device NPU diagnostics, and a Dynamics 365
customer-management mock layer.

All cloud calls (D365 push, ERP sync, customer-360 fetch) are mocked so the
local-AI story is the only live thing.
"""
from . import sim, d365, handlers  # noqa: F401
