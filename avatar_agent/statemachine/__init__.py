"""数字人状态机：配置加载校验（config）、参考实现（engine）、时序用例回放（cases）。"""

from .cases import CaseResult, load_cases, run_cases
from .config import STATES, StateMachineConfig, StateMachineConfigError, load_state_machine_config, parse_config
from .engine import AvatarStateMachine, DispatchResult, StateMachineError

__all__ = [
    "STATES",
    "AvatarStateMachine",
    "CaseResult",
    "DispatchResult",
    "StateMachineConfig",
    "StateMachineConfigError",
    "StateMachineError",
    "load_cases",
    "load_state_machine_config",
    "parse_config",
    "run_cases",
]
