"""材料逆向设计遗传 / 进化优化（pymoo：NSGA-II/III、MOEA/D、SMS-EMOA、DE）。"""

from ga.bandgap_proxy import compute_bandgap_proxy, gesn_strained_bandgap_model
from ga.design_space import DesignSpace, DesignVariable
from ga.optimizer import GAAlgorithm, GAConfig, GAResult, run_ga_optimization
from ga.presets import gesn_strained_1550nm_design_space, load_preset
from ga.space_builder import build_default_design_space, infer_design_space_from_context

__all__ = [
    "DesignSpace",
    "DesignVariable",
    "GAAlgorithm",
    "GAConfig",
    "GAResult",
    "run_ga_optimization",
    "build_default_design_space",
    "infer_design_space_from_context",
    "compute_bandgap_proxy",
    "gesn_strained_bandgap_model",
    "gesn_strained_1550nm_design_space",
    "load_preset",
]
