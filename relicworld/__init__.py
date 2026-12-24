"""RelicWorld: Stateful 3D Spatial Interactive Environment for Local 8B Fragment Reassembly Agents.

Core modules:
  - state.py:    RelicWorldState, ConflictMap, CandidateHypothesis, Snapshot, DiagnosticReport
  - renderer.py: Multi-modal observation renderer (Global Shaded, Active Seam Zoom,
                 Exact Mesh-Plane Orthogonal Cross-Section Slice, Semantic Conflict Highlight)
  - pomdp.py:    Calibrated belief distribution b_t, belief entropy H(b_t), computable EIG,
                 and finite-budget cost-penalized action utility J(a | s_t)
  - actions.py:  Hierarchical structured discrete action space + pose-graph-propagating
                 mid-level geometric repairs (including conditional awakening of
                 anchor_axial_ring and coplanar_jigsaw)
  - env.py:      RelicWorldEnv (reset / step / fast-slow path routing / snapshot rollback)
  - agent.py:    Strictly separated POMDP pure-geometry policy vs Frozen 8B multimodal
                 policy with 4 controlled ablation modes
"""
from .state import (
    RelicWorldState,
    CandidateHypothesis,
    ConflictMap,
    DiagnosticReport,
    SemanticChannel,
    Snapshot,
    compute_conflict_map,
    diagnose_state,
)
from .pomdp import (
    belief_entropy,
    compute_belief,
    compute_obs_eig,
    compute_repair_expected_gain,
    score_action_utility,
)
from .renderer import (
    render_branch_comparison_board,
    render_cross_section_slice,
    render_diagnostic_board,
    render_global_multiview,
    render_seam_closeup,
    render_semantic_conflict_view,
)
from .actions import ActionSpec, execute_action, generate_legal_actions
from .ops import (
    op_estimate_axis,
    op_local_icp_align,
    op_match_fracture_pair,
    op_rearrange_subassembly,
    op_regenerate_assembly,
    op_replace_adjacency,
)
from .env import RelicWorldConfig, RelicWorldEnv
from .agent import (
    AblationMode,
    Frozen8BAgent,
    LocalQwen3VLBackend,
    POMDPGeometryPolicy,
    run_episode,
)

__all__ = [
    "SemanticChannel",
    "ConflictMap",
    "DiagnosticReport",
    "CandidateHypothesis",
    "Snapshot",
    "RelicWorldState",
    "compute_conflict_map",
    "diagnose_state",
    "compute_belief",
    "belief_entropy",
    "compute_obs_eig",
    "compute_repair_expected_gain",
    "score_action_utility",
    "render_global_multiview",
    "render_seam_closeup",
    "render_cross_section_slice",
    "render_semantic_conflict_view",
    "render_diagnostic_board",
    "render_branch_comparison_board",
    "ActionSpec",
    "generate_legal_actions",
    "execute_action",
    "RelicWorldConfig",
    "RelicWorldEnv",
    "AblationMode",
    "POMDPGeometryPolicy",
    "LocalQwen3VLBackend",
    "Frozen8BAgent",
    "run_episode",
]
