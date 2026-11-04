"""Per-primitive reasoning suites, discovery, proof batteries, and Stage B repair."""

from tardigrad.primitives.catalog import PRIMITIVE_IDS, PrimitiveSpec, primitive_spec
from tardigrad.primitives.discovery import discover_primitive_circuit
from tardigrad.primitives.proof import run_proof_battery
from tardigrad.primitives.report import write_primitive_proof_report
from tardigrad.primitives.stage_b import run_stage_b_arms
from tardigrad.primitives.step_metrics import baseline_table, measure_primitive_step_accuracy
from tardigrad.primitives.steps import StepRecord, episode_row, off_target_episode, steps_from_meta
from tardigrad.primitives.suites import build_primitive_suite, suite_summary

__all__ = [
    "PRIMITIVE_IDS",
    "PrimitiveSpec",
    "StepRecord",
    "baseline_table",
    "build_primitive_suite",
    "discover_primitive_circuit",
    "measure_primitive_step_accuracy",
    "primitive_spec",
    "run_proof_battery",
    "run_stage_b_arms",
    "suite_summary",
    "write_primitive_proof_report",
]
