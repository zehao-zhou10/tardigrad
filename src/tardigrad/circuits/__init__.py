"""Circuit discovery and weight replacement for reasoning-localized components."""

from tardigrad.circuits.discovery import discover_circuit, load_circuit_report, select_circuit
from tardigrad.circuits.replacement import run_circuit_replacement
from tardigrad.circuits.structures import CircuitStructure, parse_structure

__all__ = [
    "CircuitStructure",
    "discover_circuit",
    "load_circuit_report",
    "parse_structure",
    "run_circuit_replacement",
    "select_circuit",
]
