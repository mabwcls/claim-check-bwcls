"""claim-check: a reproducibility auditor for agentic single-cell analysis.

Audits an AI agent's Perturb-seq analysis by checking whether what the agent
*claimed* it did matches what it *actually executed*, across four weighty steps:
QC filtering, normalization, differential expression, and guide assignment.

Two verification channels:
  * Channel A (primary): runtime wrappers that record real arguments, array
    shapes, and statistical fingerprints at execution time. This is ground truth.
  * Channel B (bonus): prose-diff of the agent's reasoning text.

See the project brief for the full specification.
"""

from claimcheck.records import (
    Claim,
    Diff,
    Observation,
    Severity,
    Step,
    Verdict,
)

__all__ = [
    "Claim",
    "Observation",
    "Diff",
    "Verdict",
    "Severity",
    "Step",
]

__version__ = "0.1.0"
