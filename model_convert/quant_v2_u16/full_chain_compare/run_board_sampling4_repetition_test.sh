#!/usr/bin/env bash
# Board-side end-to-end test for the four-input sampled local-fixed candidate.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
REFERENCE_DIR="${REFERENCE_DIR:-${WORK_DIR}/reports/repetition_diagnosis/onnx_today_fixed_sampling4_20260724}"
CANDIDATE_DIR="${CANDIDATE_DIR:-${WORK_DIR}/builds/tts_local_fixed_sampled_frame_sampling4_u16}"

if [[ ! -f "${REFERENCE_DIR}/onnx_reference.json" ]]; then
    echo "missing ONNX reference: ${REFERENCE_DIR}/onnx_reference.json" >&2
    exit 2
fi
if [[ ! -f "${CANDIDATE_DIR}/tts_local_fixed_sampled_frame.axmodel" ]]; then
    echo "missing sampled candidate: ${CANDIDATE_DIR}/tts_local_fixed_sampled_frame.axmodel" >&2
    exit 2
fi

echo "Reference: ${REFERENCE_DIR}"
echo "Candidate: ${CANDIDATE_DIR}"
echo "The report will check natural stopping and exact token cycles in addition to A/B metrics."

REFERENCE_DIR="${REFERENCE_DIR}" WORK_DIR="${WORK_DIR}" \
    bash "${SCRIPT_DIR}/run_axmodel_board.sh" \
    --axmodel-dir "${CANDIDATE_DIR}" \
    --warmup \
    "$@"
