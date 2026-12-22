# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fused-merge modes the in-tree indexer carries.

Carved out of the donor's ``attention/dsa_indexer/_tuning.py``: this tree selects
its route and its streamed supertile explicitly, so the tuning contract, the
knob space, the MXFP4 configuration and the environment overrides in that module
do not apply here. What does is the four-value merge vocabulary the donor's
planner and fused kernel validate against, carried verbatim.

Source: Local Inference Lab ``flashinfer`` @
84fa0d615efcf8432e3884a4983c3f2909bc15b6, tree
``flashinfer/experimental/b12x/attention/dsa_indexer/_tuning.py`` @
b4ac8a4e121a5f024e8d817473a8315b0f656867 (Apache-2.0), lines 31-34.
"""

FUSED_MERGE_AUTO = "auto"
FUSED_MERGE_COOPERATIVE = "cooperative"
FUSED_MERGE_SERIAL = "serial"
FUSED_MERGE_CHOICES = (FUSED_MERGE_AUTO, FUSED_MERGE_COOPERATIVE, FUSED_MERGE_SERIAL)

__all__ = [
    "FUSED_MERGE_AUTO",
    "FUSED_MERGE_CHOICES",
    "FUSED_MERGE_COOPERATIVE",
    "FUSED_MERGE_SERIAL",
]
