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
"""Shared scratch geometry carried with the in-tree indexer kernels.

Adapted from ``flashinfer/experimental/b12x/attention/_shared/`` at the donor
revision named in ``SOURCES.md``. The CuTe copy/ops helpers this code also uses
are taken from the installed ``b12x`` instead; only the fused-indexer scratch
layout, which is newer than stock 0.7.5.post1, is carried here.
"""
