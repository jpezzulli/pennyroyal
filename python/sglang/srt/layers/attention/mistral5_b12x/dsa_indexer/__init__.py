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
"""In-tree FP8 DSA indexer kernels.

Adapted from Local Inference Lab ``flashinfer`` @
84fa0d615efcf8432e3884a4983c3f2909bc15b6, tree
``flashinfer/experimental/b12x/attention/dsa_indexer/`` @
b4ac8a4e121a5f024e8d817473a8315b0f656867 (PRs #599, #606, #610, Apache-2.0).
See ``SOURCES.md`` beside this file for the file-by-file mapping and for every
adaptation made while carrying the code.

Unlike the donor's ``__init__``, this package imports nothing: the kernels are
compiled lazily on first use, and an unsupported or half-installed FlashInfer
has to surface from :func:`..create_indexer` as one clear error rather than as an
import failure of every attention backend.
"""
