# Copyright 2023-2024 SGLang Team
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
# ==============================================================================
"""The baseclass of a backend for reasoner grammar-guided constrained decoding."""

import json
import logging
from typing import List, Optional, Sequence, Tuple, Union

import torch
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from sglang.srt.environ import envs
from sglang.srt.parser.reasoning_parser import ReasoningParser, _single_token_id
from sglang.srt.utils.token_sequence_matcher import TokenSequenceMatcher

from .base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
    InvalidGrammarObject,
)

logger = logging.getLogger(__name__)


class ReasonerGrammarObject(BaseGrammarObject):
    """Defers answer grammar until reasoning ends, with native v15 transitions."""

    def __init__(
        self,
        grammar: Optional[BaseGrammarObject],
        think_end_ids: Sequence[int],
        think_excluded_token_ids: Optional[List[int]] = None,
        max_think_tokens: int = -1,
        enable_token_filter: bool = False,
        token_filter_fn=None,
        allocate_vocab_mask_fn=None,
        move_vocab_mask_fn=None,
        apply_vocab_mask_fn=None,
        think_start_id: Optional[int] = None,
        duplicate_think_start_id: Optional[int] = None,
        tool_start_id: Optional[int] = None,
        eos_token_ids: Optional[Sequence[int]] = None,
        explicit_thinking_budget: bool = False,
        max_new_tokens: Optional[int] = None,
    ):
        super().__init__()
        self.grammar = grammar
        self.think_start_id = think_start_id
        self.duplicate_think_start_id = (
            duplicate_think_start_id
            if duplicate_think_start_id is not None
            else think_start_id
        )
        self.think_end_ids = tuple(think_end_ids)
        self._think_end_matcher = TokenSequenceMatcher(self.think_end_ids)
        self.tool_start_id = tool_start_id
        self.eos_token_ids = frozenset(eos_token_ids or ())
        self.think_excluded_token_ids = think_excluded_token_ids
        self.max_think_tokens = max_think_tokens
        self.explicit_thinking_budget = explicit_thinking_budget
        self.max_new_tokens = max_new_tokens
        self.enable_token_filter = enable_token_filter
        self.token_filter_fn = token_filter_fn
        self.allocate_vocab_mask_fn = allocate_vocab_mask_fn
        self.move_vocab_mask_fn = move_vocab_mask_fn
        self.apply_vocab_mask_fn = apply_vocab_mask_fn
        self.reasoning_in_grammar = False
        self._awaits_opener = False
        self._initial_reasoning = False
        self._deferred_grammar_started = False
        self.tokens_in_think = -1
        self.tokens_after_end = -1
        self._matched_think_end_tokens = 0
        self._thinking_match_history: List = []
        # Native v15 can reopen reasoning. Keep snapshots only on that path;
        # other detectors retain the original counter-based rollback.
        self._state_history: List[Tuple] = []
        self._initial_state = None

    @property
    def _native_v15(self) -> bool:
        return self.reasoning_in_grammar or (
            (self.think_start_id is not None or self.tool_start_id is not None)
            and self.enable_token_filter
        )

    def _snapshot(self) -> Tuple:
        return (
            self.tokens_in_think,
            self.tokens_after_end,
            self._matched_think_end_tokens,
            self._awaits_opener,
        )

    def _restore(self, snapshot: Tuple) -> None:
        (
            self.tokens_in_think,
            self.tokens_after_end,
            self._matched_think_end_tokens,
            self._awaits_opener,
        ) = snapshot

    def maybe_init_reasoning(self, reasoning: bool):
        if self._native_v15:
            self.current_token = None
        self._initial_reasoning = reasoning
        self._deferred_grammar_started = False
        self._matched_think_end_tokens = 0
        self._thinking_match_history.clear()
        self._state_history.clear()
        self._awaits_opener = (
            self._native_v15
            and self.think_start_id is not None
            and self.enable_token_filter
            and not reasoning
        )
        if self._awaits_opener:
            self.tokens_in_think = -1
            self.tokens_after_end = -1
        elif reasoning:
            self.tokens_in_think = 0
            self.tokens_after_end = -1
        else:
            self.tokens_in_think = -1
            self.tokens_after_end = 0
        self._initial_state = self._snapshot() if self._native_v15 else None

    def set_thinking_budget(
        self, budget: int, max_new_tokens: Optional[int] = None
    ) -> None:
        if budget < 0:
            raise ValueError("thinking_budget must be nonnegative")
        self.explicit_thinking_budget = True
        self.max_new_tokens = max_new_tokens
        if self.max_think_tokens == budget and self.enable_token_filter:
            return
        self.max_think_tokens = budget
        self.enable_token_filter = True
        if self._native_v15 and self._initial_state is None:
            self._initial_state = self._snapshot()
        if not self._decoding_started():
            self.maybe_init_reasoning(self._initial_reasoning)

    def set_reasoning_in_grammar(self) -> None:
        if self._decoding_started():
            raise RuntimeError("the grammar must cover reasoning before decoding")
        self.reasoning_in_grammar = True
        if self._native_v15 and self._initial_state is None:
            self.current_token = None
            self._initial_state = self._snapshot()

    def _decoding_started(self) -> bool:
        return (
            self.current_token is not None
            or bool(self._thinking_match_history)
            or bool(self._state_history)
        )

    def _grammar_active(self) -> bool:
        return self.grammar is not None and (
            self.reasoning_in_grammar or self._is_generation()
        )

    def _is_thinking(self):
        return self.tokens_in_think >= 0 and self.tokens_after_end == -1

    def _is_generation(self):
        return self.tokens_after_end >= 0

    def _accept_inner_tokens(self, tokens: Sequence[int]) -> int:
        if self.grammar is None or self.grammar.is_terminated() is True:
            return 0
        for token in tokens:
            if self.grammar.accept_token(token) is False:
                raise ValueError(f"Token not accepted by grammar: {token}")
        return len(tokens)

    def _grammar_allows(self, tokens: Sequence[int]) -> bool:
        """Probe a native transition without reading a device mask."""
        if self.grammar is None or not tokens:
            return True
        if self.grammar.is_terminated() is True:
            return False
        grammar = self.grammar
        old_current = grammar.current_token
        old_finished = grammar.finished
        accepted = 0
        try:
            for token in tokens:
                if grammar.accept_token(token) is False:
                    return False
                accepted += 1
            return True
        except (ValueError, RuntimeError):
            return False
        finally:
            if accepted:
                grammar.rollback(accepted)
            grammar.current_token = old_current
            grammar.finished = old_finished

    def transfer_state(self, token: int, duplicate_opener: bool = False) -> None:
        if self._awaits_opener:
            self._awaits_opener = False
            if token == self.think_start_id:
                self.tokens_in_think = 0
                self.tokens_after_end = -1
            else:
                self.tokens_in_think = -1
                self.tokens_after_end = 0
            return
        if self._is_thinking():
            if self._native_v15 and token == self.tool_start_id:
                self._matched_think_end_tokens = 0
                self.tokens_after_end = 0
                return
            if duplicate_opener:
                return
            previous_match = self._matched_think_end_tokens
            if not self._native_v15:
                self._thinking_match_history.append(previous_match)
            matched = self._think_end_matcher.advance(previous_match, token)
            if matched == len(self._think_end_matcher):
                self._matched_think_end_tokens = 0
                self.tokens_after_end = 0
            else:
                self.tokens_in_think += previous_match + 1 - matched
                self._matched_think_end_tokens = matched
        elif self._is_generation():
            if token == self.duplicate_think_start_id and self._can_reopen_thinking():
                self.tokens_after_end = -1
                self._matched_think_end_tokens = 0
            else:
                self.tokens_after_end += 1

    def rollback_state(self):
        if self._is_thinking():
            if self._thinking_match_history:
                previous_match = self._thinking_match_history.pop()
                self.tokens_in_think -= (
                    previous_match + 1 - self._matched_think_end_tokens
                )
                self._matched_think_end_tokens = previous_match
        elif self._is_generation():
            if self.tokens_after_end == 0:
                if self._thinking_match_history:
                    self.tokens_after_end = -1
                    self._matched_think_end_tokens = self._thinking_match_history.pop()
            elif self.tokens_after_end > 0:
                self.tokens_after_end -= 1

    def accept_token(self, token: int):
        self.current_token = token
        if not self._native_v15:
            if self._is_generation() and self.grammar is not None:
                self.grammar.accept_token(token)
            self.transfer_state(token)
            return

        before = self._snapshot()
        duplicate_opener = (
            self._is_thinking() and token == self.duplicate_think_start_id
        )
        inner_tokens = 0
        if duplicate_opener:
            pass
        elif self.reasoning_in_grammar:
            inner_tokens = self._accept_inner_tokens([token])
        elif self._awaits_opener:
            if token != self.think_start_id:
                if token in self.eos_token_ids or token == self.tool_start_id:
                    if self._grammar_allows([token]):
                        inner_tokens = self._accept_inner_tokens([token])
                else:
                    inner_tokens = self._accept_inner_tokens([token])
        elif self._is_generation():
            inner_tokens = self._accept_inner_tokens([token])
        elif self._is_thinking() and (
            token in self.eos_token_ids or token == self.tool_start_id
        ):
            if self._grammar_allows([token]):
                inner_tokens = self._accept_inner_tokens([token])
        if (
            inner_tokens
            and not self.reasoning_in_grammar
            and self._is_thinking()
            and token in self.eos_token_ids
        ):
            self._deferred_grammar_started = True
        self.transfer_state(token, duplicate_opener)
        self._state_history.append((before, inner_tokens))

    def is_terminated(self):
        if self.grammar is None:
            return False
        if (
            self.reasoning_in_grammar
            or self._is_generation()
            or self._deferred_grammar_started
        ):
            return self.grammar.is_terminated()
        return False

    def _rollback_native(self, k: int) -> None:
        if self.grammar is not None:
            steps = sum(step for _, step in self._state_history[-k:])
            if steps:
                self.grammar.rollback(steps)
        snapshot = (
            self._state_history[-k][0]
            if k <= len(self._state_history)
            else self._initial_state
        )
        self._restore(snapshot)
        del self._state_history[-k:]

    def rollback(self, k):
        if k <= 0:
            return
        if self._native_v15:
            self._rollback_native(k)
            return
        if self.grammar is not None:
            steps_after = min(k, max(0, self.tokens_after_end))
            if steps_after > 0:
                self.grammar.rollback(steps_after)
        for _ in range(k):
            self.rollback_state()

    def _can_think_more(self):
        return (
            self.max_think_tokens < 0
            or self.tokens_in_think + self._matched_think_end_tokens
            < self.max_think_tokens
        )

    def _thinking_budget_spent(self) -> bool:
        if self.max_think_tokens < 0:
            return False
        if self.tokens_in_think < 0:
            return self.max_think_tokens == 0
        return not self._can_think_more()

    def _can_reopen_thinking(self) -> bool:
        if not self._native_v15:
            return False
        if self.explicit_thinking_budget and self.tokens_in_think < 0:
            return False
        if self._thinking_budget_spent():
            return False
        if not self.explicit_thinking_budget or self.max_new_tokens is None:
            return True
        remaining_thought = self.max_think_tokens - (
            self.tokens_in_think + self._matched_think_end_tokens
        )
        # One opener, the remaining thought tokens, a close, and one answer.
        return len(self._state_history) + remaining_thought + 3 <= self.max_new_tokens

    def _do_token_filter(
        self, vocab_mask, token_ids, idx, is_allowed=True, reset_vocab_mask=True
    ):
        if self.token_filter_fn is not None:
            if reset_vocab_mask:
                self.token_filter_fn(vocab_mask, token_ids, idx, is_allowed)
            else:
                self.token_filter_fn(
                    vocab_mask,
                    token_ids,
                    idx,
                    is_allowed,
                    reset_vocab_mask=False,
                )

    def _filter_native_thinking(self, vocab_mask, idx, active_grammar: bool) -> None:
        excluded = list(self.think_excluded_token_ids or [])
        if self.duplicate_think_start_id is not None:
            excluded.append(self.duplicate_think_start_id)
        if self._can_think_more():
            if active_grammar:
                if excluded:
                    self._do_token_filter(
                        vocab_mask,
                        excluded,
                        idx,
                        is_allowed=False,
                        reset_vocab_mask=False,
                    )
                return
            self._do_token_filter(
                vocab_mask,
                excluded,
                idx,
                is_allowed=False,
                reset_vocab_mask=True,
            )
            for token in (*self.eos_token_ids, self.tool_start_id):
                if token is not None and not self._grammar_allows([token]):
                    self._do_token_filter(
                        vocab_mask,
                        [token],
                        idx,
                        is_allowed=False,
                        reset_vocab_mask=False,
                    )
            close = self.think_end_ids[self._matched_think_end_tokens]
            self._do_token_filter(
                vocab_mask, [close], idx, is_allowed=True, reset_vocab_mask=False
            )
            return

        close = list(self.think_end_ids[self._matched_think_end_tokens :])
        if not active_grammar or self._grammar_allows(close):
            self._do_token_filter(
                vocab_mask, [close[0]], idx, is_allowed=True, reset_vocab_mask=True
            )
            return
        if self.tool_start_id is not None and self._grammar_allows(
            [self.tool_start_id]
        ):
            self._do_token_filter(
                vocab_mask,
                [self.tool_start_id],
                idx,
                is_allowed=True,
                reset_vocab_mask=True,
            )
            return
        for eos in self.eos_token_ids:
            if self._grammar_allows([eos]):
                self._do_token_filter(
                    vocab_mask, [eos], idx, is_allowed=True, reset_vocab_mask=True
                )
                return
        raise ValueError("thinking budget cannot force a grammar-valid transition")

    def _filter_generation_opener(self, vocab_mask, idx: int) -> None:
        if (
            self._native_v15
            and self.duplicate_think_start_id is not None
            and (
                self._thinking_budget_spent()
                or (self.explicit_thinking_budget and not self._can_reopen_thinking())
            )
        ):
            self._do_token_filter(
                vocab_mask,
                [self.duplicate_think_start_id],
                idx,
                is_allowed=False,
                reset_vocab_mask=False,
            )

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        if self._awaits_opener:
            if self.grammar is not None:
                self.grammar.fill_vocab_mask(vocab_mask, idx)
            elif self.token_filter_fn is not None:
                self._do_token_filter(
                    vocab_mask, [], idx, is_allowed=False, reset_vocab_mask=True
                )
            if self.token_filter_fn is None:
                raise ValueError("optional reasoning requires token filtering")
            self._do_token_filter(
                vocab_mask,
                [self.think_start_id],
                idx,
                is_allowed=True,
                reset_vocab_mask=False,
            )
            return
        if self.reasoning_in_grammar and self.grammar is not None:
            self.grammar.fill_vocab_mask(vocab_mask, idx)
            if self._is_thinking() and self.enable_token_filter:
                self._filter_native_thinking(vocab_mask, idx, True)
            elif self._is_generation():
                self._filter_generation_opener(vocab_mask, idx)
            return
        if self._is_thinking():
            if not self.enable_token_filter:
                return
            if self._native_v15:
                self._filter_native_thinking(vocab_mask, idx, False)
                return
            excluded = list(self.think_excluded_token_ids or [])
            if (
                self.explicit_thinking_budget
                and self._initial_reasoning
                and self.duplicate_think_start_id is not None
            ):
                excluded.append(self.duplicate_think_start_id)
            if (
                self._can_think_more()
                and not excluded
                and self.explicit_thinking_budget
            ):
                self._do_token_filter(
                    vocab_mask, [], idx, is_allowed=False, reset_vocab_mask=True
                )
            if self._can_think_more():
                if excluded:
                    self._do_token_filter(vocab_mask, excluded, idx, is_allowed=False)
            else:
                self._do_token_filter(
                    vocab_mask,
                    [self.think_end_ids[self._matched_think_end_tokens]],
                    idx,
                    is_allowed=True,
                )
            return
        if self._is_generation():
            if self.grammar is not None:
                self.grammar.fill_vocab_mask(vocab_mask, idx)
            elif self.enable_token_filter and self.token_filter_fn is not None:
                self._do_token_filter(
                    vocab_mask, [], idx, is_allowed=False, reset_vocab_mask=True
                )
            self._filter_generation_opener(vocab_mask, idx)

    def allocate_vocab_mask(self, vocab_size, batch_size, device):
        if self.grammar is not None:
            return self.grammar.allocate_vocab_mask(vocab_size, batch_size, device)
        if self.allocate_vocab_mask_fn is not None:
            return self.allocate_vocab_mask_fn(vocab_size, batch_size, device)
        return None

    def move_vocab_mask(self, vocab_mask, device):
        if self.grammar is not None:
            return self.grammar.move_vocab_mask(vocab_mask, device)
        if self.move_vocab_mask_fn is not None:
            return self.move_vocab_mask_fn(vocab_mask, device)
        return vocab_mask

    @property
    def apply_vocab_mask(self):
        if self.grammar is not None:
            return self.grammar.apply_vocab_mask
        return self.apply_vocab_mask_fn

    def copy(self):
        new_obj = ReasonerGrammarObject(
            grammar=self.grammar.copy() if self.grammar is not None else None,
            think_end_ids=self.think_end_ids,
            think_excluded_token_ids=self.think_excluded_token_ids,
            max_think_tokens=self.max_think_tokens,
            enable_token_filter=self.enable_token_filter,
            token_filter_fn=self.token_filter_fn,
            allocate_vocab_mask_fn=self.allocate_vocab_mask_fn,
            move_vocab_mask_fn=self.move_vocab_mask_fn,
            apply_vocab_mask_fn=self.apply_vocab_mask_fn,
            think_start_id=self.think_start_id,
            duplicate_think_start_id=self.duplicate_think_start_id,
            tool_start_id=self.tool_start_id,
            eos_token_ids=self.eos_token_ids,
            explicit_thinking_budget=self.explicit_thinking_budget,
            max_new_tokens=self.max_new_tokens,
        )
        new_obj.reasoning_in_grammar = self.reasoning_in_grammar
        new_obj._initial_reasoning = self._initial_reasoning
        new_obj._deferred_grammar_started = self._deferred_grammar_started
        new_obj.tokens_in_think = self.tokens_in_think
        new_obj.tokens_after_end = self.tokens_after_end
        new_obj._matched_think_end_tokens = self._matched_think_end_tokens
        new_obj._thinking_match_history = list(self._thinking_match_history)
        new_obj._awaits_opener = self._awaits_opener
        new_obj._state_history = list(self._state_history)
        new_obj._initial_state = self._initial_state
        new_obj._finished = self._finished
        new_obj.current_token = self.current_token
        return new_obj

    @property
    def finished(self):
        if self.grammar is not None:
            return self.grammar.finished
        return self._finished

    @finished.setter
    def finished(self, finished):
        if self.grammar is not None:
            self.grammar.finished = finished
        else:
            self._finished = finished

    def try_jump_forward(self, tokenizer):
        if self._grammar_active():
            return self.grammar.try_jump_forward(tokenizer)
        return None

    def jump_forward_str_state(self, helper):
        if self._grammar_active():
            return self.grammar.jump_forward_str_state(helper)
        return None

    def jump_and_retokenize(self, old_output_ids, new_output_ids, next_state):
        if self._grammar_active():
            return self.grammar.jump_and_retokenize(
                old_output_ids, new_output_ids, next_state
            )


class ReasonerGrammarBackend(BaseGrammarBackend):
    def __init__(
        self,
        grammar_backend: BaseGrammarBackend,
        reasoning_parser: ReasoningParser,
        tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
        enable_strict_thinking: bool = False,
        eos_token_ids: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        self.grammar_backend = grammar_backend
        detector = reasoning_parser.detector
        get_think_end_ids = getattr(detector, "get_think_end_token_ids", None)
        if get_think_end_ids is not None:
            think_end_ids = get_think_end_ids(tokenizer)
        else:
            native_end_id = _single_token_id(tokenizer, detector.think_end_token)
            think_end_ids = (
                [native_end_id]
                if native_end_id is not None
                else tokenizer.encode(
                    detector.think_end_token, add_special_tokens=False
                )
            )
        if not think_end_ids:
            raise ValueError(
                f"think_end_token '{detector.think_end_token}' "
                f"could not be encoded by the tokenizer."
            )
        self.think_end_ids = think_end_ids
        get_optional_start = getattr(
            detector, "get_optional_think_start_token_id", None
        )
        self.think_start_id = (
            get_optional_start(tokenizer) if get_optional_start is not None else None
        )
        get_duplicate_start = getattr(detector, "get_think_start_token_id", None)
        self.duplicate_think_start_id = (
            get_duplicate_start(tokenizer)
            if get_duplicate_start is not None
            else _single_token_id(tokenizer, detector.think_start_token)
        )
        if (
            self.duplicate_think_start_id is not None
            and type(self.duplicate_think_start_id) is not int
        ):
            self.duplicate_think_start_id = None
        get_native_tool_start = getattr(
            detector, "get_native_tool_start_token_id", None
        )
        self.tool_start_id = (
            get_native_tool_start(tokenizer)
            if get_native_tool_start is not None
            else None
        )
        if eos_token_ids is None:
            eos_token_id = getattr(tokenizer, "eos_token_id", None)
            if eos_token_id is None:
                eos_token_ids = ()
            elif isinstance(eos_token_id, int):
                eos_token_ids = [eos_token_id]
            else:
                eos_token_ids = eos_token_id
        if isinstance(eos_token_ids, int):
            eos_token_ids = [eos_token_ids]
        self.eos_token_ids = tuple(eos_token_ids)
        self._enable_strict_thinking = enable_strict_thinking
        self.think_excluded_token_ids = self._get_think_excluded_token_ids(
            reasoning_parser, tokenizer
        )
        self.max_think_tokens = envs.SGLANG_MAX_THINK_TOKENS.get()
        self.enable_token_filter = self.enable_strict_thinking and (
            self.think_excluded_token_ids is not None or self.max_think_tokens >= 0
        )
        if (
            self.enable_token_filter
            and not self.grammar_backend.is_support_token_filter
        ):
            raise ValueError(
                "Strict reasoning format requested but the grammar backend does not "
                "support token filtering. Use a grammar backend that supports token "
                "filtering (e.g., xgrammar) or disable strict reasoning mode."
            )
        self._token_filter_fn = (
            self.grammar_backend.set_token_filter
            if self.grammar_backend.is_support_token_filter
            else None
        )

    @property
    def is_support_token_filter(self):
        return self.grammar_backend.is_support_token_filter

    def set_token_filter(
        self, vocab_mask, token_ids, batch_idx, is_allowed=True, reset_vocab_mask=True
    ):
        return self.grammar_backend.set_token_filter(
            vocab_mask,
            token_ids,
            batch_idx,
            is_allowed,
            reset_vocab_mask=reset_vocab_mask,
        )

    def _get_think_excluded_token_ids(
        self,
        reasoning_parser: ReasoningParser,
        tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
    ) -> Optional[List[int]]:
        excluded_ids = []
        if (not self.enable_strict_thinking) or (
            not reasoning_parser.detector.think_excluded_tokens
        ):
            return None
        for token in reasoning_parser.detector.think_excluded_tokens:
            native_id = _single_token_id(tokenizer, token)
            new_ids = (
                [native_id]
                if native_id is not None
                else tokenizer.encode(token, add_special_tokens=False)
            )
            if not new_ids:
                raise ValueError(
                    f"think_excluded_token '{token}' could not be encoded by the "
                    f"tokenizer. All excluded tokens must be encodable for strict "
                    f"reasoning mode to function correctly."
                )
            excluded_ids += new_ids
        return excluded_ids

    def _make_grammar_object(
        self,
        grammar: Optional[BaseGrammarObject],
        reasoning: bool,
        thinking_budget: Optional[int] = None,
    ) -> ReasonerGrammarObject:
        obj = ReasonerGrammarObject(
            grammar=grammar,
            think_end_ids=self.think_end_ids,
            think_excluded_token_ids=self.think_excluded_token_ids,
            max_think_tokens=(
                self.max_think_tokens if thinking_budget is None else thinking_budget
            ),
            enable_token_filter=self.enable_token_filter or thinking_budget is not None,
            token_filter_fn=self._token_filter_fn,
            allocate_vocab_mask_fn=self.grammar_backend.allocate_vocab_mask,
            move_vocab_mask_fn=self.grammar_backend.move_vocab_mask,
            apply_vocab_mask_fn=self.grammar_backend.apply_vocab_mask,
            think_start_id=self.think_start_id,
            duplicate_think_start_id=self.duplicate_think_start_id,
            tool_start_id=self.tool_start_id,
            eos_token_ids=self.eos_token_ids,
            explicit_thinking_budget=thinking_budget is not None,
        )
        obj.maybe_init_reasoning(reasoning)
        return obj

    def init_strict_reasoning_grammar(
        self, reasoning: bool, thinking_budget: Optional[int] = None
    ) -> Optional[BaseGrammarObject]:
        """Create a reasoning filter, with an optional per-request budget."""
        if not self.enable_strict_thinking and thinking_budget is None:
            return None
        if thinking_budget is not None:
            if thinking_budget < 0:
                raise ValueError("thinking_budget must be nonnegative")
            if self._token_filter_fn is None:
                raise ValueError(
                    "thinking_budget requires a grammar backend with token filtering"
                )
        return self._make_grammar_object(None, reasoning, thinking_budget)

    def _init_value_dispatch(
        self, key: Tuple[str, str], reasoning: bool
    ) -> Optional[BaseGrammarObject]:
        ret = self.grammar_backend._init_value_dispatch(key, reasoning)
        if ret is None or isinstance(ret, InvalidGrammarObject):
            return ret
        obj = self._make_grammar_object(ret, reasoning)
        if (
            key[0] == "json"
            and self.think_start_id is not None
            and self._token_filter_fn is not None
        ):
            # Native v15 JSON may omit reasoning; reuse the explicit-budget path.
            obj.enable_token_filter = True
            obj.maybe_init_reasoning(reasoning)
        if key[0] == "structural_tag":
            try:
                payload = json.loads(key[1])
            except (TypeError, ValueError):
                payload = None
            if isinstance(payload, dict) and payload.get("sglang_v15_tools") is True:
                obj.set_reasoning_in_grammar()
        return obj
