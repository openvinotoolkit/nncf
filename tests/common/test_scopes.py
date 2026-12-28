# Copyright (c) 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import pytest

from nncf.common.scopes import matches_any
from nncf.common.scopes import should_consider_scope
from nncf.scopes import Scope
from nncf.scopes import Subgraph
from nncf.scopes import get_difference_scope


@pytest.mark.parametrize(
    "scope_1, scope_2, ref",
    (
        (
            Scope(
                names=["A_name", "B_name"],
                patterns=["A_pattern", "B_pattern"],
                types=["A_type", "B_type"],
                subgraphs=[
                    Subgraph(inputs=["A_input"], outputs=["A_output"]),
                    Subgraph(inputs=["B_input"], outputs=["B_output"]),
                ],
            ),
            Scope(
                names=["B_name", "C_name"],
                patterns=["B_pattern", "C_pattern"],
                types=["B_type", "C_type"],
                subgraphs=[
                    Subgraph(inputs=["B_input"], outputs=["B_output"]),
                    Subgraph(inputs=["C_input"], outputs=["C_output"]),
                ],
            ),
            Scope(
                names=["A_name"],
                patterns=["A_pattern"],
                types=["A_type"],
                subgraphs=[Subgraph(inputs=["A_input"], outputs=["A_output"])],
            ),
        ),
    ),
)
def test_scope_diff(scope_1, scope_2, ref):
    assert get_difference_scope(scope_1, scope_2) == ref


def test_matches_any_exact_and_regex_prefix():
    assert matches_any("conv_0", ["conv_0"]) is True
    assert matches_any("conv_1", ["conv_0"]) is False
    assert matches_any("layer/conv_0", [r"{re}conv_\d+"]) is True
    assert matches_any("layer/relu_0", [r"{re}conv_\d+"]) is False
    assert matches_any("conv_0", None) is False


def test_matches_any_literal_braced_re_not_at_prefix():
    # Entries containing "{re}" outside the prefix must be matched literally, not as regexes.
    assert matches_any("layer/{re}/conv", ["layer/{re}/conv"]) is True
    assert matches_any("layer//conv", ["layer/{re}/conv"]) is False


def test_matches_any_regex_prefix_preserves_inner_braced_re():
    # Only the leading "{re}" prefix should be stripped from a regex pattern.
    assert matches_any("prefix_{re}_suffix", [r"{re}prefix_\{re\}_suffix"]) is True
    assert matches_any("prefix__suffix", [r"{re}prefix_\{re\}_suffix"]) is False
    assert matches_any("prefix_{re}_suffix", ["{re}prefix_{re}_suffix"]) is True
    assert matches_any("prefix__suffix", ["{re}prefix_{re}_suffix"]) is False


def test_should_consider_scope():
    assert should_consider_scope("layer/{re}/conv", ignored_scopes=["layer/{re}/conv"]) is False
    assert should_consider_scope("layer//conv", ignored_scopes=["layer/{re}/conv"]) is True
