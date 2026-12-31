# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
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

"""CPU tests for the FSDP-Turbo optimizer-step quantization cache hook."""

import sys
import types

from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead


def test_build_optimizer_attaches_quant_cache_hook(monkeypatch):
    calls = []

    cache_mod = types.ModuleType("fsdp_turbo.quantization.cache")
    cache_mod.hook_optimizer_step = lambda model, optimizer: calls.append((model, optimizer))
    quant_mod = types.ModuleType("fsdp_turbo.quantization")
    turbo_mod = types.ModuleType("fsdp_turbo")
    turbo_mod.quantization = quant_mod
    quant_mod.cache = cache_mod
    monkeypatch.setitem(sys.modules, "fsdp_turbo", turbo_mod)
    monkeypatch.setitem(sys.modules, "fsdp_turbo.quantization", quant_mod)
    monkeypatch.setitem(sys.modules, "fsdp_turbo.quantization.cache", cache_mod)

    base_optimizer = object()

    def _base_build_optimizer(self, module):
        return base_optimizer

    monkeypatch.setattr(transformer_impl.FSDPEngine, "_build_optimizer", _base_build_optimizer)

    engine = object.__new__(FSDPTurboEngineWithLMHead)
    module = object()
    optimizer = engine._build_optimizer(module)
    assert optimizer is base_optimizer
    assert calls == [(module, base_optimizer)]
